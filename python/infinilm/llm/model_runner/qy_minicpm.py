"""MiniCPM5-MoE QY BF16 TP2 runner for single-row static scheduling."""
import json
import os
import traceback
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from .qy_ops import experts, load_ops

ops = torch.ops.infinilm_qy
PAGE = 256
CHUNK = 128


class Rank:
    def __init__(self, root, config, rank, capacity):
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

        self.prefill = flash_attn_varlen_func
        self.decode = flash_attn_with_kvcache
        self.stream = torch.cuda.current_stream().cuda_stream
        self.eps = config["rms_norm_eps"]
        self.scale = config["routed_scaling_factor"]
        self.capacity = capacity
        self.rank = rank
        self.graph = None
        self.layers = []
        pages = (capacity + PAGE - 1) // PAGE
        self.table = torch.arange(pages, dtype=torch.int32, device="cuda")[None, :]
        inv = config.get("rope_theta", 10000.) ** (-torch.arange(0,128,2).float()/128)
        inv /= torch.tensor(config["rope_scaling"]["long_factor"])
        angles = torch.outer(torch.arange(capacity).float(), inv)
        self.rope = torch.cat((angles.cos(), angles.sin()), -1).bfloat16().cuda()
        self.positions = torch.arange(capacity, device="cuda")
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        with ExitStack() as stack:
            files = {name: stack.enter_context(safe_open(root/name, framework="pt"))
                     for name in set(index.values())}

            def read(key, dim=None):
                t = files[index[key]].get_tensor(key)
                if dim is not None:
                    t = t.chunk(2, dim)[rank]
                return t.contiguous()

            def mlp(prefix):
                return (torch.cat([read(prefix + proj + "_proj.weight", 0)
                                   for proj in ("gate", "up")]),
                        read(prefix + "down_proj.weight", 1))

            self.embed = read("model.embed_tokens.weight").cuda()
            self.head = read("lm_head.weight").cuda()
            self.norm = read("model.norm.weight").cuda()
            for i in range(config["num_hidden_layers"]):
                p = f"model.layers.{i}."
                attn = p + "self_attn."
                qkv = torch.cat([read(attn + proj + "_proj.weight", 0)
                                 for proj in ("q", "k", "v")])
                layer = [read(p + "input_layernorm.weight"), qkv,
                         read(attn + "o_proj.weight", 1),
                         read(p + "post_attention_layernorm.weight")]
                p += "mlp."
                if i < config["first_k_dense_replace"]:
                    layer.extend(mlp(p))
                else:
                    layer.extend(mlp(p + "shared_experts."))
                    layer.extend([read(p+"gate.weight").float(),
                                  read(p+"gate.e_score_correction_bias").float()])
                    shards = [mlp(p+f"experts.{e}.") for e in range(config["n_routed_experts"])]
                    layer.extend(torch.stack(ts) for ts in zip(*shards))
                    del shards
                kv = torch.empty((2,pages,PAGE,1,128), device="cuda", dtype=torch.bfloat16)
                self.layers.append(([t.cuda() for t in layer], kv))
                if i % 8 == 0:
                    print("loaded rank/layer", rank, i, flush=True)

    def step(self, ids, past, max_len):
        n = ids.numel()
        pos = self.positions[:n] + past.long()
        cos, sin = self.rope.index_select(0, pos).view(n,1,128).chunk(2,-1)
        def rotate(x):
            left, right = x.chunk(2,-1)
            return torch.cat((left*cos-right*sin, right*cos+left*sin), -1)

        total = past + n
        if n > 1:
            cuq = torch.tensor([0,n], device="cuda", dtype=torch.int32)
            cuk = torch.cat((torch.zeros_like(total), total))
        x = F.embedding(ids, self.embed)
        for weights, kv in self.layers:
            w_in, qkv, out, w_post, gate_up, down, *moe = weights
            z = ops.rms(x, w_in, self.eps, self.stream)
            qg, k, v = F.linear(z, qkv).split([4096,128,128], dim=-1)
            q, gate = qg.view(n,16,256).chunk(2,-1)
            q = rotate(q)
            kc, vc = kv.unbind()
            kc.view(-1,128).index_copy_(0,pos,rotate(k.view(n,1,128)).view(n,128))
            vc.view(-1,128).index_copy_(0,pos,v.contiguous())
            if n == 1:
                a = self.decode(q[None],kc,vc,cache_seqlens=total,
                                block_table=self.table,causal=True)[0]
            else:
                a = self.prefill(q,kc,vc,cuq,cuk,n,max_len,
                                 block_table=self.table,causal=True)
            a = F.linear((a*gate.sigmoid()).reshape(n,-1),out)
            dist.all_reduce(a)
            x = x + a
            z = ops.rms(x,w_post,self.eps,self.stream)
            y = F.linear(ops.activate(F.linear(z,gate_up),self.stream),down)
            if moe:
                router,bias,w13,w2 = moe
                logits = F.linear(z.float(),router)
                routes = ops.route(logits,bias,16,64,self.scale,self.stream)
                y = y + experts(z,w13,w2,routes)
            dist.all_reduce(y)
            x = x + y
        last = ops.rms(x[-1:],self.norm,self.eps,self.stream)
        return F.linear(last,self.head).float().argmax()

    def capture(self):
        self.ids = torch.zeros(1,dtype=torch.long,device="cuda")
        self.offset = torch.zeros(1,dtype=torch.int32,device="cuda")
        for _ in range(2):
            self.step(self.ids,self.offset,self.capacity)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
            self.token = self.step(self.ids,self.offset,self.capacity)

    def forward(self, tokens, start):
        if not tokens or start < 0 or start + len(tokens) > self.capacity:
            raise ValueError("Invalid QY cache range")
        data = torch.tensor(tokens,device="cuda",dtype=torch.long)
        for ids in data.split(CHUNK):
            past = torch.tensor([start],device="cuda",dtype=torch.int32)
            start += ids.numel()
            if ids.numel() == 1 and self.graph is not None:
                self.ids.copy_(ids)
                self.offset.copy_(past)
                self.graph.replay()
                result = self.token
            else:
                result = self.step(ids,past,start)
        return result.item()

@torch.inference_mode()
def worker(rank, conn, root, config, capacity, url, graph):
    try:
        from infinilm import _core as core

        mask = os.environ["DL_DEVICES"].split(",")
        if (len(mask) != 2 or os.environ.get("DENGLIN_DEVICES") != ",".join(mask)
                or torch.cuda.device_count() != 2 or core.get_device_count("qy") != 2):
            raise RuntimeError("QY TP2 requires two isolated devices and matching masks")
        torch.cuda.set_device(rank)
        core.set_device(core.device("qy", rank))
        print("TP2",rank,mask[rank],core.get_device(),torch.cuda.get_device_properties(rank),flush=True)
        load_ops()
        dist.init_process_group("nccl",init_method=url,rank=rank,world_size=2,
                                timeout=timedelta(seconds=180))
        with torch.cuda.stream(torch.cuda.Stream()):
            probe = torch.tensor([rank+1.],dtype=torch.bfloat16,device="cuda")
            dist.all_reduce(probe)
            if probe.item() != 3:
                raise RuntimeError("QY collective validation failed")
            model = Rank(Path(root),config,rank,capacity)
            if graph:
                model.capture()
            conn.send("ready")
            while True:
                command = conn.recv()
                if command is None:
                    break
                conn.send(model.forward(*command))
        dist.destroy_process_group()
    except BaseException:
        conn.send(traceback.format_exc())
        raise
    finally:
        conn.close()


class QyMiniCPM:
    model_type = "minicpm5_moe"

    def __init__(self, config):
        self.hf_config = cfg = json.loads((Path(config.model_path)/"config.json").read_text())
        self.eos_token_id = cfg["eos_token_id"]
        required = dict(model_type=self.model_type,hidden_size=2048,num_attention_heads=32,
                        num_key_value_heads=2,head_dim=128,num_experts_per_tok=16,
                        n_routed_experts=160,moe_intermediate_size=512,
                        use_gated_attention=True,torch_dtype="bfloat16")
        if (any(cfg.get(k)!=v for k,v in required.items()) or cfg.get("n_group",1)!=1
                or not cfg.get("norm_topk_prob",True)
                or cfg["rope_scaling"]["short_factor"]!=cfg["rope_scaling"]["long_factor"]):
            raise ValueError("Unsupported MiniCPM5 configuration for QY")
        if (config.tensor_parallel_size!=2 or config.pipeline_parallel_size!=1
                or config.cache_type!="static" or config.static_cache_capacity!=1
                or config.dtype!="bfloat16" or config.draft_model_path or config.skip_load
                or config.max_cache_len>cfg["max_position_embeddings"]):
            raise ValueError("QY MiniCPM5 requires BF16 TP2 and one static cache row")
        ctx = torch.multiprocessing.get_context("spawn")
        self.links = []
        self.jobs = []
        url = f"tcp://{config.master_addr}:{config.master_port}"
        try:
            for rank in range(2):
                parent,child = ctx.Pipe()
                job = ctx.Process(target=worker,args=(rank,child,config.model_path,cfg,
                                  config.max_cache_len,url,config.enable_graph))
                job.start()
                child.close()
                self.links.append(parent)
                self.jobs.append(job)
            for link in self.links:
                result = self.recv(link)
                if result != "ready":
                    raise RuntimeError(result)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def recv(link):
        if not link.poll(600):
            raise TimeoutError("QY worker timed out")
        return link.recv()

    def predict(self,tokens,start):
        for link in self.links:
            link.send((tokens,start))
        outputs = [self.recv(link) for link in self.links]
        if not isinstance(outputs[0],int) or outputs[0]!=outputs[1]:
            raise RuntimeError(f"QY TP2 failed or diverged: {outputs}")
        return outputs[0]

    def close(self):
        for link in self.links:
            try:
                link.send(None)
            except (EOFError,OSError):
                pass
            link.close()
        for job in self.jobs:
            job.join(5)
            if job.is_alive():
                job.terminate()
                job.join(5)
        self.links.clear()
        self.jobs.clear()
