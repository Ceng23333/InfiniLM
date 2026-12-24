"""MiniCPM5-MoE QY BF16 TP2 runner for continuous batching on leased KV rows."""

import json
import logging
import os
import traceback
from collections import Counter
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from infinilm.constraints import mask_logits

from .qy_ops import experts, load_ops
from .qy_paged import PAGE, plan_paged

logger = logging.getLogger(__name__)
ops = torch.ops.infinilm_qy
CHUNK = 128


class Rank:
    def __init__(self, root, config, rank, capacity, row_count, num_blocks):
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

        self.prefill = flash_attn_varlen_func
        self.decode = flash_attn_with_kvcache
        self.stream = torch.cuda.current_stream().cuda_stream
        self.eps = config["rms_norm_eps"]
        self.scale = config["routed_scaling_factor"]
        self.capacity = capacity
        self.rank = rank
        self.graphs = {}
        self.row_count = row_count
        self.layers = []
        self.table_width = (capacity + PAGE - 1) // PAGE
        inv = config.get("rope_theta", 10000.0) ** (
            -torch.arange(0, 128, 2).float() / 128
        )
        inv /= torch.tensor(config["rope_scaling"]["long_factor"])
        angles = torch.outer(torch.arange(capacity).float(), inv)
        self.rope = torch.cat((angles.cos(), angles.sin()), -1).bfloat16().cuda()
        self.positions = torch.arange(capacity, device="cuda")
        index = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        with ExitStack() as stack:
            files = {
                name: stack.enter_context(safe_open(root / name, framework="pt"))
                for name in set(index.values())
            }

            def read(key, dim=None):
                t = files[index[key]].get_tensor(key)
                if dim is not None:
                    t = t.chunk(2, dim)[rank]
                return t.contiguous()

            def mlp(prefix):
                return (
                    torch.cat(
                        [
                            read(prefix + proj + "_proj.weight", 0)
                            for proj in ("gate", "up")
                        ]
                    ),
                    read(prefix + "down_proj.weight", 1),
                )

            self.embed = read("model.embed_tokens.weight").cuda()
            self.head = read("lm_head.weight").cuda()
            self.norm = read("model.norm.weight").cuda()
            for i in range(config["num_hidden_layers"]):
                p = f"model.layers.{i}."
                attn = p + "self_attn."
                qkv = torch.cat(
                    [read(attn + proj + "_proj.weight", 0) for proj in ("q", "k", "v")]
                )
                layer = [
                    read(p + "input_layernorm.weight"),
                    qkv,
                    read(attn + "o_proj.weight", 1),
                    read(p + "post_attention_layernorm.weight"),
                ]
                p += "mlp."
                if i < config["first_k_dense_replace"]:
                    layer.extend(mlp(p))
                else:
                    layer.extend(mlp(p + "shared_experts."))
                    layer.extend(
                        [
                            read(p + "gate.weight").float(),
                            read(p + "gate.e_score_correction_bias").float(),
                        ]
                    )
                    shards = [
                        mlp(p + f"experts.{e}.")
                        for e in range(config["n_routed_experts"])
                    ]
                    layer.extend(torch.stack(ts) for ts in zip(*shards))
                    del shards
                kv = torch.empty(
                    (2, num_blocks, PAGE, 1, 128),
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                self.layers.append(([t.cuda() for t in layer], kv))
                if i % 8 == 0:
                    print("loaded rank/layer", rank, i, flush=True)

    def step(self, ids, past, table, slots, max_len, allowed_token_ids=None):
        # Sequence positions are logical. Only the scheduler's slot mapping
        # identifies the physical addresses to update.
        n = ids.numel()
        decode = n == table.size(0)
        pos = past.long() if decode else self.positions[:n] + past.long()
        cos, sin = self.rope.index_select(0, pos).view(n, 1, 128).chunk(2, -1)

        def rotate(x):
            left, right = x.chunk(2, -1)
            return torch.cat((left * cos - right * sin, right * cos + left * sin), -1)

        total = past + (1 if decode else n)
        if not decode:
            cuq = torch.tensor([0, n], device="cuda", dtype=torch.int32)
            cuk = torch.cat((torch.zeros_like(total), total))

        def project(inputs, weight):
            # QY dispatches a different accumulation order for GEMM and GEMV.
            # Keep serial projection math when leases join or leave. Attention,
            # expert dispatch and both TP reductions still run as a single batch.
            if decode and n > 1:
                return torch.cat([F.linear(row, weight) for row in inputs.split(1)])
            return F.linear(inputs, weight)

        x = F.embedding(ids, self.embed)
        for weights, kv in self.layers:
            w_in, qkv, out, w_post, gate_up, down, *moe = weights
            z = ops.rms(x, w_in, self.eps, self.stream)
            qg, k, v = project(z, qkv).split([4096, 128, 128], dim=-1)
            q, gate = qg.view(n, 16, 256).chunk(2, -1)
            q = rotate(q)
            kc, vc = kv.unbind()
            kc.view(-1, 128).index_copy_(
                0, slots, rotate(k.view(n, 1, 128)).view(n, 128)
            )
            vc.view(-1, 128).index_copy_(0, slots, v.contiguous())
            if decode:
                a = self.decode(
                    q[:, None],
                    kc,
                    vc,
                    cache_seqlens=total,
                    block_table=table,
                    causal=True,
                )[:, 0]
            else:
                a = self.prefill(
                    q, kc, vc, cuq, cuk, n, max_len, block_table=table, causal=True
                )
            a = project((a * gate.sigmoid()).reshape(n, -1), out)
            dist.all_reduce(a)
            x = x + a
            z = ops.rms(x, w_post, self.eps, self.stream)
            y = project(ops.activate(project(z, gate_up), self.stream), down)
            if moe:
                router, bias, w13, w2 = moe
                logits = project(z.float(), router)
                routes = ops.route(logits, bias, 16, 64, self.scale, self.stream)
                y = y + experts(z, w13, w2, routes)
            dist.all_reduce(y)
            x = x + y
        last = ops.rms(x if decode else x[-1:], self.norm, self.eps, self.stream)
        logits = project(last, self.head).float()
        if allowed_token_ids is not None:
            logits = mask_logits(logits, allowed_token_ids)
        return logits.argmax(dim=-1)

    def capture(self):
        # The pool is empty at startup. Use one scratch block per active
        # token; subsequent graph replays replace both mapping tensors.
        for batch in range(1, self.row_count + 1):
            ids = torch.zeros(batch, dtype=torch.long, device="cuda")
            offsets = torch.zeros(batch, dtype=torch.int32, device="cuda")
            table = torch.zeros(
                (batch, self.table_width), dtype=torch.int32, device="cuda"
            )
            table[:, 0] = torch.arange(batch, dtype=torch.int32, device="cuda")
            slots = torch.arange(batch, dtype=torch.long, device="cuda") * PAGE
            for _ in range(2):
                self.step(ids, offsets, table, slots, self.capacity)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                tokens = self.step(ids, offsets, table, slots, self.capacity)
            self.graphs[batch] = graph, ids, offsets, table, slots, tokens

    def forward(self, tokens, starts, tables, slots, allowed_token_ids=None):
        batch = len(starts)
        data = torch.tensor(tokens, device="cuda", dtype=torch.long)
        slot_ids = torch.tensor(slots, device="cuda", dtype=torch.long)
        # Pad with a valid page, never negative addresses. Attention lengths
        # mask the unused tail, including stale pages from earlier requests.
        table = torch.tensor(
            [row + [0] * (self.table_width - len(row)) for row in tables],
            device="cuda",
            dtype=torch.int32,
        )
        if batch == len(tokens):
            past = torch.tensor(starts, device="cuda", dtype=torch.int32)
            # Dynamic grammar masks cannot be represented by a graph captured
            # for an unconstrained vocabulary. Run the eager path whenever a
            # request supplies an allow-list.
            if allowed_token_ids is None and batch in self.graphs:
                graph, ids, offsets, pages, writes, result = self.graphs[batch]
                ids.copy_(data)
                offsets.copy_(past)
                pages.copy_(table)
                writes.copy_(slot_ids)
                graph.replay()
            else:
                result = self.step(
                    data,
                    past,
                    table,
                    slot_ids,
                    self.capacity,
                    allowed_token_ids,
                )
        else:
            (start,) = starts
            for j, ids in enumerate(data.split(CHUNK)):
                past = torch.tensor([start], device="cuda", dtype=torch.int32)
                start += ids.numel()
                writes = slot_ids.narrow(0, j * CHUNK, ids.numel())
                result = self.step(
                    ids,
                    past,
                    table,
                    writes,
                    start,
                    allowed_token_ids,
                )
        return result.tolist()


@torch.inference_mode()
def worker(rank, conn, root, config, capacity, row_count, num_blocks, url, graph):
    try:
        from infinilm import _core as core

        mask = os.environ["DL_DEVICES"].split(",")
        if (
            len(mask) != 2
            or os.environ.get("DENGLIN_DEVICES") != ",".join(mask)
            or torch.cuda.device_count() != 2
            or core.get_device_count("qy") != 2
        ):
            raise RuntimeError(
                "QY TP2 requires two isolated devices and matching masks"
            )
        torch.cuda.set_device(rank)
        core.set_device(core.device("qy", rank))
        print(
            "TP2",
            rank,
            mask[rank],
            core.get_device(),
            torch.cuda.get_device_properties(rank),
            flush=True,
        )
        load_ops()
        dist.init_process_group(
            "nccl",
            init_method=url,
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=180),
        )
        with torch.cuda.stream(torch.cuda.Stream()):
            probe = torch.tensor([rank + 1.0], dtype=torch.bfloat16, device="cuda")
            dist.all_reduce(probe)
            if probe.item() != 3:
                raise RuntimeError("QY collective validation failed")
            model = Rank(Path(root), config, rank, capacity, row_count, num_blocks)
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
        self.hf_config = cfg = json.loads(
            (Path(config.model_path) / "config.json").read_text()
        )
        self.eos_token_id = cfg["eos_token_id"]
        required = dict(
            model_type=self.model_type,
            hidden_size=2048,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            num_experts_per_tok=16,
            n_routed_experts=160,
            moe_intermediate_size=512,
            use_gated_attention=True,
            torch_dtype="bfloat16",
        )
        if (
            any(cfg.get(k) != v for k, v in required.items())
            or cfg.get("n_group", 1) != 1
            or not cfg.get("norm_topk_prob", True)
            or cfg["rope_scaling"]["short_factor"] != cfg["rope_scaling"]["long_factor"]
        ):
            raise ValueError("Unsupported MiniCPM5 configuration for QY")
        if (
            config.tensor_parallel_size != 2
            or config.pipeline_parallel_size != 1
            or config.cache_type not in ("static", "paged")
            or config.dtype != "bfloat16"
            or config.draft_model_path
            or config.skip_load
            or (
                config.cache_type == "static"
                and config.max_cache_len > cfg["max_position_embeddings"]
            )
        ):
            raise ValueError("QY MiniCPM5 requires BF16 TP2 with static or paged cache")
        self.paged = config.cache_type == "paged"
        if self.paged:
            if (
                config.block_size != PAGE
                or not 1 <= config.max_batch_size <= config.num_blocks
            ):
                raise ValueError(
                    "QY paged attention requires 256-token blocks and one or more blocks per concurrent request"
                )
            self.row_count = config.max_batch_size
            self.num_blocks = config.num_blocks
            self.capacity = min(self.num_blocks * PAGE, cfg["max_position_embeddings"])
        else:
            self.row_count = config.static_cache_capacity
            self.capacity = config.max_cache_len
            self.num_blocks = self.row_count * ((self.capacity + PAGE - 1) // PAGE)
        self.mixed_steps = 0
        self.prompt_chunks = 0
        self.noncontiguous_steps = 0
        self.decode_steps = Counter()
        self.prefills = 0
        ctx = torch.multiprocessing.get_context("spawn")
        self.links = []
        self.jobs = []
        url = f"tcp://{config.master_addr}:{config.master_port}"
        try:
            for rank in range(2):
                parent, child = ctx.Pipe()
                job = ctx.Process(
                    target=worker,
                    args=(
                        rank,
                        child,
                        config.model_path,
                        cfg,
                        self.capacity,
                        self.row_count,
                        self.num_blocks,
                        url,
                        config.enable_graph,
                    ),
                )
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

    def predict(self, tokens, start):
        return self.predict_batch(tokens, [start], [0], prefill=True)[0]

    def predict_batch(self, tokens, starts, rows, *, prefill, allowed_token_ids=None):
        batch = len(rows)
        if (
            not batch
            or len(starts) != batch
            or len(set(rows)) != batch
            or any(row < 0 or row >= self.row_count for row in rows)
            or not tokens
            or (batch != 1 if prefill else len(tokens) != batch)
        ):
            raise ValueError("Invalid QY batch or physical row assignment")
        length = len(tokens) if prefill else 1
        if any(start < 0 or start + length > self.capacity for start in starts):
            raise ValueError("Invalid QY cache range")
        pages = (self.capacity + PAGE - 1) // PAGE
        tables = [list(range(row * pages, (row + 1) * pages)) for row in rows]
        slots = [
            row * pages * PAGE + pos
            for row, start in zip(rows, starts)
            for pos in range(start, start + length)
        ]
        return self._dispatch(
            tokens,
            starts,
            tables,
            slots,
            prefill,
            allowed_token_ids=allowed_token_ids,
        )

    def predict_paged(self, output, *, allowed_token_ids=None):
        if allowed_token_ids is not None and len(allowed_token_ids) != len(
            output.scheduled_requests
        ):
            raise ValueError("QY paged constraint masks must match scheduled requests")
        decode, prompts = plan_paged(
            output, self.num_blocks, self.capacity, self.row_count
        )
        self.mixed_steps += int(bool(decode.tokens and prompts))
        self.prompt_chunks += len(prompts)
        if any(any(y != x + 1 for x, y in zip(t, t[1:])) for t in decode.tables):
            self.noncontiguous_steps += 1
        result = []
        if decode.tokens:
            decode_masks = (
                allowed_token_ids[: output.num_decode_requests]
                if allowed_token_ids is not None
                else None
            )
            if decode_masks is not None and not any(
                mask is not None for mask in decode_masks
            ):
                decode_masks = None
            result.extend(
                self._dispatch(
                    decode.tokens,
                    decode.starts,
                    decode.tables,
                    decode.slots,
                    False,
                    allowed_token_ids=decode_masks,
                )
            )
        # The scheduler discards intermediate prompt predictions and resumes
        # those requests at their newly committed token boundaries.
        for index, p in enumerate(prompts):
            prompt_masks = None
            if allowed_token_ids is not None:
                mask = allowed_token_ids[output.num_decode_requests + index]
                request = output.scheduled_requests[output.num_decode_requests + index]
                if mask is not None and not request.chunked_prefill_pending:
                    prompt_masks = [mask]
            result.extend(
                self._dispatch(
                    p.tokens,
                    p.starts,
                    p.tables,
                    p.slots,
                    True,
                    allowed_token_ids=prompt_masks,
                )
            )
        return result

    def _dispatch(
        self,
        tokens,
        starts,
        tables,
        slots,
        prefill,
        *,
        allowed_token_ids=None,
    ):
        batch = len(starts)
        for link in self.links:
            link.send((tokens, starts, tables, slots, allowed_token_ids))
        outputs = [self.recv(link) for link in self.links]
        if (
            not isinstance(outputs[0], list)
            or len(outputs[0]) != batch
            or not all(isinstance(t, int) for t in outputs[0])
            or outputs[0] != outputs[1]
        ):
            raise RuntimeError(f"QY TP2 failed or diverged: {outputs}")
        if prefill:
            if starts[0] == 0:
                self.prefills += 1
            if starts[0] == 0 or self.prompt_chunks % 128 == 0:
                logger.info(
                    "QY prefill first_block=%d offset=%d count=%d chunks=%d mixed=%d decode_steps=%s",
                    tables[0][0],
                    starts[0],
                    self.prefills,
                    self.prompt_chunks,
                    self.mixed_steps,
                    dict(self.decode_steps),
                )
        else:
            self.decode_steps[batch] += 1
            if self.decode_steps[batch] == 1:
                logger.info(
                    "QY first decode batch=%d first_blocks=%s",
                    batch,
                    [row[0] for row in tables],
                )
        return outputs[0]

    def close(self):
        logger.info(
            "QY paged=%s blocks=%d chunks=%d mixed=%d noncontiguous_steps=%d",
            self.paged,
            self.num_blocks,
            self.prompt_chunks,
            self.mixed_steps,
            self.noncontiguous_steps,
        )
        logger.info(
            "QY final prefills=%d decode_steps=%s",
            self.prefills,
            dict(self.decode_steps),
        )
        for link in self.links:
            try:
                link.send(None)
            except (EOFError, OSError):
                pass
            link.close()
        for job in self.jobs:
            job.join(5)
            if job.is_alive():
                job.terminate()
                job.join(5)
        self.links.clear()
        self.jobs.clear()
