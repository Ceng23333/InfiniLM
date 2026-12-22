"""ExP builder — ExportedProgram -> Plan IR v0 (torch side; runs on the build host).

    /opt/conda/bin/python build_plan.py --model /private/zenghua/Qwen3-0.6B \
        --phase decode --cache static --out plan_qwen3-0.6b_decode.json [--dump graph.txt]

The artifact is a FRONTEND product: CPU-only, stock torch, no device. Weights are
external (placeholders named by module path); the exact placeholder <-> state-dict
key map is recorded from ``named_parameters()`` at export time, so the loader never
re-derives names. Cache objects are registered as pytrees (flatten -> k/v tensors).

Plan IR v0 (consumed by infinitorch/plan_ir.py, torch-free):
  schema, provenance, config, inputs[], weights{}, nodes[], outputs[]
  node = {id, op, args, attrs, shape, dtype, stride}
  args reference: "n<id>" (node), "W:<placeholder>" (weight), "c:<json>" (constant),
                  "in:<name>" (step input / cache face), "n<id>#<k>" (tuple element)
"""
import argparse
import hashlib
import json
import os
import re
import time

import torch


def _enc(v):
    if isinstance(v, torch.Tensor):
        return "c:" + json.dumps(v.tolist()) if v.numel() <= 16 else "c:" + json.dumps({"tensor": list(v.shape)})
    if isinstance(v, torch.dtype):
        return "c:" + json.dumps(str(v).replace("torch.", ""))
    if isinstance(v, torch.device):
        return "c:" + json.dumps(str(v))
    if isinstance(v, (int, float, bool, str, type(None))):
        return "c:" + json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "c:" + json.dumps([x if isinstance(x, (int, float, bool, str, type(None))) else str(x) for x in v])
    return "c:" + json.dumps(str(v))


def _meta(n):
    v = n.meta.get("val")
    if v is None or isinstance(v, (bool, int, float, str, type(None))):
        return None, None, None
    if isinstance(v, (list, tuple)):
        return [list(x.shape) if hasattr(x, "shape") else None for x in v], [str(x.dtype).replace("torch.", "") if hasattr(x, "dtype") else None for x in v], None
    return list(v.shape), str(v.dtype).replace("torch.", ""), list(v.stride()) if hasattr(v, "stride") else None


def _name_from_param(name):
    return "p_" + name.replace(".", "_")


# ---------------------------------------------------------------------------------------
# Source B: vLLM-registered model -> torch._dynamo export -> Plan IR (W1, M17-IR-M4b)
# Recipe from FINDINGS-W0-vllm-census-20261222.md §1/§2/§8: ModelRegistry construction on
# CPU with CompilationMode.NONE, gloo world, set_current_vllm_config; capture via
# torch._dynamo.export with input_ids/position_ids as positional tensors.
# ---------------------------------------------------------------------------------------
_VLLM_WEIGHT_TOKENS = ("embed_tokens", "input_layernorm", "post_attention_layernorm",
                       "qkv_proj", "gate_up_proj", "down_proj", "o_proj", "rotary_emb",
                       "cos_sin_cache", "self_attn", "mlp", "layers", "norm", "lm_head",
                       "q_norm", "k_norm", "attn")


def _decode_vllm_attr(target):
    """Dynamo mangles get_attr targets, e.g. G__model___model_layers_0_self_attn_qkv_proj_weight
    -> model.layers.0.self_attn.qkv_proj.weight (the leading ``model.`` body prefix is
    stripped to match Source A's decoder-body-relative keys)."""
    t = target
    for p in ("__model___model_",):
        if re.match(r"^[A-Z]__model___model_", t):
            t = t[1 + len(p):]
            break
    else:
        return None
    out, i = [], 0
    while i < len(t):
        for tok in _VLLM_WEIGHT_TOKENS:            # greedy multi-word tokens first
            if t[i:].startswith(tok):
                out.append(tok)
                i += len(tok)
                if i < len(t) and t[i] == "_":
                    i += 1
                    out.append(".")
                break
        else:
            j = i
            while j < len(t) and t[j] != "_":
                j += 1
            out.append(t[i:j])                     # numeric index
            i = j
            if i < len(t) and t[i] == "_":
                i += 1
                out.append(".")
    return "".join(out)


def _canonical_op(n):
    """Normalize a call target to the plan-IR op string (Source A carries aten.* names)."""
    t = n.target
    if n.op == "call_method":
        return "method:" + str(t)
    if isinstance(t, str):
        if ".vllm_ir." in t:
            return "vllm_ir." + t.split(".vllm_ir.")[1].split(".")[0]
        if ".vllm." in t:
            return "vllm." + t.split(".vllm.")[1].split(".")[0]
        return t
    ns = getattr(t, "namespace", None)
    nm = getattr(t, "__name__", None) or str(t)
    if ns == "vllm_ir":
        return "vllm_ir." + nm.split(".")[0]
    if ns == "vllm":
        return "vllm." + nm.split(".")[0]
    if ns in ("aten", "prims", "transformers"):
        return f"{ns}.{nm}"
    return {"linear": "aten.linear", "embedding": "aten.embedding", "silu": "aten.silu",
            "chunk": "aten.chunk", "cat": "aten.cat", "mul": "aten.mul", "sub": "aten.sub",
            "add": "aten.add", "empty": "aten.empty", "getitem": "<built-in function getitem>",
            "_get_data_attr": None,
            "unified_attention_with_output": "vllm.unified_attention_with_output",
            "unified_kv_cache_update": "vllm.unified_kv_cache_update",
            }.get(nm, nm)


def _val_int(v):
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return v
    if isinstance(v, (tuple, list)) and v and all(isinstance(e, int) for e in v):
        return list(v)
    if v is not None and hasattr(v, "__index__"):
        return int(v)
    return None


def build_vllm_plan(a):
    import time as _t
    import sys as _s
    t0 = _t.time()
    model_dir = os.path.abspath(a.model)
    with open(os.path.join(model_dir, "config.json")) as fh:
        cfg = json.load(fh)
    arch = (cfg.get("architectures") or ["Qwen3ForCausalLM"])[0]

    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.model_executor.models import ModelRegistry
    from vllm.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
    from vllm.forward_context import set_forward_context

    init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                 distributed_init_method="env://", backend="gloo")
    mc = ModelConfig(model=model_dir, tokenizer=model_dir, max_model_len=64, dtype="float32")
    vc = VllmConfig(model_config=mc)
    vc.compilation_config.mode = CompilationMode.NONE        # critical: capture ourselves
    with set_current_vllm_config(vc):
        initialize_model_parallel(1, 1)
        cls, _ = ModelRegistry.resolve_model_cls(arch, mc)
        model = cls(vllm_config=vc, prefix="")
    model.to(torch.bfloat16).eval()   # construction dtype is fp32; the artifact dtype follows the checkpoint

    # W3 kernel-boundary stubs (Source-B DSv4): the W0 failure boundary (mHC tilelang etc.)
    # is replaced by fake-only torch.ops.vllm::* stubs (tools/plan_ir/vllm_stubs.py) so
    # dynamo can trace through; the stubs appear as RAW_DECLINE ops and native_spec declines
    # with the named mechanisms (attention:mla_sparse / skeleton:mhc / ffn:w8a8_grouped_moe).
    stubs = []
    if getattr(a, "stub_decline", False):
        _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import vllm_stubs
        vllm_stubs.apply_all(model)
        stubs = vllm_stubs.STUB_OP_NAMES

    hidden = cfg["hidden_size"]
    hd = cfg.get("head_dim") or hidden // cfg["num_attention_heads"]
    q_w = cfg["num_attention_heads"] * hd
    kv_w = cfg["num_key_value_heads"] * hd
    inter = cfg.get("intermediate_size")     # absent on MoE-only configs (DSv4 tiny)
    L = cfg["num_hidden_layers"]
    B, past = 1, 8

    ids = torch.randint(0, cfg["vocab_size"], (B, B))
    pos = torch.arange(past, past + B).unsqueeze(0)

    def run(input_ids, position_ids):
        with set_forward_context(None, vc):
            return model(input_ids=input_ids, positions=position_ids.flatten())

    torch._dynamo.reset()
    ep = torch._dynamo.export(run)(ids, pos)
    export_s = _t.time() - t0
    graph = ep.graph_module.graph

    # ---- weight decode: get_attr tensors -> decoder-body-relative state-dict keys --------
    sd = {k: v for k, v in model.state_dict().items() if isinstance(v, torch.Tensor)}
    by_store = {}
    for k, v in sd.items():
        by_store.setdefault((v.data_ptr(), tuple(v.shape)), []).append(k)
    attr_key, attr_node, decode_mismatches = {}, {}, []
    for n in graph.nodes:
        if n.op != "get_attr":
            continue
        t = getattr(ep.graph_module, n.target)
        if not isinstance(t, torch.Tensor):
            continue
        decoded = _decode_vllm_attr(n.target)
        hits = by_store.get((t.data_ptr(), tuple(t.shape)), [])
        if hits:                       # identity match is authoritative (tied lm_head -> embed)
            cand = sorted(k for k in hits if not k.endswith("lm_head.weight"))
            key = cand[0] if cand else hits[0]
        else:                          # non-persistent buffer (cos_sin_cache): not a weight
            attr_node[n] = "c:" + json.dumps({"attr": decoded})
            continue
        if not key.startswith("model."):
            raise SystemExit(f"## unexpected state-dict key {key}")
        key = key[len("model."):]
        if key.endswith("lm_head.weight"):
            continue                   # tied to embed_tokens; the engine serves face.logits natively
        if decoded != key:
            # the token heuristic is Qwen3-shaped; for other archs the data_ptr identity match
            # above is authoritative — record the heuristic miss instead of failing the build
            decode_mismatches.append({"attr": n.target, "decoded": decoded, "key": key})
        attr_key[n] = key

    def expand_fused(key):
        """vllm fused weight -> the Source-A fused-tensor parts (HF checkpoint keys + widths)."""
        li = int(key.split(".")[1])
        if "qkv_proj" in key:
            return [(f"layers.{li}.self_attn.{n}.weight", w)
                    for n, w in (("q_proj", q_w), ("k_proj", kv_w), ("v_proj", kv_w))]
        return [(f"layers.{li}.mlp.{n}.weight", w)
                for n, w in (("gate_proj", inter), ("up_proj", inter))]

    weights, ph_key, fused_split = {}, {}, {}
    def add_weight(name, key, shape):
        weights[name] = {"key": key, "shape": list(shape), "dtype": "bfloat16", "kind": "param"}

    for n, key in attr_key.items():
        if key.endswith("self_attn.qkv_proj.weight") or key.endswith("mlp.gate_up_proj.weight"):
            parts = expand_fused(key)
            fused_split[n] = parts
            ph_key[n] = parts[0][0]    # the placeholder resolves to the primary part (q / gate)
            for k, w in parts:
                add_weight(_name_from_param(k), k, [w, hidden])
        else:
            ph_key[n] = key
            add_weight(_name_from_param(key), key, tuple(getattr(ep.graph_module, n.target).shape))
    excluded = sorted(k for k in sd
                      if k[len("model."):] not in {w["key"] for w in weights.values()}
                      and not k.endswith("lm_head.weight"))

    # torch._dynamo.export emits a pre-dispatch graph WITHOUT fake-val metadata; erase the
    # _get_data_attr capture artifacts in place, then propagate fake shapes/values with
    # FakeTensorProp (the Source-A torch.export path carries them natively).
    for n in list(graph.nodes):
        if n.op == "call_function" and getattr(n.target, "__name__", None) == "_get_data_attr":
            n.replace_all_uses_with(n.args[0])
            graph.erase_node(n)
    graph.lint()
    ep.graph_module.recompile()
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp
    from torch._subclasses.fake_tensor import FakeTensorMode, FakeTensor
    with FakeTensorMode() as _fm:
        for n in graph.nodes:
            if n.op == "get_attr":
                t = getattr(ep.graph_module, n.target)
                if isinstance(t, torch.Tensor) and not isinstance(t, FakeTensor):
                    setattr(ep.graph_module, n.target, _fm.from_tensor(t))
        FakeTensorProp(ep.graph_module, _fm).propagate(_fm.from_tensor(ids), _fm.from_tensor(pos))

    # ---- erasure map: capture artifacts replaced before emission ------------------------
    erase = {}         # node -> ("node", n) | ("const", v)
    for n in graph.nodes:
        if n.op == "call_function" and _canonical_op(n) is None:          # _get_data_attr
            erase[n] = ("node", n.args[0])
        elif n.op == "call_method" and n.target == "long":
            erase[n] = ("node", n.args[0])
        elif n.op == "call_method" and n.target == "flatten" and \
                any(isinstance(x, torch.fx.Node) and x.op == "placeholder" for x in n.args):
            erase[n] = ("node", n.args[0])                                # positions flatten
        elif n.op == "call_method" and n.target == "size":
            v = _val_int(n.meta.get("val"))
            if isinstance(v, list):
                erase[n] = ("const", v)
        elif n.op == "call_function" and str(getattr(n.target, "__name__", "")) == "getitem" \
                and isinstance(n.args[0], torch.fx.Node) and n.args[0] in erase:
            v = _val_int(n.meta.get("val"))
            if isinstance(v, int):
                erase[n] = ("const", v)

    def subn(x):
        while isinstance(x, torch.fx.Node) and x in erase:
            v = erase[x]
            if v[0] == "const":
                return ("const", v[1])
            x = v[1]
        return x

    # ---- step inputs: graph placeholders arg0/arg1 + synthesized cache faces -------------
    inputs = [{"name": "input_ids", "shape": [1, B], "dtype": "int64"},
              {"name": "position_ids", "shape": [1, B], "dtype": "int64"},
              {"name": "cache_position", "shape": [B], "dtype": "int64"}]
    ph_input = {}
    ph_order = [n.target for n in graph.nodes if n.op == "placeholder"]
    for nm, inp in zip(ph_order, ("input_ids", "position_ids")):
        ph_input[nm] = inp
    kv_heads = cfg["num_key_value_heads"]
    for i in range(L):
        inputs.append({"name": f"kv.{i}.k", "shape": [1, kv_heads, past + B, hd], "dtype": "bfloat16", "cache": True})
        inputs.append({"name": f"kv.{i}.v", "shape": [1, kv_heads, past + B, hd], "dtype": "bfloat16", "cache": True})

    def ref(x):
        x = subn(x)
        if isinstance(x, tuple) and len(x) == 2 and x[0] == "const":
            return "c:" + json.dumps(x[1])
        if isinstance(x, (list, tuple)):
            return [ref(e) for e in x]
        if isinstance(x, torch.fx.Node):
            if x.op == "placeholder":
                return "in:" + ph_input[x.target]
            if x.op == "get_attr":
                if x in ph_key:
                    return "W:" + _name_from_param(ph_key[x])
                return attr_node.get(x, "c:" + json.dumps({"attr": str(x.target)}))
            return node_ids[x]
        return _enc(x)

    # ---- node emission -------------------------------------------------------------------
    node_ids, nodes = {}, []
    for n in graph.nodes:
        if n.op in ("placeholder", "get_attr", "output"):
            node_ids[n] = "out" if n.op == "output" else f"n{len(node_ids)}"
            continue
        if n in erase:
            continue
        if n.op in ("call_function", "call_method"):
            shp, dt, st = _meta(n)
            rid = f"n{len(node_ids)}"
            node_ids[n] = rid
            nodes.append({"id": rid, "op": _canonical_op(n),
                          "args": [ref(x) for x in n.args if not isinstance(x, dict)],
                          "attrs": {k: ref(v) for k, v in n.kwargs.items()},
                          "shape": shp, "dtype": dt, "stride": st})
        else:
            node_ids[n] = f"n{len(node_ids)}"
    out_node = [n for n in graph.nodes if n.op == "output"][0]
    o0 = out_node.args[0]
    outputs = [ref(x) if isinstance(x, torch.fx.Node) else None
               for x in (o0 if isinstance(o0, (list, tuple)) else [o0])]

    config = json.loads(json.dumps(cfg))
    cfg_sha = hashlib.sha256(open(os.path.join(model_dir, "config.json"), "rb").read()).hexdigest()
    plan = {
        "schema": "infinitorch-plan-ir/0",
        "provenance": {"model_dir": model_dir, "config_sha256": cfg_sha, "source": "vllm",
                       "architectures": [arch],
                       "vllm_capture": "torch._dynamo.export(run)(ids, pos); ModelRegistry construction "
                       "on CPU with CompilationMode.NONE, gloo world 1, set_current_vllm_config "
                       "(FINDINGS-W0-vllm-census-20261222 SS1/2/8)",
                       "kernel_boundary_stubs": stubs,
                       "fused_weights_vllm": [k for k in (ph_key[n] for n in fused_split)],
                       "excluded_state_dict_buffers": excluded,
                       "note": "kv.{i}.{k,v}/cache_position are synthesized cache faces (vllm kv cache "
                               "flows through the ForwardContext, not the graph); attn._{q,k,v,prob}_scale "
                               "buffers map to engine defaults (zeros); lm_head is the engine face.logits "
                               "(vllm graph returns hidden only)"
                               + ("; kernel-boundary stubs (tools/plan_ir/vllm_stubs.py) replace the "
                                  "W0 mHC/MLA/grouped-MoE tilelang boundary with fake-only torch.ops.vllm::* "
                                  "ops — native.unsupported is the graph-derived decline list" if stubs else ""),
                       "decode_attr_mismatches": decode_mismatches,
                       "transformers": __import__("transformers").__version__,
                       "torch": torch.__version__, "phase": a.phase, "cache": a.cache, "bucket": B,
                       "past": past, "export_s": round(export_s, 2), "graphs": 1,
                       "built": _t.strftime("%Y-%m-%dT%H:%M:%S%z")},
        "config": config,
        "inputs": inputs,
        "weights": weights,
        "nodes": nodes,
        "outputs": outputs,
    }
    _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import plan_ir
    plan["_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    plan["provenance"]["plan_sha256"] = plan["_sha256"]
    plan_ir.validate_raw(plan)
    try:
        lp = plan_ir.lower(plan)
    except Exception:
        with open(a.out + ".lowerfail.json", "w") as fh:
            json.dump(plan, fh, indent=0)
        raise
    plan["lowered"] = plan_ir.summarize(lp)
    plan["native"] = plan_ir.native_spec(lp)
    if not plan["native"]["supported"]:
        print("## NATIVE SPEC UNSUPPORTED:", plan["native"]["unsupported"], plan["native"]["missing_config"])
    plan.pop("_sha256", None)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(plan, fh, indent=0)
    if a.dump:
        with open(a.dump, "w") as fh:
            fh.write(f"# {len(nodes)} call nodes, {len(weights)} weights, {len(inputs)} inputs\n")
            for nd in nodes:
                fh.write(json.dumps(nd) + "\n")
    print(f"## PLAN {a.out}: nodes={len(nodes)} weights={len(weights)} inputs={len(inputs)} "
          f"export_s={export_s:.1f} erased={len(erase)}")
    print("## ops:", sorted({n['op'].split('.')[0] for n in nodes}))
    print(f"## lowered: nodes={plan['lowered']['lowered']['nodes']} segments={len(plan['lowered']['segments'])} "
          f"native_supported={plan['native']['supported']} kinds={plan['native']['layer_kinds']}")

def register_cache_pytree(cache_cls, rebuild, tag):
    from torch.utils._pytree import register_pytree_node, SequenceKey

    def flatten(c):
        out = []
        for layer in c.layers:
            out.extend([layer.keys, layer.values])
        return out, None

    def unflatten(flat, ctx):
        return rebuild([(flat[2 * i], flat[2 * i + 1]) for i in range(len(flat) // 2)])

    def flatten_with_keys(c):
        entries = []
        for i, layer in enumerate(c.layers):
            entries.extend([(SequenceKey(2 * i), layer.keys), (SequenceKey(2 * i + 1), layer.values)])
        return entries, None

    try:
        register_pytree_node(cache_cls, flatten, unflatten, flatten_with_keys_fn=flatten_with_keys,
                             serialized_type_name=f"exp.{tag}.{cache_cls.__name__}")
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", default="hf", choices=("hf", "vllm"),
                    help="hf = torch.export of the transformers modeling file (Source A); "
                         "vllm = torch._dynamo export of the vLLM-registered model (Source B)")
    ap.add_argument("--vllm-config", default=None,
                    help="config.json path/dir for the vLLM build (default: --model dir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="decode", choices=("decode", "prefill"))
    ap.add_argument("--cache", default="static", choices=("static", "dynamic", "none"))
    ap.add_argument("--bucket", type=int, default=1, help="prefill chunk width (prefill) / ignored (decode)")
    ap.add_argument("--layers", type=int, default=0, help="override num_hidden_layers (0 = checkpoint value)")
    ap.add_argument("--dump", default=None, help="write a readable graph listing here")
    ap.add_argument("--stub-decline", action="store_true",
                    help="Source-B W3: capture behind kernel-boundary stubs (vllm_stubs.py); "
                         "the artifact declines with the named mechanisms in native.unsupported")
    a = ap.parse_args()

    if a.source == "vllm":
        if a.layers:
            raise SystemExit("## --layers is not supported with --source vllm (build a trimmed config dir)")
        if a.vllm_config:
            a.model = a.vllm_config      # config-dir routing for the vLLM front-end
        build_vllm_plan(a)
        return

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, StaticCache, DynamicCache
    # Export-time decision, recorded in provenance: the HF MoE grouped-mm capability probe reads
    # data_ptr() (a CPU alignment check), which tracing cannot follow. The artifact lowers the
    # expert GEMMs through the MoE face regardless of grouped-vs-loop, so force the (fake-registered)
    # ``transformers::grouped_mm_fallback`` path for the export.
    try:
        import transformers.integrations.moe as _moe
        _moe._can_use_grouped_mm = lambda *a, **k: False
        grouped_mm_forced = "fallback"
    except Exception:
        grouped_mm_forced = "unpatched"
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(a.model, dtype=torch.bfloat16)
    if a.layers:
        cfg.num_hidden_layers = a.layers
    model = AutoModelForCausalLM.from_config(cfg).eval()   # structure only (weights external by design)
    inner = model.model
    param_names = dict(inner.named_parameters())
    buffer_names = dict(inner.named_buffers())
    ph_map = {_name_from_param(k): k for k in param_names}
    buf_map = {_name_from_param(k): k for k in buffer_names}
    buf_map.update({"b_" + k.replace(".", "_"): k for k in buffer_names})   # Dynamo names buffer lifts b_...
    L = cfg.num_hidden_layers
    B = a.bucket if a.phase == "prefill" else 1
    past = 8 if a.phase == "decode" else 0

    ids = torch.randint(0, cfg.vocab_size, (1, B))
    pos = torch.arange(past, past + B).unsqueeze(0)
    cache_pos = torch.arange(past, past + B)
    kwargs = {"input_ids": ids, "position_ids": pos, "use_cache": False}
    args = ()
    inputs = [{"name": "input_ids", "shape": [1, B], "dtype": "int64"},
              {"name": "position_ids", "shape": [1, B], "dtype": "int64"}]
    if a.cache != "none":
        from transformers import cache_utils as cu
        if a.cache == "static":
            def rebuild(pairs):
                c = StaticCache(config=cfg, max_batch_size=1, max_cache_len=past + B, device="cpu", dtype=torch.bfloat16)
                for i, (k, v) in enumerate(pairs):
                    c.layers[i].keys, c.layers[i].values = k, v
                return c
            cache = StaticCache(config=cfg, max_batch_size=1, max_cache_len=past + B, device="cpu", dtype=torch.bfloat16)
        else:
            def rebuild(pairs):
                return DynamicCache(ddp_cache_data=pairs)
            cache = DynamicCache()
        register_cache_pytree(type(cache), rebuild, a.cache)
        # prefill (past==0) skips priming, but StaticCache layers allocate lazily —
        # materialize zero cache tensors so the kv input face shapes are concrete.
        if past == 0:
            # real StaticCache face: (B, num_kv_heads, T, head_dim) - matches the
            # decode plan's primed cache layout, so the kv inputs are comparable.
            G = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
            D = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
            for i in range(L):
                if cache.layers[i].keys is None:
                    cache.layers[i].keys = torch.zeros(1, G, past + B, D, dtype=torch.bfloat16)
                if cache.layers[i].values is None:
                    cache.layers[i].values = torch.zeros(1, G, past + B, D, dtype=torch.bfloat16)
        # prime the cache so the decode step sees a populated past (shapes only matter).
        # prefill has past==0: skip priming entirely — a (1,0) input_ids call makes
        # transformers q_norm().view() fail on a 0-element reshape.
        if past > 0:
            with torch.no_grad():
                inner(input_ids=torch.randint(0, cfg.vocab_size, (1, past)), position_ids=torch.arange(past).unsqueeze(0),
                      cache_position=torch.arange(past), past_key_values=cache, use_cache=True)
        kwargs = {"input_ids": ids, "position_ids": pos, "cache_position": cache_pos,
                  "past_key_values": cache, "use_cache": True}
        inputs.append({"name": "cache_position", "shape": [B], "dtype": "int64"})
        for i in range(L):
            inputs.append({"name": f"kv.{i}.k", "shape": list(cache.layers[i].keys.shape), "dtype": "bfloat16", "cache": True})
            inputs.append({"name": f"kv.{i}.v", "shape": list(cache.layers[i].values.shape), "dtype": "bfloat16", "cache": True})

    with torch.no_grad():
        ep = torch.export.export(inner, tuple(args), kwargs, strict=False)
    export_s = time.time() - t0

    gm = ep.graph_module
    submods = [n for n in ep.graph.nodes if n.op == "call_module"]
    weights, nodes, node_ids = {}, [], {}
    kv_leaves, flags, lifted = [], [], []
    for n in ep.graph.nodes:
        if n.op == "placeholder":
            nm = n.target
            if nm in ph_map:
                p = param_names[ph_map[nm]]
                weights[nm] = {"key": ph_map[nm], "shape": list(p.shape), "dtype": str(p.dtype).replace("torch.", ""), "kind": "param"}
            elif nm in buf_map:
                b = buffer_names[buf_map[nm]]
                weights[nm] = {"key": buf_map[nm], "shape": list(b.shape), "dtype": str(b.dtype).replace("torch.", ""), "kind": "buffer"}
            elif str(nm).startswith("past_key_values"):
                kv_leaves.append(nm)
            elif nm in ("input_ids", "position_ids", "cache_position"):
                pass
            elif nm.startswith("c_lifted_tensor_"):
                lifted.append((nm, n))        # Dynamo-lifted (mutated) step inputs, e.g. cache_position
            else:
                flags.append(nm)
            node_ids[n] = f"n{len(node_ids)}"
        elif n.op == "get_attr":
            node_ids[n] = f"n{len(node_ids)}"
        elif n.op in ("call_function", "call_method"):
            node_ids[n] = f"n{len(node_ids)}"
        elif n.op == "output":
            node_ids[n] = "out"

    # pytree leaves (past_key_values_N) map IN ORDER to the declared kv inputs (k, v, k, v, ...)
    ph_to_input = {}
    kv_names = [i["name"] for i in inputs if i.get("cache")]
    for nm, tgt in zip(kv_leaves, kv_names):
        ph_to_input[nm] = tgt
    # lifted step inputs: match by (shape, dtype) against the declared int inputs not yet claimed
    def _used(target):
        return any(isinstance(a, torch.fx.Node) and a.op == "placeholder" and a.target == target
                   for m in ep.graph.nodes for a in m.args)
    by_name = {n.target for n in ep.graph.nodes if n.op == "placeholder" and n.target in ("input_ids", "position_ids", "cache_position") and _used(n.target)}
    claimed = set(ph_to_input.values()) | by_name
    for nm, n in lifted:
        v = n.meta.get("val")
        shp, dt = (list(v.shape), str(v.dtype).replace("torch.", "")) if v is not None and hasattr(v, "shape") else (None, None)
        tgt = next((i["name"] for i in inputs if i["name"] not in claimed and not i.get("cache") and i.get("kind") != "flag"
                    and (shp is None or (i.get("shape") == shp and i.get("dtype") == dt))), None)
        if tgt:
            ph_to_input[nm] = tgt
            claimed.add(tgt)
        else:
            inputs.append({"name": nm, "kind": "lifted", "shape": shp, "dtype": dt})
            ph_to_input[nm] = nm
    for nm in flags:
        inputs.append({"name": nm, "kind": "flag"})

    def ref(x):
        if isinstance(x, (list, tuple)) and any(isinstance(e, torch.fx.Node) for e in x):
            return [ref(e) for e in x]
        if isinstance(x, torch.fx.Node):
            rid = node_ids.get(x, "?")
            if x.op == "placeholder":
                if x.target in ph_map:
                    return "W:" + x.target
                return "in:" + ph_to_input.get(x.target, x.target)
            if x.op == "get_attr":
                return "c:" + json.dumps({"attr": str(x.target)})
            return rid
        return _enc(x)

    def shape_of(rid):
        return node_shape.get(rid)

    node_shape = {}
    for n in ep.graph.nodes:
        if n.op in ("call_function", "call_method"):
            shp, dt, st = _meta(n)
            rid = node_ids[n]
            node_shape[rid] = {"shape": shp, "dtype": dt, "stride": st}
            args = []
            for x in n.args:
                if isinstance(x, dict):   # kwargs passed as trailing dict by some ops
                    continue
                args.append(ref(x))
            attrs = {k: ref(v) for k, v in n.kwargs.items()}
            tname = str(n.target) if n.op == "call_function" else "method:" + str(n.target)
            nodes.append({"id": rid, "op": tname, "args": args, "attrs": attrs,
                          "shape": shp, "dtype": dt, "stride": st})
    outputs = []
    out_node = [n for n in ep.graph.nodes if n.op == "output"][0]
    for x in out_node.args[0] if isinstance(out_node.args[0], (list, tuple)) else [out_node.args[0]]:
        outputs.append(ref(x) if isinstance(x, torch.fx.Node) else None)

    # the FULL HF config: upstream's validate_dense_construction_metadata and the RoPE factory read
    # arbitrary keys (rope_parameters, num_experts, decoder_sparse_step, …) straight from ModelConfig
    try:
        config = json.loads(cfg.to_json_string())
    except Exception:
        config = {k: getattr(cfg, k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                                                "head_dim", "intermediate_size", "vocab_size", "rms_norm_eps", "rope_theta")
                  if getattr(cfg, k, None) is not None}
    config["num_hidden_layers"] = cfg.num_hidden_layers     # the exported (possibly trimmed) depth
    cfg_sha = hashlib.sha256(open(os.path.join(a.model, "config.json"), "rb").read()).hexdigest() if os.path.isfile(os.path.join(a.model, "config.json")) else None
    modeling = os.path.join(os.path.dirname(transformers.__file__), "models", getattr(cfg, "model_type", "qwen3"),
                            f"modeling_{getattr(cfg, 'model_type', 'qwen3')}.py")
    msha = hashlib.sha256(open(modeling, "rb").read()).hexdigest() if os.path.isfile(modeling) else None
    plan = {
        "schema": "infinitorch-plan-ir/0",
        "provenance": {"model_dir": a.model, "config_sha256": cfg_sha, "modeling_file_sha256": msha,
                       "architectures": getattr(cfg, "architectures", None), "transformers": transformers.__version__,
                       "torch": torch.__version__, "phase": a.phase, "cache": a.cache, "bucket": B, "past": past,
                       "export_s": round(export_s, 2), "graphs": 1 + len(submods), "grouped_mm": grouped_mm_forced,
                       "built": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
        "config": config,
        "inputs": inputs,
        "weights": weights,
        "nodes": nodes,
        "outputs": outputs,
    }
    # self-contained artifact: the torch-free loader (tools/plan_ir.py, stdlib only) validates the
    # raw graph and embeds its lowered summary + the native (IrModel) spec, so the serving side
    # reads a precomputed, proven block and needs neither torch nor Python lowering.
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import plan_ir
    # content sha over the raw plan (the loader recomputes the file sha separately)
    plan["_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    plan["provenance"]["plan_sha256"] = plan["_sha256"]
    plan_ir.validate_raw(plan)
    lp = plan_ir.lower(plan)
    plan["lowered"] = plan_ir.summarize(lp)
    plan["native"] = plan_ir.native_spec(lp)
    if not plan["native"]["supported"]:
        print("## NATIVE SPEC UNSUPPORTED:", plan["native"]["unsupported"], plan["native"]["missing_config"])
    plan.pop("_sha256", None)              # never written: load() derives it from provenance/file
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(plan, fh, indent=0)
    if a.dump:
        with open(a.dump, "w") as fh:
            fh.write(f"# {len(nodes)} call nodes, {len(weights)} weights, {len(inputs)} inputs, subgraphs={len(submods)}\n")
            for n in ep.graph.nodes:
                shp, dt, _ = _meta(n)
                fh.write(f"{n.op:14s} {node_ids.get(n, '?'):7s} {str(n.target)[:60]:60s} args={[ref(x) for x in n.args if not isinstance(x, dict)]} kwargs={ {k: ref(v) for k, v in n.kwargs.items()} } shape={shp} dtype={dt}\n")
    print(f"## PLAN {a.out}: nodes={len(nodes)} weights={len(weights)} inputs={len(inputs)} graphs={1 + len(submods)} export_s={export_s:.1f}")
    print("## ops:", sorted({n['op'].split('.')[0] for n in nodes}))
    print(f"## lowered: nodes={plan['lowered']['lowered']['nodes']} segments={len(plan['lowered']['segments'])} "
          f"native_supported={plan['native']['supported']} kinds={plan['native']['layer_kinds']}")


if __name__ == "__main__":
    main()
