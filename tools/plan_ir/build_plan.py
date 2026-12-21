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
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="decode", choices=("decode", "prefill"))
    ap.add_argument("--cache", default="static", choices=("static", "dynamic", "none"))
    ap.add_argument("--bucket", type=int, default=1, help="prefill chunk width (prefill) / ignored (decode)")
    ap.add_argument("--layers", type=int, default=0, help="override num_hidden_layers (0 = checkpoint value)")
    ap.add_argument("--dump", default=None, help="write a readable graph listing here")
    a = ap.parse_args()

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
        # prime the cache so the decode step sees a populated past (shapes only matter)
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
