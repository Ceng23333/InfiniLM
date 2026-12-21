"""infinitorch plan_ir — Plan IR v0 loader (torch-free): load -> validate -> lower -> plan -> emit.

The IR is the model definition (DESIGN-DEC-ALT-compiled-artifact-20261217.md §4):
a flat SSA list of ATen ops produced by ``tools/build_plan.py`` from the HF
model's ExportedProgram, weights external and keyed by their HF state-dict names.

The engine loads it in THIS order — every stage is pure Python, torch-free and
locally provable (dec-m1/tests/plan_ir_local_proofs.py); nothing touches a device
before stage 2 and 4 have passed (the ni contract: decline BEFORE allocation):

  1. load(path)                 json + sha256 + schema check
  2. validate_raw(plan)         census of the RAW artifact: every ATen op must be a known
                                view / native / bridge / face-anchor / guard, else ni_raise
  3. lower(plan, tp_table)      P1 face cuts (attention, KV write, rope table) + P2 fusions
                                (rms_norm island, rope, gate_up+silu_and_mul, qkv) + P4 shard
                                annotations and AR insertion -> LoweredPlan (SSA of native ops)
  4. validate_lowered(lp)       census of the LOWERED ops == the ic-native set; every weight
                                referenced exactly once, every reference resolvable; else ni_raise
  5. segments(lp)               head / (segA -> ar -> segB -> ar) per layer / tail
  6. weights(lp)                the loader grammar AS DATA: direct keys + derived (fused) weights
                                with per-rank slice/concat recipes + shard kinds
  7. buffers(lp)                fixed-address buffer plan (liveness reuse by shape class)
  8. make_segment_fn(seg, ctx)  the recorded closure: pybind calls over fixed buffers — the
                                services/graph/qwen3.py seg_proj/seg_o/seg_mlp shape, generated.

Faces (attention, KV write, rope table, AR) are supplied by the engine through ``ctx`` —
the loader never names a kernel; it only requires that the face exists (stage 4).
"""
import hashlib
import json
import os
import re
from collections import Counter, defaultdict

try:
    import profiles as _profiles          # sibling module (tools/plan_ir/ layout)
except ImportError:                       # plan_ir imported from another root
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import profiles as _profiles

SCHEMA = "infinitorch-plan-ir/0"

# ---------------------------------------------------------------------------------------
# registries — the ni.py contract extended with the ATen names the raw artifact carries
# ---------------------------------------------------------------------------------------
RAW_VIEW = {"view", "reshape", "permute", "transpose", "unsqueeze", "squeeze", "expand", "as_strided",
            "slice", "select", "t", "narrow", "flatten", "alias", "_unsafe_view", "lift_fresh_copy",
            "detach", "detach_", "clone", "contiguous", "expand_as", "view_as", "chunk", "unbind",
            "split", "repeat", "swapdims", "movedim"}
RAW_NATIVE = {"linear": "matmul", "mm": "matmul", "bmm": "matmul", "addmm": "matmul", "matmul": "matmul",
              "embedding": "embedding", "silu": "silu", "mul": "mul", "mul_": "mul", "add": "add",
              "add_": "add", "copy_": "copy", "index_copy_": "copy"}
RAW_BRIDGE = {"pow": "rsqrt", "mean": "rsqrt", "rsqrt": "rsqrt", "cat": "cat", "neg": "mask", "cos": "rope",
              "sin": "rope", "arange": "arange", "zeros": "full", "full_like": "full", "new_ones": "full",
              "ones": "full", "empty_like": "full", "le": "mask", "lt": "mask", "ge": "mask", "eq": "mask",
              "ne": "mask", "__and__": "mask", "index": "gather", "pad": "cat", "sub": "add", "cumsum": "arange",
              "diff": "arange", "min": "min", "max": "min", "where": "mask", "to": "cast",
              "rms_norm": "rms_norm", "index_select": "gather", "empty": "full", "long": "cast"}
RAW_FACE = {"scaled_dot_product_attention": "face.attn_kv",
            "unified_attention_with_output": "face.attn_kv",                    # vllm:: (Source B)
            "unified_kv_cache_update": "face.kv_write",                         # vllm:: (Source B)
            "fused_add_rms_norm": "add+rms_norm",                               # vllm_ir:: (Source B)
            "grouped_mm_fallback": "face.moe",                                   # transformers::grouped_mm_fallback
            "moe_forward": "face.moe", "unified_moe": "face.moe",                 # vllm::moe_forward (Source B)
            "fused_moe_routed": "face.moe", "fused_experts": "face.moe"}          # infinilm::fused_moe_routed
RAW_MOE = {"topk": "router", "softmax": "router", "sort": "dispatch", "histc": "dispatch", "index_put_": "dispatch",
           "div_": "dispatch", "floor_divide": "dispatch", "sum": "combine", "chunk": "dispatch",
           "<built-in function getitem>": "view", "scatter": "dispatch", "index_add": "combine",
           "masked_fill": "dispatch", "where": "dispatch", "gather": "dispatch", "repeat_interleave": "dispatch",
           "empty_like": "view", "zeros_like": "view", "amax": "router", "argmax": "router", "sigmoid": "router",
           "exp": "router", "log": "router", "scatter_add": "combine", "index_select": "dispatch",
           "ones_like": "view", "full_like": "view", "tile": "view", "bind": "dispatch", "unbind": "view"}
RAW_GUARD = {"_assert_tensor_metadata"}      # export-inserted guards: erased, never lowered
# W3 (Source-B DSv4): kernel-boundary stubs (tools/plan_ir/vllm_stubs.py) — recognized raw
# ops that map 1:1 to a DECLINING mechanism; each stub carries its mechanism into
# native.unsupported, so validate_raw never sees them as "unknown" and the decline stays named.
RAW_DECLINE = {"mhc_pre_broadcast": "skeleton:mhc", "mhc_pre": "skeleton:mhc",
               "mhc_fused_post_pre": "skeleton:mhc", "mhc_post": "skeleton:mhc",
               "hc_head_fused": "skeleton:mhc",
               "mla_sparse_attention": "attention:mla_sparse",
               "w8a8_grouped_moe": "ffn:w8a8_grouped_moe"}
# sanctioned-but-declining lowered kind: stubs survive lowering as kind "stub" (never a
# silent fallback — native.unsupported is non-empty whenever a stub is present)
LOWERED_DECLINE = {"stub"}
LOWERED_NATIVE = {"matmul", "rms_norm", "embedding", "silu_and_mul", "add", "mul", "copy", "view", "narrow"}
LOWERED_FACE = {"face.attn_kv", "face.kv_write", "face.rope_table", "face.rope", "face.logits", "face.moe", "ar"}

# dense-GQA TP table (suffix regex over the HF state-dict key after ``layers.N.``); the
# shim_engine ``_PLAN`` / dist_plan semantics: q/k/v col-local, o row, gate/up col, down row.
DEFAULT_TP_TABLE = (
    (r"embed_tokens\.weight$", "replicated", None),
    (r"self_attn\.(q|k|v)_proj\.weight$", "col_local", 0),
    (r"self_attn\.o_proj\.weight$", "row", 1),
    (r"mlp\.(gate|up)_proj\.weight$", "col", 0),
    (r"mlp\.down_proj\.weight$", "row", 1),
    (r"(input_layernorm|post_attention_layernorm|q_norm|k_norm)\.weight$", "replicated", None),
    (r"^norm\.weight$", "replicated", None),
    (r"lm_head\.weight$", "vocab", 0),
)


class PlanDecline(NotImplementedError):
    """Structured decline (the ni contract) — raised BEFORE any device allocation."""

    def __init__(self, stage, op, reason, hint="", detail=""):
        self.stage, self.op, self.reason, self.hint, self.detail = stage, op, reason, hint, detail
        super().__init__(f"[plan_ir/{stage}] {op}: {reason}" + (f" ({detail})" if detail else ""))


# ---------------------------------------------------------------------------------------
# 1. load
# ---------------------------------------------------------------------------------------
def load(path, expect_sha256=None):
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    if expect_sha256 and sha != expect_sha256:
        raise PlanDecline("load", os.path.basename(path), "artifact sha256 mismatch", detail=f"{sha} != {expect_sha256}")
    plan = json.loads(raw)
    if plan.get("schema") != SCHEMA:
        raise PlanDecline("load", str(plan.get("schema")), "unknown Plan IR schema", hint=f"expected {SCHEMA}")
    # content sha = the builder's canonical raw-plan sha when present (what the embedded blocks
    # were computed against); the file sha above is the integrity check.
    plan["_sha256"] = plan.get("provenance", {}).get("plan_sha256") or sha
    return plan


def base_op(op):
    """'aten.add.Tensor' / 'aten::linear.default' / 'method:to' -> 'add' / 'linear' / 'to'."""
    name = op.split("::")[-1].replace("method:", "")
    parts = name.split(".")
    if len(parts) >= 2 and parts[0] in ("aten", "prims", "torch", "transformers", "vllm", "vllm_ir",
                                        "infinilm", "infinitorch"):
        return parts[1]
    return parts[0]


def ref_kind(ref):
    if isinstance(ref, str):
        if ref.startswith("W:"):
            return "W"
        if ref.startswith("c:"):
            return "c"
        if ref.startswith("in:"):
            return "in"
        if ref.startswith("n"):
            return "n"
    return "?"


def const(ref):
    return json.loads(ref[2:]) if isinstance(ref, str) and ref.startswith("c:") else ref


# ---------------------------------------------------------------------------------------
# 2. raw census
# ---------------------------------------------------------------------------------------
def raw_census(plan):
    c = Counter(base_op(n["op"]) for n in plan["nodes"])
    unknown = sorted(o for o in c if o not in RAW_VIEW and o not in RAW_NATIVE and o not in RAW_BRIDGE
                     and o not in RAW_FACE and o not in RAW_GUARD and o not in RAW_MOE
                     and o not in RAW_DECLINE)
    return {"nodes": sum(c.values()), "distinct": len(c), "census": dict(c.most_common()), "unknown": unknown}


def validate_raw(plan):
    rc = raw_census(plan)
    if rc["unknown"]:
        raise PlanDecline("validate_raw", ",".join(rc["unknown"]),
                          "ATen op outside the sanctioned raw registries",
                          hint="add a lowering rule (plan_ir.RAW_*) or a face; never a silent fallback",
                          detail=f"nodes={rc['nodes']}")
    if plan["provenance"].get("graphs", 1) != 1:
        raise PlanDecline("validate_raw", "graphs", "artifact has graph breaks (strict=False subgraphs)",
                          detail=str(plan["provenance"].get("graphs")))
    return rc


# ---------------------------------------------------------------------------------------
# 3. lower
# ---------------------------------------------------------------------------------------
class _Graph:
    def __init__(self, plan):
        self.plan = plan
        self.nodes = {n["id"]: n for n in plan["nodes"]}
        self.order = [n["id"] for n in plan["nodes"]]
        self.users = defaultdict(list)
        for n in plan["nodes"]:
            for a in n["args"]:
                for item in (a if isinstance(a, list) else [a]):
                    if isinstance(item, str) and item in self.nodes:
                        self.users[item].append(n["id"])
        self.alias = {}        # folded node -> the id it resolves to
        self.consumed = set()  # node ids folded into a lowered op
        self.weights = plan["weights"]

    def resolve(self, rid):
        # follow aliases through guards / folded views
        seen = 0
        while rid in self.alias and seen < 64:
            rid = self.alias[rid]
            seen += 1
        return rid

    def node(self, rid):
        rid = self.resolve(rid)
        return self.nodes.get(rid) if isinstance(rid, str) else None

    def op(self, rid):
        n = self.node(rid)
        return base_op(n["op"]) if n else None

    def wkey(self, ref):
        """W:<placeholder> -> HF state-dict key."""
        return self.weights[ref[2:]]["key"] if isinstance(ref, str) and ref.startswith("W:") else None

    def only_user(self, rid):
        u = [x for x in self.users.get(self.resolve(rid), []) if x not in self.consumed]
        return u[0] if len(u) == 1 else None


def _match_rmsnorm(g, rid):
    """HF RMSNorm island anchored at rsqrt: to(x,f32) -> pow -> mean -> +eps -> rsqrt -> mul(x) -> to -> mul(w)."""
    n = g.node(rid)
    if not n or base_op(n["op"]) != "rsqrt":
        return None
    add = g.node(n["args"][0])
    if not add or base_op(add["op"]) != "add":
        return None
    eps = const(add["args"][1])
    mean = g.node(add["args"][0])
    if not mean or base_op(mean["op"]) != "mean":
        return None
    pw = g.node(mean["args"][0])
    if not pw or base_op(pw["op"]) != "pow":
        return None
    x32 = g.node(pw["args"][0])
    if not x32 or base_op(x32["op"]) != "to":
        return None
    x = g.resolve(x32["args"][0])
    mul_xr = g.only_user(rid)
    if not mul_xr or base_op(g.node(mul_xr)["op"]) != "mul":
        return None
    y = mul_xr
    # optional to(dtype) back
    uy = g.only_user(y)
    if uy and base_op(g.node(uy)["op"]) == "to":
        y = uy
        uy = g.only_user(y)
    if not uy or base_op(g.node(uy)["op"]) != "mul":
        return None
    args = g.node(uy)["args"]
    w = next((a for a in args if ref_kind(a) == "W"), None)
    if w is None:
        return None
    folded = [x32["id"], pw["id"], mean["id"], add["id"], rid, mul_xr]
    if y != mul_xr:
        folded.append(y)
    folded.append(uy)
    return {"kind": "rms_norm", "out": uy, "x": x, "w": g.wkey(w), "eps": eps, "folded": folded,
            "shape": g.node(uy)["shape"], "dtype": g.node(uy)["dtype"]}


def _rotate_half(g, rid):
    """cat([neg(slice(x, d, 0, h)), slice(x, d, h, None)], -1) -> (x, folded)."""
    n = g.node(rid)
    if not n or base_op(n["op"]) != "cat":
        return None
    parts = None
    # export keeps the list operand as a node list in args (we flattened lists to c:[...]) —
    # find the neg and the second slice through the users of the same x instead
    return None


def _match_rope(g, rid, cos_id, sin_id):
    """q*cos + rotate_half(q)*sin -> face.rope.  rotate_half = cat([neg(slice q), slice q], -1);
    cos/sin leaves are the (possibly to/unsqueeze-d) descendants of the cos/sin nodes."""
    n = g.node(rid)
    if not n or base_op(n["op"]) != "add":
        return None
    a, b = g.resolve(n["args"][0]), g.resolve(n["args"][1])
    ma, mb = g.node(a), g.node(b)
    if not ma or not mb or base_op(ma["op"]) != "mul" or base_op(mb["op"]) != "mul":
        return None
    for xm, rm in ((ma, mb), (mb, ma)):
        x = next((t for t in xm["args"] if ref_kind(t) == "n" and t not in (cos_id, sin_id)), None)
        if x is None:
            continue
        rh = next((t for t in rm["args"] if ref_kind(t) == "n"), None)
        cat = g.node(rh) if rh else None
        if not cat or base_op(cat["op"]) != "cat":
            continue
        folded = {rh, xm["id"], rm["id"], rid}
        folded.update(_ancestors_consumable(g, rh, stop={g.resolve(x), cos_id, sin_id}))
        return {"kind": "face.rope", "out": rid, "x": g.resolve(x), "cos": cos_id, "sin": sin_id,
                "folded": sorted(folded), "shape": n["shape"], "dtype": n["dtype"]}
    return None


def _node_refs(args):
    for a in args:
        for item in (a if isinstance(a, list) else [a]):
            if ref_kind(item) == "n":
                yield item


def _ancestors_consumable(g, rid, stop):
    """All node ancestors of rid (list operands included), stopping at weights/inputs/nodes in ``stop``."""
    out, stack = [], [rid]
    while stack:
        cur = stack.pop()
        cur = g.resolve(cur)
        if cur in out or cur in stop or ref_kind(cur) != "n":
            continue
        n = g.node(cur)
        if n is None:
            continue
        out.append(n["id"])
        stack.extend(_node_refs(n["args"]))
    return out


def lp_outputs_placeholder(plan):
    return [o for o in plan.get("outputs", []) if isinstance(o, str)]


def lower(plan, tp_table=DEFAULT_TP_TABLE, fuse_qkv=True, fuse_gateup=True, device_profile=None):
    """Two phases: (A) pattern matches fold whole subgraphs into lowered ops, anchored at a
    representative node; (B) a linear sweep emits anchors in program order and lowers the rest.
    Order matters: islands (rms) -> rope -> rope table -> attention/KV -> MLP -> QKV, so that
    ancestor walks of a face stop at nodes another match already owns.

    ``device_profile`` ("cpu"|"mars", M17-IR-M5 W1): None (the default) keeps the emitted
    lowering byte-identical to today. A profile runs the SAME lowering and then applies the
    device's fusion decisions as a RECORDING pass (``profile_variants`` below): it marks the
    lowered add+rms_norm pairs the device's runtime submits as ONE fused kernel. It does not
    restructure SSA — the vendored IrModel runtime decides split-vs-fused itself (rmsnorm.cpp
    ``forward_inplace``), so the variant is the derivation record + the preflight input, and
    the plan stays portable (base plan untouched)."""
    g = _Graph(plan)
    for rid in g.order:                      # export guards are no-ops — fold first
        n = g.nodes[rid]
        if base_op(n["op"]) in RAW_GUARD or base_op(n["op"]) in ("detach_", "lift_fresh_copy") \
                or (base_op(n["op"]) == "add_" and n.get("shape") == []):
            g.alias[rid] = g.resolve(n["args"][0])
            g.consumed.add(rid)

    derived, matches = {}, {}                # anchor node id -> [lowered ops]

    def own(op):
        """Register op under its anchor and claim every node id it defines."""
        matches.setdefault(op["anchor"], []).append(op)
        for f in op.pop("folded", []):
            g.consumed.add(f)
        for k in ("out", "out2"):
            if op.get(k) and ref_kind(op[k]) == "n":
                g.consumed.add(g.resolve(op[k]) if op.get("alias_out", True) else op[k])

    def layer_of(key):
        m = re.search(r"layers\.(\d+)\.", key or "")
        return int(m.group(1)) if m else None

    def shard_of(key):
        if key is None:
            return None, None
        k = re.sub(r"^layers\.\d+\.", "", key)
        for pat, kind, dim in tp_table:
            if re.search(pat, k):
                return kind, dim
        return None, None

    # ---- A1: RMSNorm islands (anchor = final mul(w, ·)) -------------------------------
    for rid in g.order:
        if g.op(rid) == "rsqrt" and rid not in g.consumed:
            m = _match_rmsnorm(g, rid)
            if m:
                own({"kind": "rms_norm", "anchor": m["out"], "out": m["out"], "x": m["x"], "key": m["w"],
                     "eps": m["eps"], "layer": layer_of(m["w"]), "shard": "replicated",
                     "shape": m["shape"], "dtype": m["dtype"], "folded": m["folded"]})
    # ---- SB: Source-B (vllm) passes — the W0 census deltas lowered 1:1 to the Source-A faces.
    #      Gated on provenance source=vllm; every pattern is specific to the vllm graph shape,
    #      so these no-op on Source A artifacts.
    if plan["provenance"].get("source") == "vllm":
        cfgc = plan["config"]
        _hd = cfgc.get("head_dim") or cfgc["hidden_size"] // cfgc["num_attention_heads"]
        _qw, _kvw = cfgc["num_attention_heads"] * _hd, cfgc["num_key_value_heads"] * _hd
        _inter = cfgc["intermediate_size"]
        # SB0: vllm_ir.rms_norm -> native rms_norm (direct op; replaces Source A's pow/mean/rsqrt bridge)
        for rid in g.order:
            n = g.nodes[rid]
            if n["op"] == "vllm_ir.rms_norm":
                wk = g.wkey(n["args"][1])
                own({"kind": "rms_norm", "anchor": rid, "out": rid, "x": g.resolve(n["args"][0]), "key": wk,
                     "eps": const(n["args"][2]), "layer": layer_of(wk), "shard": "replicated",
                     "shape": n["shape"], "dtype": n["dtype"], "folded": []})
        # SB1: fused_add_rms_norm.maybe_inplace(x, residual, w, eps) -> add + rms_norm pair.
        #      out0 = rms(residual+x), out1 = residual+x (the running residual).
        for rid in g.order:
            n = g.nodes[rid]
            if n["op"] != "vllm_ir.fused_add_rms_norm":
                continue
            x, res = g.resolve(n["args"][0]), g.resolve(n["args"][1])
            wk = g.wkey(n["args"][2])
            eps = const(n["args"][3])
            g0 = g1 = None
            for u in g.users.get(rid, []):
                un = g.nodes[u]
                if un["op"] == "<built-in function getitem>":
                    if const(un["args"][1]) == 0:
                        g0 = u
                    else:
                        g1 = u
            if g1 is not None:
                own({"kind": "add", "anchor": rid, "out": g1, "args": [x, res], "key": None, "layer": None,
                     "shape": g.nodes[g1]["shape"], "dtype": g.nodes[g1]["dtype"], "folded": []})
                add_out = g1
            else:
                add_out = rid + "_res"                 # residual out DCE'd by dynamo; fresh SSA name
                own({"kind": "add", "anchor": rid, "out": add_out, "args": [x, res], "key": None, "layer": None,
                     "shape": g.nodes[g0]["shape"], "dtype": g.nodes[g0]["dtype"], "folded": [],
                     "alias_out": False})
            own({"kind": "rms_norm", "anchor": rid, "out": g0, "x": add_out, "key": wk, "eps": eps,
                 "layer": layer_of(wk), "shard": "replicated", "shape": g.nodes[g0]["shape"],
                 "dtype": g.nodes[g0]["dtype"], "folded": [rid]})
        # SB2: rope — cos/sin leaves descend from index_select(cos_sin_cache, 0, positions).
        def _leaf(rid):
            cur = g.resolve(rid)
            while True:
                u = g.only_user(cur)
                if not u or u in g.consumed:
                    return cur
                un = g.node(u)
                if g.op(u) in ("to", "unsqueeze") or (g.op(u) == "mul" and any(ref_kind(a) == "c" and const(a) == 1.0 for a in un["args"])):
                    cur = u
                else:
                    return cur
        def _down(rid):
            cur = rid
            while True:
                nn = g.node(cur)
                if nn and base_op(nn["op"]) in ("to", "unsqueeze") and nn["args"]:
                    cur = g.resolve(nn["args"][0])
                else:
                    return cur
        sels = [rid for rid in g.order if g.nodes[rid]["op"] == "method:index_select"]
        pairs = []
        for s in sels:
            chunk = next((u for u in g.users.get(s, []) if g.nodes[u]["op"] == "method:chunk"), None)
            c0 = s0 = None
            for u in g.users.get(chunk, []):
                un = g.nodes[u]
                if un["op"] == "<built-in function getitem>":
                    if const(un["args"][1]) == 0:
                        c0 = u
                    else:
                        s0 = u
            pairs.append((_leaf(c0), _leaf(s0)))
        if pairs:
            cos0, sin0 = pairs[0]
            all_leaves = {c for p in pairs for c in p}
            folded = set()
            for c, s in pairs:
                folded.update(_ancestors_consumable(g, c, stop=set(g.consumed)))
                folded.update(_ancestors_consumable(g, s, stop=set(g.consumed)))
            own({"kind": "face.rope_table", "anchor": cos0, "out": cos0, "out2": sin0, "cos": cos0,
                 "sin": sin0, "layer": None, "shape": g.node(cos0)["shape"], "dtype": g.node(cos0)["dtype"],
                 "folded": sorted(folded - {cos0, sin0})})
            for rid in g.order:
                n = g.nodes[rid]
                if n["op"] != "aten.sub" or rid in g.consumed:
                    continue
                ma, mb = g.node(g.resolve(n["args"][0])), g.node(g.resolve(n["args"][1]))
                if not ma or not mb or base_op(ma["op"]) != "mul" or base_op(mb["op"]) != "mul":
                    continue
                def split_mul(m):
                    a, b = g.resolve(m["args"][0]), g.resolve(m["args"][1])
                    da, db = _down(a), _down(b)
                    if da in all_leaves:
                        return b
                    if db in all_leaves:
                        return a
                    return None
                x1, x2 = split_mul(ma), split_mul(mb)
                if x1 is None or x2 is None:
                    continue
                muls_x1 = [u for u in g.users.get(x1, []) if base_op(g.node(u)["op"]) == "mul" and u != g.resolve(n["args"][0])]
                if len(muls_x1) != 1:
                    continue
                o2 = g.only_user(muls_x1[0])
                if o2 is None or g.node(o2)["op"] != "aten.add":
                    continue
                cat = g.only_user(rid)
                if cat is None or g.node(cat)["op"] != "aten.cat" \
                        or g.resolve(o2) not in list(_node_refs(g.node(cat)["args"])):
                    continue
                rot = g.resolve(g.nodes[x1]["args"][0])      # aten.chunk(q_rot, 2)
                x = g.resolve(g.node(rot)["args"][0])        # getitem(query, (..., slice))
                xg = g.node(x)
                if xg is not None and xg["op"] == "<built-in function getitem" + ">" and isinstance(xg["args"][1], list):
                    x = g.resolve(xg["args"][0])             # the pre-rope tensor
                chain, c = [], cat
                while True:
                    chain.append(c)
                    u = g.only_user(c)
                    if u and g.node(u)["op"] in ("aten.cat", "method:reshape", "method:to"):
                        c = u
                    else:
                        break
                out = next((nn for nn in reversed(chain) if g.node(nn)["shape"] == g.node(x)["shape"]), chain[-1])
                folded = set(_ancestors_consumable(g, cat, stop={x} | all_leaves)) | (set(chain) - {out})
                folded.discard(out)
                own({"kind": "face.rope", "anchor": rid, "out": out, "x": x, "cos": cos0, "sin": sin0,
                     "layer": None, "shape": g.node(out)["shape"], "dtype": g.node(out)["dtype"],
                     "folded": sorted(folded)})
        # SB3: fused qkv linear (vllm qkv_proj) -> Source-A QKV recipe (derived concat + narrows)
        for rid in g.order:
            n = g.nodes[rid]
            if rid in g.consumed or n["op"] != "aten.linear":
                continue
            key = g.wkey(n["args"][1]) or ""
            li = layer_of(key)
            if li is None:
                continue
            if key.endswith("self_attn.q_proj.weight"):
                split = next((u for u in g.users.get(rid, []) if g.nodes[u]["op"] == "method:split"), None)
                if split is None:
                    continue
                gets = {}
                for u in g.users.get(split, []):
                    un = g.nodes[u]
                    if un["op"] == "<built-in function getitem>":
                        gets[const(un["args"][1])] = u
                if set(gets) != {0, 1, 2}:
                    continue
                widths = [_qw, _kvw, _kvw]
                name = f"W_qkv_L{li}"
                derived[name] = {"parts": [f"layers.{li}.self_attn.{p}_proj.weight" for p in ("q", "k", "v")],
                                 "dim": 0, "per_rank": True, "kind": "col_local", "widths": widths}
                full = list(n["shape"][:-1]) + [sum(widths)]
                own({"kind": "matmul", "anchor": rid, "out": rid, "x": g.resolve(n["args"][0]), "w": n["args"][1],
                     "key": key, "derived": name, "shard": "col_local", "shard_dim": 0, "layer": li,
                     "shape": full, "dtype": n["dtype"], "folded": [split]})
                off = 0
                for idx, wdt in enumerate(widths):
                    own({"kind": "narrow", "anchor": rid, "out": gets[idx], "x": rid, "dim": len(full) - 1,
                         "start": off, "len": wdt, "layer": li, "shape": g.nodes[gets[idx]]["shape"],
                         "dtype": g.nodes[gets[idx]]["dtype"], "folded": []})
                    off += wdt
            elif key.endswith("mlp.gate_proj.weight"):
                gets = [u for u in g.users.get(rid, []) if g.nodes[u]["op"] == "<built-in function getitem>"]
                if len(gets) != 2:
                    continue
                def _slice_of(u):
                    sl = g.nodes[u]["args"][1]
                    return str(const(sl)) if isinstance(sl, str) and sl.startswith("c:") else str(sl)
                gate_get = next((u for u in gets if "slice(None" in _slice_of(u)), None)
                if gate_get is None:
                    continue
                sil = next((u for u in g.users.get(gate_get, []) if g.op(u) == "silu"), None)
                mul = next((u for u in g.users.get(sil, []) if g.op(u) == "mul"), None) if sil else None
                down = g.only_user(mul) if mul else None
                if not (sil and mul and down and g.node(down)["op"] == "aten.linear"):
                    continue
                up_get = next(u for u in gets if u != gate_get)
                name = f"W_gateup_L{li}"
                derived[name] = {"parts": [key, f"layers.{li}.mlp.up_proj.weight"], "dim": 0, "per_rank": True,
                                 "kind": "col", "widths": [_inter, _inter]}
                kind, dim = shard_of(key)
                own({"kind": "matmul", "anchor": rid, "out": rid, "x": g.resolve(n["args"][0]), "w": n["args"][1],
                     "key": key, "derived": name, "shard": kind, "shard_dim": dim, "layer": li,
                     "shape": list(n["shape"][:-1]) + [2 * _inter], "dtype": n["dtype"],
                     "folded": [gate_get, sil, up_get]})
                own({"kind": "silu_and_mul", "anchor": rid, "out": mul, "x": rid, "layer": li,
                     "shape": list(n["shape"][:-1]) + [_inter], "dtype": n["dtype"], "folded": []})
                dk = g.wkey(g.node(down)["args"][1])
                own({"kind": "matmul", "anchor": rid, "out": down, "x": mul, "w": g.node(down)["args"][1],
                     "key": dk, "shard": shard_of(dk)[0], "shard_dim": shard_of(dk)[1], "layer": li,
                     "shape": g.node(down)["shape"], "dtype": g.node(down)["dtype"], "folded": []})
                if shard_of(dk)[0] == "row":
                    own({"kind": "ar", "anchor": rid, "out": down + "_ar", "x": down, "layer": li,
                         "shape": g.node(down)["shape"], "dtype": g.node(down)["dtype"], "folded": [],
                         "alias_out": False})
                    g.alias[down] = down + "_ar"
        # SB4: vllm unified attention + kv update -> face.kv_write + face.attn_kv
        def _back(rid):
            """Step back through unconsumed views to the face's operand (rope out / narrow out)."""
            cur = g.resolve(rid)
            while True:
                n = g.node(cur)
                if n is None or cur in g.consumed or base_op(n["op"]) not in RAW_VIEW or not n["args"]:
                    return cur
                cur = g.resolve(n["args"][0])
        for rid in g.order:
            n = g.nodes[rid]
            if n["op"] == "vllm.unified_kv_cache_update":
                own({"kind": "face.kv_write", "anchor": rid, "out": rid + "_kv", "k": _back(n["args"][0]),
                     "v": _back(n["args"][1]), "idx": "in:cache_position", "layer": None, "shape": None,
                     "dtype": None, "folded": [], "alias_out": False})
            elif n["op"] == "vllm.unified_attention_with_output":
                outv = g.resolve(n["args"][3])
                folded = {outv, rid}
                folded.update(_ancestors_consumable(g, outv, stop=set(g.consumed)))
                for a in (n["args"][0], n["args"][1], n["args"][2]):
                    ar = g.resolve(a)
                    folded.add(ar)
                    folded.update(_ancestors_consumable(g, ar, stop=set(g.consumed) | {outv}))
                for v_ in n.get("attrs", {}).values():
                    if isinstance(v_, str) and v_ in g.nodes:
                        folded.add(g.resolve(v_))
                own({"kind": "face.attn_kv", "anchor": rid, "out": outv, "q": _back(n["args"][0]),
                     "k": _back(n["args"][1]), "v": _back(n["args"][2]), "layer": None,
                     "shape": g.node(outv)["shape"], "dtype": g.node(outv)["dtype"], "folded": sorted(folded)})

    # ---- A2: RoPE (anchor = q*cos + rh(q)*sin) and the rope table (anchor = cos) ---------
    def leaf(rid):
        """cos/sin leaf = the node the rope muls consume: follow single-user to/unsqueeze and
        the default-scaling mul(·, 1.0) chain."""
        cur = g.resolve(rid)
        while True:
            u = g.only_user(cur)
            if not u or u in g.consumed:
                return cur
            un = g.node(u)
            if g.op(u) in ("to", "unsqueeze") or (g.op(u) == "mul" and any(ref_kind(a) == "c" and const(a) == 1.0 for a in un["args"])):
                cur = u
            else:
                return cur
    cos_root = next((g.resolve(r) for r in g.order if g.op(r) == "cos"), None)
    sin_root = next((g.resolve(r) for r in g.order if g.op(r) == "sin"), None)
    cos_id = leaf(cos_root) if cos_root else None
    sin_id = leaf(sin_root) if sin_root else None
    if cos_id and sin_id:
        for rid in g.order:
            if g.op(rid) == "add" and rid not in g.consumed:
                m = _match_rope(g, rid, cos_id, sin_id)
                if m:
                    own({"kind": "face.rope", "anchor": rid, "out": rid, "x": m["x"], "cos": cos_id,
                         "sin": sin_id, "layer": None, "shape": m["shape"], "dtype": m["dtype"],
                         "folded": m["folded"]})
        folded = set()
        for t in (cos_id, sin_id):
            folded.update(_ancestors_consumable(g, t, stop=set(g.consumed)))
        if os.environ.get("INFINITORCH_PLAN_IR_DEBUG"):
            print(f"[plan_ir.debug] cos_root={cos_root} cos_id={cos_id} sin_root={sin_root} sin_id={sin_id} folded={sorted(folded)}")
        own({"kind": "face.rope_table", "anchor": cos_id, "out": cos_id, "out2": sin_id, "cos": cos_id,
             "sin": sin_id, "layer": None, "shape": g.node(cos_id)["shape"], "dtype": g.node(cos_id)["dtype"],
             "folded": sorted(folded - {cos_id, sin_id}), "alias_out": True})
    # ---- A5: QKV fusion (anchor = q linear) -----------------------------------------------
    for rid in g.order:
        n = g.node(rid)
        if not n or rid in g.consumed or base_op(n["op"]) != "linear" or not fuse_qkv:
            continue
        key = g.wkey(n["args"][1])
        if not (key and re.search(r"self_attn\.q_proj\.weight$", key)):
            continue
        x = g.resolve(n["args"][0])
        sibs = {}
        for u in g.order:
            m = g.nodes[u]
            if u in g.consumed or base_op(m["op"]) != "linear" or g.resolve(m["args"][0]) != x:
                continue
            k2 = g.wkey(m["args"][1]) or ""
            mm = re.search(r"self_attn\.(k|v)_proj\.weight$", k2)
            if mm:
                sibs[mm.group(1)] = u
        if set(sibs) != {"k", "v"}:
            continue
        li = layer_of(key)
        name = f"W_qkv_L{li}"
        trio = [("q", rid), ("k", sibs["k"]), ("v", sibs["v"])]
        derived[name] = {"parts": [g.wkey(g.node(s)["args"][1]) for _, s in trio], "dim": 0, "per_rank": True,
                         "kind": "col_local", "widths": [g.node(s)["shape"][-1] for _, s in trio]}
        kind, dim = shard_of(key)
        full = list(g.node(rid)["shape"][:-1]) + [sum(g.node(s)["shape"][-1] for _, s in trio)]
        own({"kind": "matmul", "anchor": rid, "out": rid + "_qkv", "x": x, "w": n["args"][1], "key": key,
             "derived": name, "shard": kind, "shard_dim": dim, "layer": li, "shape": full,
             "dtype": g.node(rid)["dtype"], "folded": [], "alias_out": False})
        off = 0
        for tag, s in trio:
            w = g.node(s)["shape"][-1]
            own({"kind": "narrow", "anchor": rid, "out": s, "x": rid + "_qkv", "dim": 2, "start": off, "len": w,
                 "layer": li, "shape": g.node(s)["shape"], "dtype": g.node(s)["dtype"], "folded": []})
            off += w

    # ---- A3: attention + KV write (anchor = scaled_dot_product_attention) — LAST, so its
    #           ancestor walks stop at the nodes the earlier matches already own ----------------
    for rid in g.order:
        if g.op(rid) == "scaled_dot_product_attention" and rid not in g.consumed:
            n = g.node(rid)
            q = g.resolve(n["args"][0])
            kv_new, kv_idx, folded = [], None, set()
            for arg in n["args"][1:3]:
                for a in _ancestors_consumable(g, g.resolve(arg), stop=set(g.consumed) | {q}):
                    folded.add(a)
                    if g.op(a) == "index_copy_":
                        nn = g.node(a)
                        kv_idx = g.resolve(nn["args"][2])
                        kv_new.append(g.resolve(nn["args"][3]))
            if len(n["args"]) > 3:
                folded.update(_ancestors_consumable(g, g.resolve(n["args"][3]), stop=set(g.consumed)))
            ops = []
            if len(kv_new) == 2:
                ops.append({"kind": "face.kv_write", "anchor": rid, "out": rid + "_kv", "k": kv_new[0],
                            "v": kv_new[1], "idx": kv_idx, "layer": None, "shape": None, "dtype": None,
                            "folded": [], "alias_out": False})
            ops.append({"kind": "face.attn_kv", "anchor": rid, "out": rid, "q": q,
                        "k": kv_new[0] if kv_new else g.resolve(n["args"][1]),
                        "v": kv_new[1] if kv_new else g.resolve(n["args"][2]),
                        "layer": None, "shape": n["shape"], "dtype": n["dtype"], "folded": sorted(folded)})
            for op in ops:
                own(op)
    # ---- A4: MLP  gate/up -> fused GEMM -> silu_and_mul -> down (anchor = gate linear) ------
    for rid in g.order:
        n = g.node(rid)
        if not n or rid in g.consumed or base_op(n["op"]) != "linear" or not fuse_gateup:
            continue
        key = g.wkey(n["args"][1])
        if not (key and re.search(r"mlp\.gate_proj\.weight$", key)):
            continue
        x = g.resolve(n["args"][0])
        up = next((u for u in g.order if u not in g.consumed and base_op(g.nodes[u]["op"]) == "linear"
                   and g.resolve(g.nodes[u]["args"][0]) == x
                   and (g.wkey(g.nodes[u]["args"][1]) or "").endswith("mlp.up_proj.weight")), None)
        sil = next((u for u in g.users.get(rid, []) if g.op(u) == "silu"), None)
        mul = next((u for u in g.users.get(sil, []) if g.op(u) == "mul"), None) if sil else None
        down = g.only_user(mul) if mul else None
        if not (up and sil and mul and down and base_op(g.node(down)["op"]) == "linear"):
            continue
        li = layer_of(key)
        name = f"W_gateup_L{li}"
        gw, uw = g.node(rid)["shape"][-1], g.node(up)["shape"][-1]
        derived[name] = {"parts": [key, g.wkey(g.node(up)["args"][1])], "dim": 0, "per_rank": True, "kind": "col",
                         "widths": [gw, uw]}
        kind, dim = shard_of(key)
        own({"kind": "matmul", "anchor": rid, "out": rid, "x": x, "w": n["args"][1], "key": key, "derived": name,
             "shard": kind, "shard_dim": dim, "layer": li, "shape": list(g.node(rid)["shape"][:-1]) + [gw + uw],
             "dtype": g.node(rid)["dtype"], "folded": [up, sil]})
        own({"kind": "silu_and_mul", "anchor": rid, "out": mul, "x": rid, "layer": li,
             "shape": list(g.node(rid)["shape"][:-1]) + [gw], "dtype": g.node(rid)["dtype"], "folded": []})
        own({"kind": "matmul", "anchor": rid, "out": down, "x": mul, "w": g.node(down)["args"][1],
             "key": g.wkey(g.node(down)["args"][1]), "shard": shard_of(g.wkey(g.node(down)["args"][1]))[0],
             "shard_dim": shard_of(g.wkey(g.node(down)["args"][1]))[1], "layer": li,
             "shape": g.node(down)["shape"], "dtype": g.node(down)["dtype"], "folded": []})
        dk = g.wkey(g.node(down)["args"][1])
        if shard_of(dk)[0] == "row":
            own({"kind": "ar", "anchor": rid, "out": down + "_ar", "x": down, "layer": li,
                 "shape": g.node(down)["shape"], "dtype": g.node(down)["dtype"], "folded": [], "alias_out": False})
            g.alias[down] = down + "_ar"
    # ---- A6: MoE face by reachability (anchor = the opaque expert GEMM op) ----------------------
    def _expand(seed):
        """Region = everything the expert GEMMs read (ancestors) and everything they feed
        (descendants) up to the layer's residual add; stops at nodes other matches own."""
        region = {g.resolve(seed)}
        while True:
            grew = False
            for rid in list(region):
                n = g.node(rid)
                if n is None:
                    continue
                for a in _node_refs(n["args"]):                      # ancestors
                    a = g.resolve(a)
                    if a not in region and a not in g.consumed:
                        region.add(a)
                        grew = True
                for u in g.users.get(rid, []):                      # descendants
                    u = g.resolve(u)
                    if u in region or u in g.consumed:
                        continue
                    un = g.node(u)
                    if un is not None and base_op(un["op"]) == "add":
                        continue                                   # the residual add stays an op
                    region.add(u)
                    grew = True
            if not grew:
                return region

    anchors = [rid for rid in g.order if rid not in g.consumed and base_op(g.nodes[rid]["op"]) in RAW_FACE
               and RAW_FACE[base_op(g.nodes[rid]["op"])] == "face.moe"]
    groups = []                                                  # [region sets], merged on overlap
    for rid in anchors:
        if any(rid in r for r in groups):
            continue
        region = _expand(rid)
        groups = [r for r in groups if not (r & region)] + [r for r in groups if (r & region)]
        merged = set(region)
        for r in list(groups):
            if r & region:
                merged |= r
                groups.remove(r)
        groups.append(merged)
    for region in groups:
        keys = []
        for rid in sorted(region, key=lambda x: int(x[1:]) if x[1:].isdigit() else 0):
            for a in g.nodes[rid]["args"]:
                for item in (a if isinstance(a, list) else [a]):
                    if ref_kind(item) == "W":
                        k = g.wkey(item)
                        if k not in keys:
                            keys.append(k)
        li = next((layer_of(k) for k in keys if layer_of(k) is not None), None)
        x_in = None
        for rid in region:
            for a in _node_refs(g.nodes[rid]["args"]):
                a = g.resolve(a)
                if a not in region and ref_kind(a) == "n":
                    x_in = a
        outs = [rid for rid in region if all(g.resolve(u) in region for u in g.users.get(rid, []))]
        out = g.resolve(outs[0]) if outs else sorted(region)[0]
        own({"kind": "face.moe", "anchor": sorted(region)[0], "out": out, "x": x_in, "keys": keys, "layer": li,
             "shape": g.node(out)["shape"], "dtype": g.node(out)["dtype"], "folded": sorted(region - {out}),
             "alias_out": False})
        if li is not None:
            own({"kind": "ar", "anchor": sorted(region)[0], "out": out + "_ar", "x": out, "layer": li,
                 "shape": g.node(out)["shape"], "dtype": g.node(out)["dtype"], "folded": [], "alias_out": False})
            g.alias[out] = out + "_ar"

    # ---- B: linear sweep — anchors fire, plain ops lower, leftovers decline ----------------
    ops, emitted = [], {}
    stub_outs = set()      # node ids defined by a RAW_DECLINE stub (their getitems alias)

    def emit(op):
        op["id"] = f"L{len(ops)}"
        ops.append(op)
        if op.get("out") and ref_kind(op["out"]) == "n":
            emitted[g.resolve(op["out"])] = op["id"]
        if op.get("out2") and ref_kind(op["out2"]) == "n":
            emitted[g.resolve(op["out2"])] = op["id"] + "_sin"
        op.pop("anchor", None)

    def plain_matmul(rid, n):
        key = g.wkey(n["args"][1])
        kind, dim = shard_of(key)
        emit({"kind": "matmul", "out": rid, "x": g.resolve(n["args"][0]), "w": n["args"][1], "key": key,
              "shard": kind, "shard_dim": dim, "layer": layer_of(key), "shape": n["shape"], "dtype": n["dtype"]})
        if kind == "row":
            emit({"kind": "ar", "out": rid + "_ar", "x": rid, "layer": layer_of(key), "shape": n["shape"],
                  "dtype": n["dtype"]})
            g.alias[rid] = rid + "_ar"

    for rid in g.order:
        if rid in matches:
            for op in matches[rid]:
                emit(op)
            continue
        if rid in g.consumed:
            continue
        n = g.node(rid)
        if n is None:
            continue
        b = base_op(n["op"])
        if b == "linear":
            plain_matmul(rid, n)
            continue
        if b in ("add", "mul", "embedding"):
            args = [g.resolve(a) if ref_kind(a) == "n" else a for a in n["args"]]
            key = next((g.wkey(a) for a in args if ref_kind(a) == "W"), None)
            emit({"kind": {"add": "add", "mul": "mul", "embedding": "embedding"}[b], "out": rid, "args": args,
                  "key": key, "layer": layer_of(key), "shard": "replicated" if key else None,
                  "shape": n["shape"], "dtype": n["dtype"]})
            continue
        if b in RAW_VIEW:
            args = [g.resolve(a) if ref_kind(a) == "n" else a for a in n["args"]]
            emit({"kind": "view", "view": b, "out": rid, "args": args, "layer": None, "shape": n["shape"],
                  "dtype": n["dtype"]})
            continue
        if b in RAW_DECLINE:
            emit({"kind": "stub", "mechanism": RAW_DECLINE[b], "op": n["op"], "out": rid,
                  "args": [g.resolve(a) if ref_kind(a) == "n" else a for a in n["args"]],
                  "layer": None, "shape": n["shape"], "dtype": n["dtype"]})
            stub_outs.add(rid)
            continue
        if b == "<built-in function getitem>" and g.resolve(n["args"][0]) in stub_outs:
            g.alias[rid] = g.resolve(n["args"][0])      # tuple-element access on a stub output
            g.consumed.add(rid)
            continue
        emit({"kind": "UNLOWERED", "op": n["op"], "out": rid, "args": n["args"], "layer": None,
              "shape": n["shape"], "dtype": n["dtype"]})

    # dead-view elimination: producers whose outputs no surviving op reads (mask-arithmetic leftovers)
    while True:
        used = set()
        for op in ops:
            used.update(_node_refs(op.get("args", [])))
            used.update(op[k] for k in ("x", "k", "v", "q", "cos", "sin", "idx") if k in op and ref_kind(op[k]) == "n")
        used.update(o for o in lp_outputs_placeholder(plan) if isinstance(o, str))
        dead = [op for op in ops if op["kind"] in ("view", "UNLOWERED") and op.get("out") not in used]
        if not dead:
            break
        for op in dead:
            ops.remove(op)

    # layer indices for face ops inherit from their neighbouring matmul in program order
    cur = None
    for op in ops:
        if op.get("layer") is not None:
            cur = op["layer"]
        elif op["kind"] in ("view", "add", "mul", "face.kv_write", "face.attn_kv", "face.rope", "stub"):
            op["layer"] = cur          # per-layer ops without a weight key inherit their neighbours
    # faces with alias_out False still define their output: register them
    for op in ops:
        if op.get("out") and ref_kind(op["out"]) == "n":
            emitted.setdefault(g.resolve(op["out"]), op["id"])

    def repair(rid):
        """Reference to a node folded into a face (e.g. a view between the v narrow and the KV
        write): resolve to the nearest lowered ANCESTOR's output — pure views in between are the
        face's to apply."""
        r = g.resolve(rid)
        if r in emitted:
            return emitted[r]
        seen, stack = set(), [r]
        while stack:
            cur = stack.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            cur = g.resolve(cur)
            if cur in emitted:
                return emitted[cur]
            if ref_kind(cur) != "n":
                return cur                    # terminal: step input / weight / constant
            n = g.node(cur)
            if n is not None:
                stack.extend(_node_refs(n["args"]))
        return r

    for op in ops:   # resolve SSA references to lowered op ids
        names = [k for k in ("x", "k", "v", "q", "cos", "sin", "idx") if k in op]
        for k in names:
            if ref_kind(op[k]) == "n":
                op[k] = repair(op[k])
        op["args"] = [repair(a) if ref_kind(a) == "n" else a for a in op.get("args", [])]
        for k in ("out", "out2"):
            if op.get(k) and ref_kind(op[k]) == "n":
                op[k] = emitted.get(g.resolve(op[k]), op[k])
    return {"schema": SCHEMA, "sha256": plan["_sha256"], "provenance": plan["provenance"], "config": plan["config"],
            "ops": ops, "derived": derived, "inputs": plan["inputs"], "weights": plan["weights"],
            "outputs": [emitted.get(g.resolve(o), g.resolve(o)) for o in plan["outputs"] if isinstance(o, str)],
            **({"profile": _apply_profile(ops, device_profile)} if device_profile else {})}


PROFILE_VARIANT_SCHEMA = "infinilm-plan-profile-variant/0"


def _apply_profile(ops, device_profile):
    """M17-IR-M5 W1: apply a device profile's fusion decisions onto the lowered ops.

    The runtime resolution this records (read of csrc/layers/normalization/rmsnorm.cpp,
    ``RMSNorm::forward_inplace``, and the vendored templates 2026-12-22): the served IrModel
    graph does NOT take a plan flag — with a residual present, kMars (and cpu/nvidia/…)
    UNCONDITIONALLY submit ``infini::ops::FusedAddRmsNorm`` (symbol
    Operator<FusedAddRmsNorm, Device::Type 11> in the built _infinilm extension). The residual
    add never runs as a separate Add on mars. So the profile's job is (a) the lowered record
    matching what the runtime actually executes, and (b) the coverage preflight — not a
    runtime switch. Each add lowered op whose output feeds an rms_norm lowered op is marked
    ``fused_add_rms_norm``; the residual passthrough (the add's other use) stays SSA-identical.
    """
    prof = _profiles.get_profile(device_profile)
    fused_name = None
    f = prof["fusions"].get("add_rms_norm")
    if f and f.get("enabled"):
        fused_name = f["emit"]
    rms_ids = {op["out"]: op for op in ops if op["kind"] == "rms_norm"}
    pairs = []
    if fused_name:
        for op in ops:
            if op["kind"] != "add":
                continue
            user = next((r for r in ops if r["kind"] == "rms_norm"
                         and r.get("x") == op["out"]), None)
            if user is not None:
                op["fused"] = fused_name
                user["fused"] = fused_name
                pairs.append({"add": op["id"], "rms_norm": user["id"], "kind": fused_name,
                              "native": f["native"]})
    return {"schema": PROFILE_VARIANT_SCHEMA, "device": device_profile,
            "profiles_schema": _profiles.PROFILES_SCHEMA,
            "base_plan_sha256": None,          # filled by the sidecar writer
            "fused_op": fused_name, "fused_pairs": pairs,
            "coverage_gaps": _profiles.coverage_gaps(device_profile),
            "enabled_fusions": _profiles.enabled_fusions(device_profile)}


def coverage_preflight(lp, device, profile=None, cover_engine_faces=True):
    """M17-IR-M5 preflight: one-shot inventory of plan-native ops × device kernels (torch-free).

    Maps every lowered op kind to the device's native op via the profile's kernel_variants
    and checks each against the vendored inventory (profiles.check_inventory). Returns
    {covered, gaps, fusions_disabled} — a gap is named, never silent (the ni contract).

    W3 additions: ``profile`` overrides the built-in table (a synthetic device —
    e.g. an empty newdevice profile for the full-gap listing); ``cover_engine_faces``
    (default True keeps the historical behavior) lets a brand-new device report even
    the view/narrow/ar/face.* kinds as gaps — a device that ships no engine faces yet
    has NOTHING covered, which is exactly the full-gap inventory a port wants first."""
    prof = profile if profile is not None else _profiles.get_profile(device)
    variants = prof["kernel_variants"]
    kinds = Counter(op["kind"] for op in lp["ops"])
    covered, gaps = [], []
    for kind, n in sorted(kinds.items()):
        native = variants.get(kind)
        if native is None:
            if kind == "stub":
                # RAW_DECLINE stub: an unsupported region by construction —
                # never "covered", on any device (matches the generated gate
                # table, which omits it too).
                gaps.append({"kind": kind, "native": None, "count": n,
                             "reason": "raw-decline stub (named in native.unsupported) — no device kernel"})
                continue
            if cover_engine_faces and (kind in ("view", "narrow", "ar")
                                       or kind.startswith("face.")):
                native = kind + " (engine face / view — not a device kernel)"
                covered.append({"kind": kind, "native": native, "count": n})
            else:
                gaps.append({"kind": kind, "native": None, "count": n,
                             "reason": "no kernel_variants entry in the " + device + " profile"})
            continue
        if "|" in native:
            ok = any(_profiles.check_inventory(a, device) for a in native.split("|"))
            chosen = next((a.strip() for a in native.split("|")
                           if _profiles.check_inventory(a.strip(), device)), native)
        else:
            ok = _profiles.check_inventory(native, device)
            chosen = native
        entry = {"kind": kind, "native": chosen, "count": n}
        (covered if ok else gaps).append(
            entry if ok else {**entry, "reason": "op not in the vendored " + device + " inventory"})
    return {"device": device, "covered": covered, "gaps": gaps,
            "fusions_disabled": [{"pattern": name, "native": f["native"],
                                  "reason": f.get("coverage") + ": " + (
                                      "no infini::ops submit site in csrc" if f.get("coverage") == "vendored-only"
                                      else "disabled in profile")}
                                 for name, f in prof["fusions"].items() if not f.get("enabled")]}


def profile_sidecar(plan, device, out_path=None):
    """W1 variant artifact: a SIDEcar JSON ``<plan>.profile.<device>.json`` — the base plan
    file stays byte-identical (portability contract, milestone §2.2). Shape:
    {schema, device, base_plan_sha256, fused_op, fused_pairs[], coverage_gaps,
     enabled_fusions, preflight}. Validate against SCHEMA; torch-free."""
    raw = open(plan, "rb").read()
    loaded = json.loads(raw)
    if loaded.get("schema") != SCHEMA:
        raise PlanDecline("profile_sidecar", os.path.basename(plan), "unknown Plan IR schema")
    base_sha = loaded.get("provenance", {}).get("plan_sha256") \
        or hashlib.sha256(raw).hexdigest()
    loaded["_sha256"] = base_sha
    lp = lower(loaded, device_profile=device)
    pre = coverage_preflight(lp, device)
    var = dict(lp["profile"])
    var["base_plan_sha256"] = base_sha
    var["preflight"] = pre
    var["source_plan"] = os.path.abspath(plan)
    if out_path:
        if not out_path.endswith(".json"):
            out_path += ".json"
        with open(out_path, "w") as fh:
            json.dump(var, fh, indent=1, sort_keys=True)
            fh.write("\n")
    return var



# ---------------------------------------------------------------------------------------
# 4. lowered census — the ni contract, static
# ---------------------------------------------------------------------------------------
def lowered_census(lp):
    c = Counter(op["kind"] if op["kind"] != "view" else "view" for op in lp["ops"])
    bad = sorted({(op["kind"], op.get("op", "")) for op in lp["ops"]
                  if op["kind"] not in LOWERED_NATIVE | LOWERED_FACE | LOWERED_DECLINE})
    return {"nodes": len(lp["ops"]), "distinct": len(c), "census": dict(c.most_common()), "unsanctioned": bad}


def validate_lowered(lp):
    lc = lowered_census(lp)
    if lc["unsanctioned"]:
        raise PlanDecline("validate_lowered", ";".join(f"{k}:{o}" for k, o in lc["unsanctioned"]),
                          "lowered op outside the ic-native set", hint="add a face or a pass; never a torch fallback",
                          detail=f"nodes={lc['nodes']}")
    refs = Counter(op["key"] for op in lp["ops"] if op.get("key") and not op.get("derived"))
    for op in lp["ops"]:
        for k in op.get("keys", []):
            refs[k] += 1
        if op["kind"] == "stub":        # W3: stub weights ride in op["args"] as W: refs
            for a in op.get("args", []):
                if isinstance(a, str) and a.startswith("W:") and a[2:] in lp["weights"]:
                    refs[lp["weights"][a[2:]]["key"]] += 1
    for name, rec in lp["derived"].items():
        for p in rec["parts"]:
            refs[p] += 1
    params = {v["key"] for v in lp["weights"].values() if v.get("kind", "param") == "param"}
    missing = sorted(k for k in refs if k not in params)
    unused = sorted(params - set(refs))
    if missing or unused:
        raise PlanDecline("validate_lowered", "weights", "loader parity failed (0 missing / 0 unexpected)",
                          detail=f"missing={missing[:4]} unexpected={unused[:4]}")
    for op in lp["ops"]:
        if op["kind"] == "matmul" and op.get("shard") is None:
            raise PlanDecline("validate_lowered", op["key"], "no TP shard kind for this weight",
                              hint="extend the tp_table (dist_plan) — never infer by size equality")
    return lc


# ---------------------------------------------------------------------------------------
# 5. segments — head / (segA -> ar -> segB -> ar) x layer / tail
# ---------------------------------------------------------------------------------------
def segments(lp):
    """head (embed, rope table) | per layer: segA ... AR, segB ... AR | tail.  Ops that follow a
    layer's second AR (the residual add) open the NEXT layer's segA — the FF-M4 cut law: every
    segment ends at an in-graph AR; the residual add after the down-proj AR is consumed by the
    next layer's first norm (today's ``input_layernorm(hidden, residual)`` fused add-rms)."""
    segs, cur, layer, n_ar = [], [], None, 0

    def flush(tag):
        nonlocal cur
        if cur:
            segs.append({"name": f"{tag}_L{layer}", "ops": cur, "layer": layer})
            cur = []

    for op in lp["ops"]:
        li = op.get("layer")
        if layer is None and li is None and n_ar == 0 and not segs:
            cur.append(op)                      # head
            continue
        if li is None:                           # tail: final residual add(s), final norm, logits
            if layer is not None and n_ar == 2:
                layer = None                     # the pending add(s) continue into the tail
            cur.append(op)
            continue
        if li != layer:
            if layer is None and cur:
                segs.append({"name": "head", "ops": cur, "layer": None})
                cur = []
            elif layer is not None and n_ar != 2:
                flush("segA" if n_ar == 0 else "segB")
            layer, n_ar = li, 0                  # n_ar == 2: carry the residual add into segA_L{li}
        cur.append(op)
        if op["kind"] == "ar":
            n_ar += 1
            flush("segA" if n_ar == 1 else "segB")
    if cur:
        segs.append({"name": "tail" if layer is None else f"segA_L{layer}", "ops": cur, "layer": layer})
    return segs


# ---------------------------------------------------------------------------------------
# 6. weights — the loader grammar as data
# ---------------------------------------------------------------------------------------
def weights(lp, rank=0, tp=1):
    """The loader grammar as data: {param_key: {shape, shard, dim, slice}} for EVERY checkpoint
    tensor (direct use or as a part of a derived/fused weight), plus the derived recipes
    (per-rank slices of the parts, then concat — the fused qkv / gate_up packing the vendored
    loader used to hand-port)."""
    shapes = {v["key"]: v["shape"] for v in lp["weights"].values() if v.get("kind", "param") == "param"}
    out = {"params": {}, "derived": {}}

    def sl(shape, dim):
        if tp <= 1 or dim is None:
            return None
        n = shape[dim]
        return [rank * n // tp, (rank + 1) * n // tp]

    for key, shape in shapes.items():
        out["params"][key] = {"shape": shape, "shard": None, "dim": None, "slice": None, "used_by": []}
    for op in lp["ops"]:
        if op["kind"] == "matmul" and not op.get("derived"):
            rec = out["params"][op["key"]]
            rec.update({"shard": op["shard"], "dim": op.get("shard_dim"), "slice": sl(rec["shape"], op.get("shard_dim"))})
            rec["used_by"].append(op["id"])
        elif op["kind"] == "rms_norm":
            out["params"][op["key"]].update({"shard": "replicated"})
            out["params"][op["key"]]["used_by"].append(op["id"])
        elif op["kind"] == "face.moe":
            for k in op.get("keys", []):
                rec = out["params"][k]
                rec.update({"shard": "expert" if ".experts." in k else "replicated"})
                rec["used_by"].append(op["id"])
        elif op["kind"] == "embedding":
            k = lp["weights"][op["args"][0][2:]]["key"]
            out["params"][k].update({"shard": "replicated"})
            out["params"][k]["used_by"].append(op["id"])
    for name, rec in lp["derived"].items():
        parts = []
        for p in rec["parts"]:
            shp = shapes[p]
            rec_p = out["params"][p]
            rec_p.update({"shard": rec["kind"], "dim": rec["dim"], "slice": sl(shp, rec["dim"])})
            rec_p["used_by"].append(name)
            parts.append({"key": p, "shape": shp, "slice": rec_p["slice"]})
        out["derived"][name] = {"parts": parts, "concat_dim": rec["dim"], "per_rank": True,
                                "shard": rec["kind"], "widths": rec.get("widths")}
    return out


# ---------------------------------------------------------------------------------------
# 7. buffers — fixed-address plan with liveness reuse by (shape, dtype)
# ---------------------------------------------------------------------------------------
def buffers(lp):
    defs, last_use = {}, {}
    for i, op in enumerate(lp["ops"]):
        defs[op["out"]] = op
        for a in [op.get(k) for k in ("x", "k", "v", "q", "cos", "sin", "idx")] + list(op.get("args", [])):
            if isinstance(a, str) and a.startswith("L"):
                last_use[a] = i
    pinned = set(lp["outputs"]) | {op["cos"] for op in lp["ops"] if op["kind"] == "face.rope"}
    free, assign, n_alloc = defaultdict(list), {}, 0
    for i, op in enumerate(lp["ops"]):
        if op["kind"] in ("ar", "face.attn_kv", "face.kv_write", "view", "narrow", "face.rope_table"):
            assign[op["out"]] = None   # faces/views own or alias storage
        elif op["kind"] == "face.rope":
            assign[op["out"]] = ("alias", op["x"])   # in-place on the operand (rotary_embedding_ semantics)
        else:
            key = (tuple(op["shape"]) if op.get("shape") else None, op.get("dtype"))
            if free.get(key):
                assign[op["out"]] = ("buf", free[key].pop())
            else:
                assign[op["out"]] = ("buf", f"B{n_alloc}")
                n_alloc += 1
        for a in [op.get(k) for k in ("x", "k", "v", "q", "cos", "sin", "idx")] + list(op.get("args", [])):
            if isinstance(a, str) and a.startswith("L") and a in defs and last_use.get(a) == i and a not in pinned \
                    and (assign.get(a) or ("",))[0] == "buf":
                d = defs[a]
                free[(tuple(d["shape"]) if d.get("shape") else None, d.get("dtype"))].append(assign[a][1])
    return {"n_buffers": n_alloc, "assign": assign}


# ---------------------------------------------------------------------------------------
# 8. emit — the recorded closure (pybind over fixed buffers; faces supplied by the engine)
# ---------------------------------------------------------------------------------------
def op_calls(op):
    """Declarative call list for one lowered op — the exact pybind forms of services/graph/qwen3.py."""
    k = op["kind"]
    if k == "rms_norm":
        return [("C.rms_norm_", [op["out"], op["x"], op["key"]], {"eps": op["eps"]})]
    if k == "matmul":
        return [("C.matmul_", [op["out"], op["x"], op.get("derived") or op["key"]], {"alpha": 1.0})]
    if k == "silu_and_mul":
        return [("C.silu_and_mul_", [op["out"], op["x"]], {})]
    if k == "add":
        return [("C.add_", [op["out"]] + op["args"], {})]
    if k == "mul":
        return [("C.mul_", [op["out"]] + op["args"], {})]
    if k == "embedding":
        return [("C.embedding_", [op["out"], op["args"][1], op["args"][0]], {})]
    if k == "narrow":
        return [("view.narrow", [op["out"], op["x"]], {"dim": op["dim"], "start": op["start"], "len": op["len"]})]
    if k == "view":
        return [(f"view.{op['view']}", [op["out"]] + op["args"], {})]
    if k == "ar":
        return [("face.ar", [op["x"]], {"out": op["out"]})]
    if k == "face.moe":
        return [("face.moe", [op["out"], op["x"]], {"keys": op.get("keys", [])})]
    if k == "stub":
        return []      # declined plan: stubs are never replayed (native.unsupported non-empty)
    if k.startswith("face."):
        keys = [kk for kk in ("q", "k", "v", "x", "idx", "cos", "sin") if kk in op]
        return [(k, [op["out"]] + [op[kk] for kk in keys], {})]
    return [(k, [], {})]


def make_segment_fn(seg, ctx):
    """Build the fn() the GraphCoordinator records (IcSegment: warmup -> start_graph_recording -> fn -> stop).

    ctx.buf(name)     -> handle exposing ``._u`` (the raw ic tensor) for SSA names, weights and statics
    ctx.C             -> infinicore.lib._infinicore (pybind)
    ctx.face(name)    -> callable for face ops / ar: fn(out, *args) over handles
    Views are materialised once by ctx.view(kind, out, args) at bind time (fixed addresses).
    """
    C = ctx.C
    plan = []
    for op in seg["ops"]:
        for call, args, attrs in op_calls(op):
            plan.append((call, args, attrs))

    def fn():
        for call, args, attrs in plan:
            h = [ctx.buf(a) for a in args]
            if call == "C.rms_norm_":
                C.rms_norm_(h[0]._u, h[1]._u, h[2]._u, attrs["eps"])
            elif call == "C.matmul_":
                C.matmul_(h[0]._u, h[1]._u, h[2]._u, attrs["alpha"])
            elif call == "C.silu_and_mul_":
                C.silu_and_mul_(h[0]._u, h[1]._u)
            elif call in ("C.add_", "C.mul_"):
                getattr(C, call[2:])(h[0]._u, h[1]._u, h[2]._u)
            elif call == "C.embedding_":
                C.embedding_(h[0]._u, h[1]._u, h[2]._u)
            elif call.startswith("face.") or call == "face.ar":
                ctx.face(call)(args, h, attrs)
            # views: fixed addresses bound at ctx.view time; nothing to do at replay-record
    fn.calls = plan
    return fn


NATIVE_ATTENTION_KINDS = {"gqa", "mla_sparse"}       # mla_sparse: recognized, DECLINING (W3 stub)
NATIVE_FFN_KINDS = {"dense", "moe_softmax", "w8a8_grouped_moe"}   # w8a8_grouped_moe: DECLINING (W3)
NATIVE_SKELETON_KINDS = {"plan", "mhc"}              # mhc: DECLINING (W3 stub)
# recognized-but-unsupported: the kind appears in the layer records AND native.unsupported,
# so the decline stays named (the NI contract) instead of collapsing to "UNSUPPORTED"
DECLINING_ATTENTION_KINDS = {"mla_sparse"}
DECLINING_FFN_KINDS = {"w8a8_grouped_moe"}
DECLINING_SKELETON_KINDS = {"mhc"}


def native_spec(lp):
    """The upstream-main (infinitensor/infinilm @ a9bb255) instantiation of the plan in the
    generic templates' vocabulary — what a data-driven PlanModel's constructor needs besides
    the checkpoint: per-layer attention/FFN kinds, fused-weight declarations (the templates'
    Weight(num_shards) metadata), construction metadata (the full config), and a fail-closed
    list of faces outside the vocabulary (the NI decline at construction)."""
    cfg = dict(lp["config"])
    # transformers 5 nests rope under ``rope_parameters``; upstream's RoPE factory reads the flat keys
    rp = cfg.get("rope_parameters")
    if isinstance(rp, dict):
        for k, v in rp.items():
            cfg.setdefault(k, v)
    if cfg.get("num_local_experts") is not None:
        cfg.setdefault("num_experts", cfg["num_local_experts"])     # transformers 5 name -> upstream/vLLM name
    layers, unsupported = {}, set()
    for s in segments(lp):
        li = s["layer"]
        if li is None:
            continue
        kinds = [o["kind"] for o in s["ops"]]
        rec = layers.setdefault(li, {})
        if s["name"].startswith("segA"):
            rec["attention"] = {"kind": "gqa" if "face.attn_kv" in kinds else "UNSUPPORTED",
                                "fused_qkv": "narrow" in kinds,
                                "qk_norm": kinds.count("rms_norm") >= 3,
                                "kv_write": "face.kv_write" in kinds,
                                "o_proj": next((o["shard"] for o in s["ops"] if o["kind"] == "matmul"), None),
                                "ar": kinds.count("ar")}
            if rec["attention"]["kind"] not in NATIVE_ATTENTION_KINDS \
                    or rec["attention"]["kind"] in DECLINING_ATTENTION_KINDS:
                unsupported.add("attention:" + rec["attention"]["kind"])
        else:
            if "face.moe" in kinds:
                fm = next(o for o in s["ops"] if o["kind"] == "face.moe")
                shapes = {v["key"]: v["shape"] for v in lp["weights"].values()}
                gu = next((shapes[k] for k in fm["keys"] if k.endswith("gate_up_proj.weight") or k.endswith("gate_up_proj")), None)
                rec["ffn"] = {"kind": "moe_softmax", "num_experts": gu[0] if gu else None,
                              "moe_intermediate_size": (gu[1] // 2) if gu else None,
                              "gate": "replicated", "ar": kinds.count("ar")}
                cfg.setdefault("num_experts", rec["ffn"]["num_experts"])
                cfg.setdefault("moe_intermediate_size", rec["ffn"]["moe_intermediate_size"])
            elif "silu_and_mul" in kinds:
                rec["ffn"] = {"kind": "dense",
                              "fused_gate_up": any(o["kind"] == "matmul" and o.get("derived") for o in s["ops"]),
                              "down_proj": next((o["shard"] for o in s["ops"] if o["kind"] == "matmul" and not o.get("derived")), None),
                              "ar": kinds.count("ar")}
            else:
                rec["ffn"] = {"kind": "UNSUPPORTED"}
            if rec["ffn"]["kind"] not in NATIVE_FFN_KINDS \
                    or rec["ffn"]["kind"] in DECLINING_FFN_KINDS:
                unsupported.add("ffn:" + rec["ffn"]["kind"])
    # ---- W3: kernel-boundary stubs (Source-B DSv4 capture, tools/plan_ir/vllm_stubs.py) ----
    # The stub mechanisms ARE the graph-derived decline list (the W3 deliverable: derived
    # from a REAL vllm graph, not the sibling record). DSv4 layers are uniform (mHC skeleton
    # + sparse-MLA attention + grouped-MoE FFN in every layer), so the stub kinds project
    # onto all config layers; the graph itself is the tiny-N capture.
    stub_mech = sorted({op["mechanism"] for op in lp["ops"] if op["kind"] == "stub"})
    if stub_mech:
        for li in range(int(cfg.get("num_hidden_layers") or 0)):
            rec = layers.setdefault(li, {})
            if "attention:mla_sparse" in stub_mech:
                rec["attention"] = {"kind": "mla_sparse", "fused_qkv": True, "qk_norm": True,
                                    "kv_write": True, "o_proj": None, "ar": 0}
            if "ffn:w8a8_grouped_moe" in stub_mech:
                rec["ffn"] = {"kind": "w8a8_grouped_moe", "fused_gate_up": False,
                              "down_proj": None, "ar": 0}
            if "skeleton:mhc" in stub_mech:
                rec["skeleton"] = "mhc"
        unsupported.update(stub_mech)
    required = ("hidden_size", "vocab_size", "num_hidden_layers", "head_dim", "num_attention_heads",
                "num_key_value_heads", "intermediate_size", "max_position_embeddings")
    missing = [k for k in required if not cfg.get(k)]
    kinds = sorted({v["ffn"]["kind"] for v in layers.values() if "ffn" in v})
    skel = sorted({v["skeleton"] for v in layers.values() if "skeleton" in v})
    return {"model_type": "ir_model", "plan_sha256": lp["sha256"],
            "template": "TextCausalLM<TextModel<TextDecoderLayer<PlanAttention, PlanFFN>, true>>",
            "config": cfg, "num_layers": len(layers),
            "layer_kinds": {"attention": sorted({v["attention"]["kind"] for v in layers.values() if "attention" in v}),
                            "ffn": kinds, "skeleton": skel},
            "layers": {str(k): layers[k] for k in sorted(layers)},
            "fused_weights": sorted(lp["derived"]), "unsupported": sorted(unsupported), "missing_config": missing,
            "supported": not unsupported and not missing and bool(layers)}


def summarize(lp, segs=None, w=None, b=None):
    lc = lowered_census(lp)
    out = {"sha256": lp["sha256"][:16], "raw_nodes": None, "lowered": lc,
           "segments": [(s["name"], len(s["ops"])) for s in (segs or segments(lp))],
           "derived_weights": {k: [p.split(".")[-2] for p in v["parts"]] for k, v in lp["derived"].items()},
           "n_derived": len(lp["derived"]), "n_buffers": b["n_buffers"] if b else None}
    return out
