# IrModel usage guide

## TL;DR

- **IrModel = the plan artifact is the model definition.** Build a plan once
  (`torch.export` of the checkpoint → native op plan + weight grammar + embedded
  `native` block), serve it through the stock engine — no per-architecture C++.
- **Three steps**: (1) `python tools/plan_ir/build_plan.py --model <ckpt> --phase
  decode --cache static --out plan.json`; (2) make a model dir whose `config.json`
  carries `"ir_model": "<ABSOLUTE path to plan.json>"` (symlinks to the checkpoint
  files; **absolute path — relative breaks the C++ gate**, §3); (3) serve with the
  stock entry (`infinilm.server.inference_server …`), any cache/graph config you
  like — **the build-time `--cache static` does NOT need to match the serving
  config** (paged+graph consume the plan's cache faces at runtime; only `--phase
  decode` must match what you serve).
- **A/B without touching the checkpoint**: `INFINILM_IR_MODEL_OVERRIDE=<model_type>
  INFINILM_IR_MODEL_PLAN=<plan>` replaces the stock family process-wide. The env
  override must name the checkpoint's own model_type (a `qwen3` override on a
  `qwen3_moe` checkpoint is a **silent no-op** — always confirm the registration
  line). `INFINILM_IR_MODEL_PLAN` env alone does NOT route to IrModel.
- **Everything fails closed, with names**: unsupported/missing fields → `PlanDecline`
  before allocation (no permissive mode; `STRICT=0` is not a bypass); missing
  quant format → `ValueError: W8A8 requires int-quantized config_groups` at init;
  missing device op → `… (op: <mangled name>)` at first submit. Never a silent fallback.
- **Parity is bitwise at TP1** (same kernels); the ±5 % serving band is a
  **flag-divergence detector**, not a perf claim (fresh 8B example: +1.43 %, §10).
- **Two plan sources**: Source A = transformers modeling file (default, all
  template-served families); Source B = `--source vllm` captures the
  torch.compile'd vLLM-registered model (§ Source B; Qwen3-8B Source-B plan serves
  bitwise-identical to native; DSv4 declines with the three named mechanisms).

IrModel is InfiniLM's plan-driven model family: the model definition is a
**plan artifact** built ahead of time from the checkpoint, not hand-written
per-architecture C++. This guide covers building a plan, serving a checkpoint
through IrModel both in production shape and in the A/B harness shape, the
environment knobs, and the fail-closed decline and not-implemented contracts.
Every command and every quoted log/exception line in this document was
executed on the stack of record (branch `irmodel-m3`, Qwen3-0.6B checkpoint,
mars GPU/CPU pod) on 2026-12-21; outputs are pasted from those runs.

Milestone record: M17 (`MILESTONE-M17-IRMODEL-support-20261218.md`,
IR-M0/IR-M1/IR-M2/IR-M3b).

Contents: [1. What IrModel is](#1-what-irmodel-is) ·
[2. Build a plan](#2-build-a-plan) ·
[3. Serve via the production shape](#3-serve-via-the-production-shape-config-key) ·
[4. A/B harness shape](#4-ab-harness-shape-override) ·
[5. Knobs](#5-knobs) ·
[6. Fail-closed decline contract](#6-fail-closed-decline-contract) ·
[7. Not-implemented reporting contract](#7-not-implemented-reporting-contract-milestone-m17-§5b) ·
[8. Parity / serving verification](#8-parity--serving-verification-recipes) ·
[9. Programmatic plan check](#9-programmatic-plan-check) ·
[10. Performance parity](#10-performance-parity) ·
[Device portability](#device-portability) ·
[Appendix: coming from vLLM](#appendix-coming-from-vllm)

## 1. What IrModel is

- **The plan artifact IS the model definition.** `tools/plan_ir/build_plan.py` exports
  the checkpoint's forward graph with torch, lowers it into a flat list of
  native ops plus the loader/weight grammar, and pins an embedded `native`
  block (per-layer attention/FFN kinds, fused-weight flags, config, digests).
  The engine executes the plan through the vendored C++ templates
  (`TextCausalLM<TextModel<TextDecoderLayer<PlanAttention, PlanFFN>, true>>`);
  no per-architecture C++ is written or compiled for a supported checkpoint.
- **Fail-closed gate.** Before any allocation or device work the C++ factory
  re-validates the whole plan and throws `PlanDecline` on anything the native
  vocabulary does not cover (see §6). There is no permissive mode.
- **Not-implemented is loud.** A plan that needs a quant format or device op
  the stack lacks is rejected with the exact missing thing named (see §7);
  there is never a silent fallback.

## 2. Build a plan

> **Where the builder lives.** As of this commit the builder and the loader
> library **ship with this repository**: `tools/plan_ir/build_plan.py` (torch
> side, build host only) and `tools/plan_ir/plan_ir.py` (torch-free loader /
> validator / lowerer, pure stdlib). They are planned for upstreaming verbatim
> as the PR-2 deliverable. The runtime (`infinilm.server.inference_server`,
> the IrModel family, the gate) is also in the repo.

The builder runs on the serving pod itself, CPU-only; torch and transformers
are required only at build time (they are optional extras of the package, and
transformers is pinned by the artifact's provenance — rebuild, never patch,
when transformers changes).

```bash
# provenance: tool from the milestone worktree (not the repo), pod CPU-only
/opt/conda/bin/python /private/zenghua/worktrees-irmodel-m3-20261220/tools/plan_ir/build_plan.py \
    --model /private/zenghua/Qwen3-0.6B \
    --phase decode --cache static \
    --out /tmp/plans/Qwen3-0.6B.decode.static.plan.json
```

Verified output (2026-12-21, Qwen3-0.6B, rebuilt into a scratch path):

```text
## PLAN /tmp/ir-doc-scratch/Qwen3-0.6B.decode.static.plan.json: nodes=2650 weights=312 inputs=74 graphs=1 export_s=37.2
## ops: ['aten']
## lowered: nodes=731 segments=58 native_supported=True kinds={'attention': ['gqa'], 'ffn': ['dense']}
```

`native_supported=True` on the `## lowered:` line is the build-time verdict
that the whole plan is coverable by the native vocabulary.

**Plan-sha note.** The artifact pins `native.plan_sha256`, the canonical
content digest (sha256 over the canonical raw plan, computed before the
`lowered`/`native` blocks are embedded). The engine re-checks it at load and
declines on any mismatch with the file's actual content (§6). A rebuild of the
same checkpoint produces a *different* file — the provenance block carries the
build timestamp and export seconds — and therefore its own plan sha; that is
expected. Each artifact is self-consistent: the sha it pins matches its own
content, verified above (Qwen3-0.6B: `native.plan_sha256 =
47fd076145b78960e1458e9054915eb2254862618183941f7d0a61d18e87d2fa`, and the
load-time gate accepted it while a deliberately perturbed copy declined).

## 3. Serve via the production shape (config key)

A model directory whose `config.json` carries an extra key routes the whole
stack to IrModel with no other change:

```json
"ir_model": "<plan path>"
```

The path may be absolute, or relative to the model dir. **Prefer the absolute
form**: the Python config loader resolves a relative path against the model
directory, but the C++ factory gate opens the path relative to the *process
working directory*, so a relative path declines when the server is not started
from the model dir. This was verified on 2026-12-21: with
`"ir_model": "plan.json"` in a staged dir served from another CWD, engine init
failed with `ValueError: infinilm::models::ir_model: PlanDecline — cannot
open plan file 'plan.json'` (see §6, missing-plan-file class); switching the
same dir to the absolute path served normally.

Worked example (verified): build a staged model dir that shares the checkpoint
files by symlink and adds the plan plus the patched config:

```bash
CKPT=/private/zenghua/Qwen3-0.6B
STAGED=/private/zenghua/worktrees-irmodel-m3-20261220/model-irmodel-06b-staged
mkdir -p "$STAGED"
for f in "$CKPT"/*; do ln -s "$f" "$STAGED/$(basename "$f")"; done
cp /private/zenghua/worktrees-irmodel-m3-20261220/plans/Qwen3-0.6B.decode.static.plan.json \
   "$STAGED/plan.json"
rm "$STAGED/config.json"   # drop the symlink; write a real patched config
python - <<'EOF'
import json
cfg = json.load(open("/private/zenghua/Qwen3-0.6B/config.json"))
cfg["ir_model"] = "/private/zenghua/worktrees-irmodel-m3-20261220/model-irmodel-06b-staged/plan.json"
json.dump(cfg, open("/private/zenghua/worktrees-irmodel-m3-20261220/model-irmodel-06b-staged/config.json", "w"), indent=2)
EOF
```

Serve it with the standard production entry (paged attention + graphs, the
same flags the native legs use so A/B numbers are comparable):

```bash
python -m infinilm.server.inference_server \
    --model /private/zenghua/worktrees-irmodel-m3-20261220/model-irmodel-06b-staged \
    --device mars --tp 1 \
    --enable-paged-attn --block-size 256 --num-blocks 512 --enable-graph \
    --max-new-tokens 64 --ignore-eos --host 127.0.0.1 --port 8841
```

Verified startup (2026-12-21): the Python provenance line appears once per
config read,

```text
[infinilm-ir-model] plan=/private/zenghua/worktrees-irmodel-m3-20261220/model-irmodel-06b-staged/plan.json sha=47fd076145b78960e1458e9054915eb2254862618183941f7d0a61d18e87d2fa layers=28 kinds={"attention": ["gqa"], "ffn": ["dense"]}
```

followed at model construction by the C++ provenance line,

```text
[infinilm::ir_model] plan=…/model-irmodel-06b-staged/plan.json sha256=61f25bb19922425fae4825620ff20ea5a297715dd3eb61f487c98e018c3106ab content_sha256=47fd076145b78960e1458e9054915eb2254862618183941f7d0a61d18e87d2fa num_layers=28 attention_kinds=[gqa,…] ffn_kinds=[dense,…] fused_qkv=1 qk_norm=1 fused_gate_up=1 unsupported=[]
```

and the server came up healthy:

```text
INFO:     Uvicorn running on http://127.0.0.1:8841 (Press CTRL+C to quit)
```

```bash
curl -s http://127.0.0.1:8841/health        # -> {"status":"healthy"}
```

Generation (OpenAI-compatible text completions, verified):

```bash
curl -s -X POST http://127.0.0.1:8841/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
```

```json
{"id":"cmpl-54e2e4495757476096a29620e5fc421e","object":"text_completion","created":1797862762,"model":"model-irmodel-06b-staged","choices":[{"text":" Paris. The capital of Italy is Rome. The capital of Spain is Madrid.","index":0,"logprobs":null,"finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":16,"total_tokens":21}}
```

**Important**: setting `INFINILM_IR_MODEL_PLAN` alone does **not** route to
IrModel. The factory only runs when the config's `model_type` resolves to
`ir_model` (via the `ir_model` config key) or when the override below is set.
The env var only substitutes the plan path once that routing has happened.

### One serving plan — the phase rule (M17-IR-M6)

Serve with the **decode plan only**. There is no plan-per-phase selector: the
factory/runtime never reads the plan's `phase` field (verified 2026-12-22 — no
consumer of `native.phase`/`provenance.phase` exists in the serving path;
serve-time dispatch is runtime-driven by attention backend and sequence
length). Prefill-phase plans (`--phase prefill`, e.g.
`Qwen3-8B.prefill.plan.json`) are **verification artifacts**: they export the
prefill capture face through the same gate and are used to prove prefill
numerics (M6 W2), not to serve. Verified census identity for Qwen3-8B: the
prefill plans (bucket=1 sha `07dc571e…`, bucket=128 sha `8b3b915e…`) have the
identical op census to the decode plan (sha `471bc4a1…`) — raw 3394 nodes /
lowered 939 nodes, kinds `{gqa × dense + skeleton:[]}`, `supported=true` — the
only differences are input-face shapes (bucket-width kv faces) and `phase`.

## 4. A/B harness shape (override)

For A/B against the stock family on the same checkpoint, set
`INFINILM_IR_MODEL_OVERRIDE=<model_type>` (plus the plan). This registers
IrModel **under that model_type in the C++ registry, process-wide,
overwrite semantics** — it replaces the stock family implementation for every
construction in that process. Never set it in production.

```bash
INFINILM_IR_MODEL_OVERRIDE=qwen3 \
INFINILM_IR_MODEL_PLAN=/private/zenghua/worktrees-irmodel-m3-20261220/plans/Qwen3-0.6B.decode.static.plan.json \
python -m infinilm.server.inference_server --model /private/zenghua/Qwen3-0.6B \
    --device mars --tp 1 --enable-paged-attn --block-size 256 --num-blocks 512 \
    --enable-graph --host 127.0.0.1 --port 8842
```

Verified at construction level on Qwen3-0.6B (2026-12-21); the registration
line and a successful construct:

```text
[infinilm::ir_model] INFINILM_IR_MODEL_OVERRIDE: IrModel registered under model_type 'qwen3' (overwrites the stock family for this process)
[infinilm::ir_model] plan=/private/zenghua/worktrees-irmodel-m3-20261220/plans/Qwen3-0.6B.decode.static.plan.json sha256=61f25bb19922425fae4825620ff20ea5a297715dd3eb61f487c98e018c3106ab content_sha256=47fd076145b78960e1458e9054915eb2254862618183941f7d0a61d18e87d2fa num_layers=28 attention_kinds=[gqa,…] ffn_kinds=[dense,…] fused_qkv=1 qk_norm=1 fused_gate_up=1 unsupported=[]
## CONSTRUCT OK
```

Provenance lines by path: the **config-key** path logs
`[infinilm-ir-model] …` (Python, at config read) plus the `[infinilm::ir_model] plan=…` line at construction; the **override** path logs
`[infinilm::ir_model] INFINILM_IR_MODEL_OVERRIDE: …` at registration plus the
same construction line.

**Warning — overriding a model_type the checkpoint does not use is a silent
no-op.** The registration line still prints, but nothing consults the plan and
the stock family runs. Verified on Qwen3-0.6B (`model_type=qwen3`) with
`INFINILM_IR_MODEL_OVERRIDE=qwen3_moe`: the construct succeeded with only

```text
[infinilm::ir_model] INFINILM_IR_MODEL_OVERRIDE: IrModel registered under model_type 'qwen3_moe' (overwrites the stock family for this process)
## CONSTRUCT OK
```

— no plan provenance line, no gate, no error. **Always confirm the
provenance/registration line matches the leg you think you are running.**

## 5. Knobs

| variable | default | meaning |
|---|---|---|
| `INFINILM_IR_MODEL_PLAN` | unset | path to the plan; overrides the `config.json["ir_model"]` key. Does **not** by itself route to IrModel (see §3/§4). |
| `INFINILM_IR_MODEL_OVERRIDE` | unset | register IrModel under this `model_type` process-wide (overwrite semantics); the A/B harness shape. |
| `INFINILM_IR_MODEL_STRICT` | `1` | recorded knob only. `0` is **not** a permissive mode: the gate is unconditional and any value (including `0`) is treated as strict. The env exists so experiments record it; it never disables the gate. |
| `INFINILM_IR_MODEL_LOG` | `1` | log the provenance lines (`[infinilm-ir-model] …` and the C++ `plan=…` line). `0` silences them. |

## 6. Fail-closed decline contract

The factory validates the whole plan before any allocation or device init and
throws `ValueError: infinilm::models::ir_model: PlanDecline — <why>` at engine
init. Decline classes, each with the exact exception text from a real
Qwen3-0.6B run on 2026-12-21 (construct-level, `device='cpu'`, plan injected
via `INFINILM_IR_MODEL_PLAN` + `INFINILM_IR_MODEL_OVERRIDE=qwen3`):

1. **`native.unsupported` non-empty** (a kind the native vocabulary does not
   cover; here simulated by setting `attention.kind = mla_sparse`):
   ```text
   ValueError: infinilm::models::ir_model: PlanDecline — plan '/tmp/ir-doc-scratch/doc-unsupported.json': non-empty native.unsupported [unsupported: ["attention:mla_sparse"]]
   ```
2. **`native.missing_config` non-empty** (the builder recorded a config key
   the templates require):
   ```text
   ValueError: infinilm::models::ir_model: PlanDecline — plan '/tmp/ir-doc-scratch/doc-missing-config.json': non-empty native.missing_config [missing_config: ["hidden_size"]]
   ```
3. **sha mismatch** (the plan content was tampered after the builder pinned
   the digest; the message carries both digests):
   ```text
   ValueError: infinilm::models::ir_model: PlanDecline — plan '/tmp/ir-doc-scratch/doc-sha-mismatch.json': native.plan_sha256 mismatch (artifact pins 47fd076145b78960e1458e9054915eb2254862618183941f7d0a61d18e87d2fa, canonical content sha is c0373211a0426af2f1188a17a4a1c8d9a598bc772af5289b7264e13fad367c72)
   ```
4. **missing plan file** (also covers the relative-path CWD pitfall of §3):
   ```text
   ValueError: infinilm::models::ir_model: PlanDecline — cannot open plan file '/tmp/ir-doc-scratch/doc-does-not-exist.json'
   ```
5. **embedded `native` block missing**:
   ```text
   ValueError: infinilm::models::ir_model: PlanDecline — plan '/tmp/ir-doc-scratch/doc-no-native.json': embedded 'native' block missing or not an object
   ```

All five cases were executed and each declined (exit non-zero, no construct);
`INFINILM_IR_MODEL_STRICT=0` with the unsupported-kind plan still declined
with the identical message — the gate is unconditional (§5).

## 7. Not-implemented reporting contract (MILESTONE-M17 §5b)

When a plan needs something the vendored-kernel stack lacks, the failure names
the missing thing; there is never a silent fallback. Two gates, two moments:

- **Quant-format gate** — fires at **engine init, before any allocation**:
  `ValueError: W8A8 requires int-quantized config_groups`
  (gate source: `csrc/layers/quantization/compressed_tensors.hpp:12`, cited
  separately from the log — the captured traceback below stops at the Python
  `infer_engine.py` frame because the C++ frame is not carried into the
  captured output).
- **Device-kernel gate** — fires at the **first submit of an op whose device
  implementation does not exist** (not at init):
  `ValueError/RuntimeError: no active operator implementation supports these
  parameters (op: N6infini3ops…<OpName>E)` — the mangled op name identifies
  the kernel to vendor (this is how every IR-M1–M3 gap was found, named, and
  then vendored).

**Recorded example, quoted verbatim** (probe of 2026-12-21, log
`$W3/g2-30bint8-probe.log`, 14 lines total; the tail is the whole traceback):

- Checkpoint: `/private/zenghua/Qwen3-30B-A3B-Instruct-2507-int8`
  (30 GB, `Qwen3MoeForCausalLM`, 48 layers, 128 experts;
  `quantization_config`: `quant_method: compressed-tensors`,
  `format: pack-quantized`, `config_groups.group_0.targets =
  ["re:.*mlp\\.experts.*"]`, expert weights int8 `channel`-strategy with
  per-channel F32 `weight_scale` sidecars, dynamic int8 `token`-strategy
  activations).
- Command: `g2_bitwise.py --model /private/zenghua/Qwen3-30B-A3B-Instruct-2507-int8
  --dtype bfloat16 --device mars --tp 1` (with the IrModel plan + override env).
- Captured output (real traceback tail, ending at the gate's message):

```text
Traceback (most recent call last):
  File "/private/zenghua/worktrees-irmodel-m3-20261220/g2_bitwise.py", line 101, in <module>
    sys.exit(main())
  File "/private/zenghua/worktrees-irmodel-m3-20261220/g2_bitwise.py", line 43, in main
    llm = LLM(
  File "/private/zenghua/worktrees-irmodel-m3-20261220/infinilm/python/infinilm/llm/llm.py", line 768, in __init__
    self.engine = LLMEngine(config)
  File "/private/zenghua/worktrees-irmodel-m3-20261220/infinilm/python/infinilm/llm/llm.py", line 156, in __init__
    self.model_runner = ModelRunner(config)
  File "/private/zenghua/worktrees-irmodel-m3-20261220/infinilm/python/infinilm/llm/model_runner/model_runner.py", line 93, in __init__
    self.model_engine = InferEngine(
  File "/private/zenghua/worktrees-irmodel-m3-20261220/infinilm/python/infinilm/infer_engine.py", line 296, in __init__
    super().__init__(
ValueError: W8A8 requires int-quantized config_groups
```

The rejection happens inside `InferEngine.__init__` — i.e. at init, before
weights are loaded or anything is allocated. The throwing C++ frame lives in
`csrc/layers/quantization/compressed_tensors.hpp:12` (source citation; not
part of the captured output).

- An architecture whose plan needs a kernel face the stack lacks (e.g. W8A8
  grouped-MoE) therefore fails at init or at the first submit of the missing
  op with the named gap — the fix is vendoring the named kernel, not editing
  the plan to look supported.

## 8. Parity / serving verification recipes

**G2 bitwise harness** (one leg per process, same checkpoint, same device,
same weights; raw logits compared bitwise):

- native leg: no `INFINILM_IR_MODEL_*` env → stock family registry path;
- IR leg: `INFINILM_IR_MODEL_OVERRIDE=qwen3` + `INFINILM_IR_MODEL_PLAN=<plan>`.

Both legs run `model_engine.forward_raw(sample_all_positions=True)` over a
fixed prompt and dump float32 logits to `--out`. Verified on Qwen3-0.6B,
mars GPU, TP1, bfloat16, 2026-12-21:

```bash
cd /private/zenghua/worktrees-irmodel-m3-20261220
python g2_bitwise.py --model /private/zenghua/Qwen3-0.6B --device mars \
    --out /tmp/ir-doc-scratch/doc-g2-native-06b.npy          # native leg
INFINILM_IR_MODEL_OVERRIDE=qwen3 \
INFINILM_IR_MODEL_PLAN=/private/zenghua/worktrees-irmodel-m3-20261220/plans/Qwen3-0.6B.decode.static.plan.json \
python g2_bitwise.py --model /private/zenghua/Qwen3-0.6B --device mars \
    --out /tmp/ir-doc-scratch/doc-g2-ir-06b.npy              # IR leg
```

Both legs printed the same payload line (`leg` differs):

```text
## G2 LEG {"leg": "native", …, "logits_shape": [1, 32, 151936], "sha256": "f63c6bcbcfb51babc2b5aff96389583885dc65773c52ab87d59bac75a524824b", "max": 21.75, "nan": false}
## G2 LEG {"leg": "ir", …, "logits_shape": [1, 32, 151936], "sha256": "f63c6bcbcfb51babc2b5aff96389583885dc65773c52ab87d59bac75a524824b", "max": 21.75, "nan": false}
```

and `np.array_equal` over the two dumps is `True` — bitwise parity (the
expected class: both legs execute the same kernels on the same device with
the same weights).

**Serving sanity probe.** The milestone gate is the production entry command
of §3/§4 plus a fixed probe: 10 requests, 0 errors, 1280 total tokens
(128 per request, `--max-new-tokens 128 --ignore-eos`), three observes within
±5 % of the same-day native pin. This probe was exercised in the M17 G3
serving runs (recorded 2026-12-21: `leg=ir, requests=10, errors=0,
total_tokens=1280, expected_tokens=1280`); the §3 example above shows the
same entry serving a verified single completion and a healthy `/health`.

## 9. Programmatic plan check

`python -m infinilm.plan_ir check <plan.json>` is the planned IR-M5 deliverable
and **does not exist in this tree** (verified 2026-12-21:
`/opt/conda/bin/python: No module named infinilm.plan_ir`). Until it lands,
validate a plan with the equivalent stdlib sequence against
`tools/plan_ir/plan_ir.py` (`load → validate_raw → lower → validate_lowered →
native_spec == embedded native`), which is torch-free. Verified snippet and
its real output:

```python
import sys
sys.path.insert(0, "<repo>/tools/plan_ir")
import plan_ir

path = "<plans>/Qwen3-0.6B.decode.static.plan.json"
plan = plan_ir.load(path)          # 1. json + file sha256 + schema
plan_ir.validate_raw(plan)         # 2. raw ATen op census
lp = plan_ir.lower(plan)           # 3. lower to native ops
plan_ir.validate_lowered(lp)       # 4. lowered census + weight grammar
spec = plan_ir.native_spec(lp)     # embedded `native` equivalent
assert spec["supported"] and not spec["unsupported"] and not spec["missing_config"]
assert all(spec[k] == plan["native"][k] for k in
           ("model_type", "supported", "num_layers", "layer_kinds",
            "unsupported", "missing_config"))
print("plan_sha256=%s" % plan["native"]["plan_sha256"])
```

```text
plan_sha256=47fd076145b78960e1458e9054915eb2254862618183941f7d0a61d18e87d2fa
```

(any assertion failing means the artifact is not servable; the build-time
`native_supported=True` of §2 must agree with this check before serving).

## 10. Performance parity

**What to expect.** IrModel executes the same native kernels as the stock
family on the same device with the same weights, so **performance parity is
the expected outcome, not a claim to prove**. The ±5 % serving band exists to
catch **flag divergence** — e.g. a fused-qk-norm flag flipping between legs —
not to measure speed. At TP1 the parity is stronger: **bitwise** (see below).
Larger observed spreads on MoE checkpoints are decode noise of the MoE kernels
themselves (they span legs), not IrModel overhead.

### Fresh measured example (2026-12-21, Qwen3-8B, TP4 paged+graph)

Driver: `m3_8b_serving_observe.sh` in the milestone worktree
(`$W3/m3_8b_serving_observe.sh`; derived from the 32B driver of record
`m3_serving_observe.sh` with MODEL_NATIVE → `/private/zenghua/Qwen3-8B`,
the staged dir and plan repointed to 8B). One invocation = one observe:
preflight → server (leg-specific env) → 10 req / 0 err / 1280 tok sanity
probe → `##autohelix[<leg>_decode_ms_tok=p50]` → teardown. Sequential legs,
TP4 `--enable-paged-attn --enable-graph --block-size 256 --num-blocks 2048`,
gsm8k200 dataset:

```bash
bash $W3/m3_8b_serving_observe.sh native 1   # native leg, port 8833
bash $W3/m3_8b_serving_observe.sh ir 1       # IrModel leg, port 8831 (staged config shape)
```

Real outputs (fresh run, 2026-12-21 23:35–23:39 pod time):

```text
# native leg
diag_served_model=Qwen3-8B
diag_requests=10
diag_errors=0
diag_total_tokens=1280
##autohelix[native_decode_ms_tok=15.1259]

# ir leg (provenance line confirmed in the server log before probing:
# [infinilm::ir_model] plan=…/Qwen3-8B.decode.static.plan.json … unsupported=[])
diag_served_model=model-irmodel-8b-staged
diag_requests=10
diag_errors=0
diag_total_tokens=1280
##autohelix[ir_decode_ms_tok=15.3421]
```

Delta vs native: **15.3421 vs 15.1259 ms/tok = +1.43 %** — inside the ±5 %
band, same kernels ⇒ parity expected; the band is a flag-divergence detector,
not a perf claim. Both probes passed the sanity gate (10 requests / 0 errors
/ 1280 tokens).

### Milestones of record (recorded data, not re-measured here)

From the certified ledgers and `STATE.md` of the M17 campaign
(`dec-m1/ledger-m*.jsonl`, `dec-m1/baseline-m*.json`, cited as recorded):

| checkpoint | leg | 3 observes (ms/tok p50) | verdict |
|---|---|---|---|
| Qwen3-8B TP4 (IR-M1) | native pin | 15.1169 / 15.3914 / 15.3171 | pinned baseline (tol 5 %) |
| | IrModel (staged config) | 15.2107 / 15.1747 / 15.3229 | in band, zero flag divergence |
| | A/B override | 15.1716 / 15.2015 / 15.4082 | in band |
| Qwen3-30B-A3B TP4 (IR-M2, MoE) | native pin | 73.81 / 49.35 / 66.70 | pinned baseline |
| | IrModel | 61.19 / 62.95 / 60.95 | in band; MoE decode noise spans 49–74 across all legs |
| Qwen3-32B TP4 (IR-M3b) | native pin | 32.53 / 32.39 / 32.32 | pinned baseline (median 32.39) |
| | IrModel | 32.41 / 32.47 / 32.36 | in band, no divergence |
| Qwen3-235B-A22B | — | GPU/serving legs skipped — recorded deviation (memory-infeasible on this pod) | CPU TP1 bitwise only |

**Baseline-pinning methodology** (the repeatable part): each milestone pins a
native baseline (autohelix baseline JSON with the stored goal and a ±5 %
`tolerance_pct`) and compares each IrModel observe against it; every observe
traces through the driver above, and a divergence beyond tolerance fails the
gate instead of being explained away. The driver script
(`m3_8b_serving_observe.sh` / `m3_serving_observe.sh`) is the tool of record.

### Bitwise evidence at TP1

Parity is **bitwise at TP1** on the same kernels — recorded G2 sha equalities:
Qwen3-0.6B GPU TP1 `f63c6bcb…`, Qwen3-30B-A3B CPU TP1 fp32 `6deb8766…` and
GPU TP1 bf16 `ef95be9d…`, Qwen3-32B CPU `4b8675b2…` + GPU `8b95f709…`,
Qwen3-235B-A22B CPU TP1 bf16 `079ccd65…` (all == the native family, per
STATE.md). The serving band exists to catch flag divergence — a fused flag
flipping shows up as a tiny systematic logits change that bitwise-equality at
TP4 reduction order would not isolate — not to measure speed.

## 10b. Chunked prefill

**How to enable.** Chunking is OFF by default; it is enabled only by the CLI flag
`--chunked-prefill-size N` (accepted by `inference_server.py` and the `LLM(...)`
constructor). The scheduler clamps `N` to a cache-block multiple at init (with
`--block-size 256`, a `--chunked-prefill-size 300` becomes 256), so a genuine
block-misaligned slice only ever appears as the **final partial chunk** (e.g. a 556-token
prompt with chunk 256 runs as 256 + 256 + 44). `enable_mixed_batching` additionally
allows chunking to be capped by the per-step token budget. Note: the env names
`INFINI_LONG_PREFILL_THRESHOLD` / `INFINI_MAX_NUM_BATCHED_TOKENS` (seen on other
vLLM-derivative stacks) are **dead on this repo** — nothing reads them; the repo reads
`INFINILM_MAX_NUM_BATCHED_TOKENS`. Chunking is a scheduler/runtime behavior and is
invisible to the plan artifact (single-plan rule, IR-M6): no plan change is needed or made.

**The numerics contract (M7-W1/W2, Qwen3-8B, mars GPU).** bf16 divergence between a
chunked prefill and a single-shot prefill of the same prompt is **shape-dependent GEMM
numerics**, not a chunking defect — the chunked path is exactly correct. Gate chunked
prefill by these three rules, NOT by single-vs-chunk equality:

1. **Chunk-k KV == standalone same-shape prefill KV, bitwise.** Measured with the
   `InferEngine.dump_kv_cache_host()` debug API (per-rank/per-layer raw cache bytes;
   dump layout `[K | V]`, per-token block = 256 tok x 8 kv_heads x 128 dim x 2 B = 0.5 MiB
   per half). Chunk 1 (tokens 0-255) of a 512-token/chunk-256 run is **bitwise identical**
   to a standalone 256-token prefill (K and V, layer 1 raw diff = 0; reproduced on both
   the native and the IrModel family). Chunks k>1 intentionally cannot match a standalone
   prefill of their own token slice (their hidden states attend to the full prefix); the
   correct shape-class comparison for them is against the matching slice of a single-shot
   run of the same total prompt, which lands in the recorded 1-ulp class below.
2. **Determinism.** Chunked runs are bitwise deterministic across fresh processes
   (KV cache sha256 + greedy tokens identical over 3 repeats at 512/chunk-256, 2 repeats
   at 556/chunk-300 and at serve level).
3. **Coherence.** Greedy continuation after a chunked prefill is identical across repeats
   and retrieves planted context (the "ZEBRA-4271" probe hits at 762 tokens/chunk-256
   unit shape and at 5150 tokens/chunk-1024 serve shape).

Cross-shape (chunked vs single-shot) KV/logits differences are the recorded accuracy
class: ~99 % of differing bf16 elements move by <= 4 ulps (p99 1-4; the max-ulp tail is
near-zero values crossing exponent boundaries), same as the M2 precedent. Greedy tokens
may diverge from single-shot from ~17 decoded tokens in at long prompts (5150) — an
expected residual, not a failure; within one shape family the chunked run is its own
deterministic reference.

**Cross-family note.** At TP1 the native family and the IrModel family (staged config,
decode plan, provenance line confirmed) produce **bitwise identical** chunked-prefill KV
and tokens (512 and 1024 prompts, chunk 256) — same kernels. Cross-family equality is a
TP1 fact; at TP4 greedy continuations between families live in the M2/M6 accuracy class
and must not be gated on equality.

**Misalignment note.** Plain misaligned chunk sizes are aligned away at init; the
misaligned case is exercised by the final partial chunk (verified: 256 + 256 + 44 run is
deterministic, its chunk-1 matches standalone-256 bitwise, its final partial chunk matches
the single-shot same-slice within the recorded class, and the continuation retrieves the
planted code).

**Chunking overhead (e2e, evalscope gsm8k N=200 O=512, sequential, TP4 paged+graph,
`--chunked-prefill-size 1024`, 2026-12-23 pod tj-112).** Unchunked records of M6:
native 35.21 tok/s, IrModel 33.87 tok/s. With chunking: native 34.04 tok/s
(avg lat 15.041 s) = **−3.3 %**, inside a small-overhead expectation; IrModel
29.44 tok/s (avg lat 17.392 s) = **−13.1 % vs its own M6 record** and −13.5 % vs
chunked native — **beyond the ±5 % band**, recorded honestly as an open M7 follow-up
(ir decode-plan path under chunked scheduling; the "Device graph disabled" warnings
are identical in the M6 unchunked ir log, so graph capture is not the delta).
Accuracy class is equal (both legs 0.0 on BLEU/Rouge exactly as the M6 run of record;
27/200 greedy texts byte-identical across legs, the TP4 bf16 chaos class).

**Verification recipes of record** (`scratch-m7/` in the milestone worktree):
`m7_w2_unit.py` + `m7w2_run.sh` (unit parity + KV dumps), `m7w2_analyze3.py` (gate
analyzer), `m7w3_driver.sh` (TP4 serve sanity with chunking), `m7w3_e2e.sh` (chunked
e2e bench).

## Device portability

**One plan artifact rebuilds on any device the vendored runtime covers.** The
artifact carries no target-device pin: the builder is a frontend product (CPU-only
capture; all capture-time `device` constants are `"cpu"` placeholders), and the
embedded `native` block holds only device-agnostic structure (layer kinds, fused
flags, config, digests). Device selection happens at serve time via `--device`
(`cpu`, `mars`, …): the C++ templates re-derive the device-gated construction
flags per device, and the operator dispatcher binds each plan op to that
device's implementation. TP is likewise not pinned — the same artifact served at
TP1 and TP4 across the milestones (weight recipes shard per rank at load).

Verified evidence (same plan file, multiple devices): the Qwen3-8B decode plan
served bitwise-identically on CPU TP1 (`6b4dd793…`) and mars GPU TP1/TP4
(`410135c4…` on both); the Source-B vllm plan (captured on CPU) served
bitwise-identical on GPU (`410135c4…`).

Boundary: portability means runtime portability, not unlimited kernel coverage.
A device lacking kernels for a plan op fails via the not-implemented contract
(§7 — named op at first submit), never a silent degradation.

## Device profiles (M17-IR-M5)

**Resolution finding (what the profile is NOT):** on mars the runtime already
fuses unconditionally — `rmsnorm.cpp` submits `infini::ops::FusedAddRmsNorm`
whenever the device is mars, and `INFINI_OPS_TRACE_CALLS` shows
`FusedAddRmsNorm` ×72 on both serving legs of the Qwen3-8B G2 run. There is
therefore no runtime switch to flip: the mars profile is the **derivation
record** of that mapping (which 72 add+rms_norm pairs collapse, why the profile
targets `FusedAddRmsNorm` and not the deprecated `AddRmsNorm`, which fusions
stay disabled) plus a **coverage preflight**. The default lowering stays
byte-identical; the device view is a sidecar, never a fork of the artifact.

### Sidecar + CLI (torch-free)

```bash
python3 tools/plan_ir/profiles.py preflight <plan.json> <device>
```

Real output (pod tj-112, Qwen3-8B plan × mars, 2026-12-22) — 12 lowered kinds
covered, the two vendored-only qk fusions named as gaps:

```
## PREFLIGHT device=mars plan=Qwen3-8B.decode.static.plan.json known_profile=true covered=12 kinds gaps=0 fusions_disabled=2
## COVERED kind=add native=add count=72
## COVERED kind=face.attn_kv native=paged_attention_infinilm count=36
## COVERED kind=matmul native=gemm count=144
## COVERED kind=rms_norm native=rms_norm count=145
## COVERED kind=silu_and_mul native=silu_and_mul count=36
## COVERED kind=view native=view (engine face / view — not a device kernel) count=216
## FUSION_DISABLED pattern=qk_norm native=fused_qk_norm reason=vendored-only: no infini::ops submit site in csrc
## FUSION_DISABLED pattern=qk_rms_norm native=fused_qk_rms_norm reason=vendored-only: no infini::ops submit site in csrc
## INVENTORY device=mars ops=61
## RESULT PASS
```

An unknown device name builds a synthetic empty profile — the full-gap listing
a new-device port wants first (exit 1):

```
## PREFLIGHT device=newdevice ... covered=0 kinds gaps=12 ...
## GAP kind=add native=None count=72 reason=no kernel_variants entry in the newdevice profile
...
## RESULT GAPS missing=[add, ar, embedding, face.attn_kv, face.kv_write, face.rope, face.rope_table, matmul, narrow, rms_norm, silu_and_mul, view]
```

`profile_smoke.py <plan.json> mars` additionally asserts the default lowering is
untouched by the profile pass and emits
`<plan>.profile.<device>.json`-shaped variant data (`fused_pairs`, the 72
add+rms_norm pairs on the 8B plan).

### Gate preflight (C++)

`create_ir_model_config` (after the §5b plan checks, before any allocation)
consults a **static per-device covered-op table** — generated, data-only:
`tools/plan_ir/gen_op_coverage.py` emits `csrc/models/ir_model/op_coverage_mars.h`
from the same profiles.py data (mars ships first; tables exist only for
profiled devices). It is **opt-in per device**: `INFINILM_IR_MODEL_DEVICE=mars`
turns it on; unset — or a device with no generated table — leaves §5b behavior
untouched. Kinds are read from the plan's lowered census plus the native layer
kinds; anything outside the covered set declines **once with the complete
missing list**. The preflight may only ADD declines — it can never permit a
kind the vocabulary declined.

Real one-shot decline (census of a test plan extended with three declining
kinds — the m3-g4 flow; the pinned sha excludes the `lowered` block, so the
gate reaches the preflight):

```
ValueError: infinilm::models::ir_model: PlanDecline — plan '…/m5-w3-census-extended.json': device 'mars' coverage: missing [mhc, mla_sparse, w8a8_grouped_moe]
```

Ordering note: the DSv4 Source-B plan already declines one-shot at §5b
(`native.supported != true [unsupported: ["attention:mla_sparse","ffn:w8a8_grouped_moe","skeleton:mhc"]]`)
before the coverage preflight runs; the preflight adds its decline for plans
whose §5b block is clean but whose *lowered kinds* the device cannot cover.
Verified unchanged behavior: the same census-extended plan constructs with
`INFINILM_IR_MODEL_DEVICE=newdevice` (no table) and with the variable unset.

### Surfaced adaptation item (the next named win)

Both qk fusions are **vendored-only**: the kernels exist in the vendored tree
(`fused_qk_norm` — single qkv buffer + per-head weights; `fused_qk_rms_norm` —
separate q/kv buffers, the natural GQA fit) but csrc has **no
`infini::ops` submit site** for either. Wiring one needs a runtime submit site
plus the buffer-layout contract; the profile keeps them disabled and the
preflight keeps the gap named instead of silent.

## Appendix: coming from vLLM

For users arriving from the vllm-mars 0.30 serving stack: IrModel serves the
**same checkpoint directory, the same weights, the same OpenAI-compatible
HTTP shape** — it replaces only the model family that executes the forward
pass (and with it, vLLM's python-side model implementations and torch.compile
pipeline). Nothing about your tokenizer, prompts, request bodies, or response
format changes.

### The vLLM launch of record (verified on the pod)

The pod's serving image is `vllm 0.30.0` + `vllm_mars 0.30.0+g4d74c1…hpcc3.9.0.100.torch2.10.0`
(plugin `mars → vllm_mars:register`, verified via pip metadata and the
`vllm` CLI). Two environment variables are required on this pod before
`vllm serve` will even start (both verified by experiment on 2026-12-21):

- `LD_LIBRARY_PATH` must include `/opt/hpcc/ompi/lib` (torch import fails
  with `OSError: libmpi.so.40: cannot open shared object file` otherwise);
- `HPCC_PATH=/opt/hpcc` — torch's patched `cpp_extension._find_cuda_home`
  dereferences it unguarded and crashes with
  `TypeError: stat: path should be string, bytes, os.PathLike or integer,
  not NoneType` otherwise.

Verified launch of Qwen3-8B (`/private/zenghua/Qwen3-8B`):

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}
export HPCC_PATH=/opt/hpcc
vllm serve /private/zenghua/Qwen3-8B --port 8851 --max-model-len 2048
```

This ran to `Application startup complete` (init 27.32 s incl. 11.28 s
compilation) and served:

```bash
curl -s -X POST http://127.0.0.1:8851/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "/private/zenghua/Qwen3-8B", "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
# {"…system_fingerprint":"vllm-0.30.0-de24da58"…,
#  "choices":[{"text":" Paris. The capital of Italy is Rome. The capital of Spain is Madrid.", …}]}
```

### The IrModel equivalent (same checkpoint, verified end-to-end)

Same checkpoint directory — `/private/zenghua/Qwen3-8B`, byte-identical
weights; only a plan and one config key are added (via a staged dir so the
shared checkpoint stays pristine, §3). Verified on 2026-12-21, all steps:

```bash
# 1. build the plan (workspace tool, §2) — CPU, ~5 min for 8B
/opt/conda/bin/python $W3/tools/plan_ir/build_plan.py --model /private/zenghua/Qwen3-8B \
    --phase decode --cache static \
    --out $W3/plans/Qwen3-8B.decode.static.plan.json
# ## PLAN …/Qwen3-8B.decode.static.plan.json: nodes=3394 weights=400 inputs=94 graphs=1 export_s=321.7
# ## ops: ['aten']
# ## lowered: nodes=939 segments=74 native_supported=True kinds={'attention': ['gqa'], 'ffn': ['dense']}

# 2. stage the model dir: symlinks to the checkpoint + plan + patched config
#    (config.json["ir_model"] = absolute plan path — see §3)

# 3. serve with the production entry
python -m infinilm.server.inference_server \
    --model /private/zenghua/worktrees-irmodel-m3-20261220/model-irmodel-8b-staged \
    --device mars --tp 1 \
    --enable-paged-attn --block-size 256 --num-blocks 512 --enable-graph \
    --max-new-tokens 128 --ignore-eos --host 127.0.0.1 --port 8852
```

Verified startup lines (provenance — always confirm these, §4):

```text
[infinilm-ir-model] plan=/private/zenghua/worktrees-irmodel-m3-20261220/plans/Qwen3-8B.decode.static.plan.json sha=471bc4a1688896fdef37cc2ac87ce17e81813b709cfd908436319ee620337246 layers=36 kinds={"attention": ["gqa"], "ffn": ["dense"]}
[infinilm::ir_model] plan=…/Qwen3-8B.decode.static.plan.json sha256=6cc1534282dc9fc715b8be96a70040aeef3df8b7d641a6b536f7edfd68dfeb92 content_sha256=471bc4a1688896fdef37cc2ac87ce17e81813b709cfd908436319ee620337246 num_layers=36 attention_kinds=[gqa,…] ffn_kinds=[dense,…] fused_qkv=1 qk_norm=1 fused_gate_up=1 unsupported=[]
```

`/health` → `{"status":"healthy"}`. Same greedy completion as the vLLM leg
above (same checkpoint, same weights):

```json
{"id":"cmpl-c30fd19159594774b686260d82bc02ad","object":"text_completion","created":1797866763,"model":"model-irmodel-8b-staged","choices":[{"text":" Paris. The capital of Italy is Rome. The capital of Spain is Madrid.","index":0,"logprobs":null,"finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":16,"total_tokens":21}}
```

And the sanity-probe gate (§8) on this exact server: **requests=10 errors=0
total_tokens=1280 expected_tokens=1280**.

### Limitation: vLLM-only architectures are not buildable yet

The current builder reads **transformers-format checkpoints** (HF
`config.json` + safetensors, exported through transformers). Models whose
architecture exists only in vLLM — e.g. `DeepseekV4ForCausalLM`, which *is*
registered in this pod's vllm 0.30 (verified:
`vllm.ModelRegistry.get_supported_archs()` contains it) but has no
transformers implementation — **cannot be planned in this tree**. Building
plans from vLLM-registered sources ("Source B") is IR-M4 scope; until then
such checkpoints remain vLLM-only.

### Teardown

Both stacks are torn down the same way after an experiment (verified):

```bash
pkill -9 -f inference_server   # IrModel / stock infinilm entry
pkill -9 -f "vllm serve"       # vllm-mars entry
```

## Source B (`--source vllm`): plans built from the vLLM-registered model

As of this commit the builder has a second front-end: `--source vllm` builds
the **vLLM-registered model class** (via `vllm.model_executor.models`
`ModelRegistry`, no engine) instead of the transformers modeling file, and
captures its decode graph with `torch._dynamo.export` (pre-dispatch FX, one
graph, 0 breaks). The vLLM-only fused ops (`vllm_ir.rms_norm`,
`vllm_ir.fused_add_rms_norm`, `vllm.unified_attention_with_output`,
`vllm.unified_kv_cache_update`) lower 1:1 onto the existing native faces, so
the SAME native vocabulary serves both sources. Recipe of record:
`FINDINGS-W0-vllm-census-20261222.md` / `FINDINGS-W1W2-vllm-source-20261222.md`
(pod tj-112, 2026-12-22).

```bash
# pod env recipe (required before the builder import)
export LD_LIBRARY_PATH="/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}"
export HPCC_PATH=/opt/hpcc MASTER_ADDR=127.0.0.1 MASTER_PORT=295xx RANK=0 WORLD_SIZE=1

# Qwen3-8B Source-B plan (verified 2026-12-22; GPU-TP1 gate below used this artifact)
/opt/conda/bin/python $W3/infinilm/tools/plan_ir/build_plan.py --source vllm \
    --model /private/zenghua/Qwen3-8B --phase decode --cache static \
    --out $W3/plans/Qwen3-8B.vllm-source.plan.json
# ## PLAN …: nodes=2701 weights=398 inputs=75 export_s=… graphs=1
# ## lowered: nodes=975 segments=74 native_supported=True kinds={'attention': ['gqa'], 'ffn': ['dense']}
```

**Cross-source gate (verified).** Serving that plan on the same checkpoint via
the §3 config key (`infinilm.plan_ir` gate = the §9 stdlib sequence, CHECK OK)
and running the §8 G2 harness on **mars GPU TP1, bfloat16**:

```text
## G2 LEG {"leg": "ir", "plan": "…/Qwen3-8B.vllm-source.plan.json", "device": "mars",
   "sha256": "410135c410b14f97a98122457f8f367cb202a76dd5cecc7c0ec2f806d66f6921", …}
```

`410135c4…` is bitwise-identical to the IR-M1 native GPU TP1 reference — the
Source-B plan serves the same logits as the native family and as Source A.
The Source-A/Source-B lowered-op diff is minimal: **every kind identical, only
`view` 252 vs 216 (+36 = +1/layer)** — vLLM reshapes q/k back to flat
`[seq, width]` after q_norm/k_norm (RoPE works on `[tokens, -1, 128]`) while HF
keeps the 4D head layout with transposes; one extra view per layer survives,
all folded into the same faces. `face.rope_table` lands in `segA_L0` instead
of the head segment (vLLM computes the table from a CSE-shared `cos_sin_cache`
inside the layer body) — stateless, semantically identical.

### DSv4 decline record (kernel-boundary stubs, verified 2026-12-22)

`DeepseekV4ForCausalLM` (vLLM-only architecture) **cannot be served** by the
native vocabulary — and since W3 the plan builder *proves it from a real vLLM
graph*, not just the sibling record. W0 showed direct capture fails at the mHC
tilelang boundary (three documented failure modes), so the capture runs behind
**kernel-boundary stubs**: `--stub-decline` replaces the exact callables the
model calls (`mhc_pre_broadcast/pre/fused_post_pre/post_tilelang`,
`hc_head_fused_kernel_tilelang`, the sparse-MLA attention forward, and the
w8a8 grouped-MoE FFN forward — every DSv4 FFN, including the "dense"
1-expert layer, runs the same fused-MoE kernel family) with fake-only
`torch.ops.vllm::*` custom ops (`tools/plan_ir/vllm_stubs.py`); dynamo traces
through them, the stubs land in the plan as recorded raw ops
(`provenance.kernel_boundary_stubs`), and `native_spec` declines with the
named mechanisms.

```bash
# tiny 2-layer random-init DSv4 (flat config with the W0 workaround attrs baked in)
/opt/conda/bin/python $W3/infinilm/tools/plan_ir/build_plan.py --source vllm --stub-decline \
    --model $W3/scratch-vllm-census/tiny-dsv4-2L-flat --phase decode --cache static \
    --out $W3/plans/DSv4.vllm-source.plan.json
# ## NATIVE SPEC UNSUPPORTED: ['attention:mla_sparse', 'ffn:w8a8_grouped_moe', 'skeleton:mhc'] []
# ## PLAN …: nodes=27 weights=21 inputs=7 graphs=1  lowered nodes=12 native_supported=False
#    kinds={'attention': ['mla_sparse'], 'ffn': ['w8a8_grouped_moe'], 'skeleton': ['mhc']}

# §9 stdlib sequence on the declined plan (all steps pass; the DECLINE is the expected verdict)
# native_spec: supported=False
#   unsupported: ['attention:mla_sparse', 'ffn:w8a8_grouped_moe', 'skeleton:mhc']
#   missing_config: []   layer_kinds: {attention: [mla_sparse], ffn: [w8a8_grouped_moe], skeleton: [mhc]}

# and the factory-level gate, pre-allocation (§6 contract), env per §8 IR leg:
# ValueError: infinilm::models::ir_model: PlanDecline — plan '…/DSv4.vllm-source.plan.json':
#   native.supported != true [unsupported: ["attention:mla_sparse","ffn:w8a8_grouped_moe","skeleton:mhc"]]
```

`unsupported = ["attention:mla_sparse", "skeleton:mhc",
"ffn:w8a8_grouped_moe"]` is the graph-derived kernel list IR-M4's kernel work
targets. Caveats of record: the artifact is captured from the tiny 2-layer
random-init config (stubs make full-config capture the same boundary question,
not a bigger one); the `kv.{i}.{k,v}` cache faces stay the synthesized GQA-shape
placeholders (a real DSv4 cache face is part of the IR-M4 kernel work);
`lm_head` is the engine `face.logits` as for every Source-B plan; the plan is
DECLINED by design and is never served.
