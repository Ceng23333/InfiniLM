# IrModel usage guide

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

## 1. What IrModel is

- **The plan artifact IS the model definition.** `tools/build_plan.py` exports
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

The builder runs on the serving pod itself, CPU-only; torch and transformers
are required only at build time (they are optional extras of the package, and
transformers is pinned by the artifact's provenance — rebuild, never patch,
when transformers changes).

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
python tools/build_plan.py --model /private/zenghua/Qwen3-0.6B \
    --phase decode --cache static --out /tmp/plans/Qwen3-0.6B.decode.static.plan.json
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
the missing thing; there is never a silent fallback.

- **Quant-format gate** — engine init, **before any allocation**:
  `ValueError: W8A8 requires int-quantized config_groups`
  (gate: `csrc/layers/quantization/compressed_tensors.hpp:12`).
  Recorded 2026-12-21 (milestone probe, 2026-12-21):
  `Qwen3-30B-A3B-Instruct-2507-int8` (expert-only W8A8, pack-quantized) on
  mars GPU TP1 was rejected at init with exactly this error.
- **Missing device op** — at the **first submit** of an op whose device
  implementation does not exist:
  `ValueError/RuntimeError: no active operator implementation supports these
  parameters (op: N6infini3ops…<OpName>E)` — the mangled op name identifies
  the kernel to vendor (this is how every IR-M1–M3 gap was found, named, and
  then vendored).
- An architecture whose plan needs a kernel face the stack lacks (e.g. W8A8
  grouped-MoE) therefore fails at init or first submit with the named gap —
  the fix is vendoring the named kernel, not editing the plan to look
  supported.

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
`tools/plan_ir.py` (`load → validate_raw → lower → validate_lowered →
native_spec == embedded native`), which is torch-free. Verified snippet and
its real output:

```python
import sys
sys.path.insert(0, "<repo>/tools")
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
