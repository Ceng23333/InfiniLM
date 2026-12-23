# MILESTONE M17-IR-M5 — Device-Aware Lowering Profiles (kernel mapping in the IR layer)

Created 2026-12-22 · owner: lead · base: branch `irmodel-m3` (`43ce1995`)
Status: DONE — W0–W4 complete (2026-12-22, branch `irmodel-m3`; commit `95a96c1a` W0–W2, W3+W4 follow-up)

## 1. Problem (operator-identified)

Kernel mapping today is two-stage and device-blind at the IR level:

```
ATen graph → plan_ir.lower() [device-agnostic: generic native ops]
           → IrModel C++ + dispatcher [runtime remap: op + device → impl]
```

Losses observed in-session:
- The lowering emits `fused_add_rms_norm` as an **add + rms_norm pair** although mars ships a
  fused `add_rms_norm` kernel — fusion opportunities are re-discovered (or lost) at runtime.
- Source-B (`unified_attention_with_output`) and mars-port kernel-mapping decisions live in
  IrModel C++ branches / one-off lowering entries instead of a table.
- Porting a new device means touching IrModel C++ (the mars kMars alignment) plus kernels.

## 2. Design (the M5 contract)

**Device-aware lowering profiles**: kernel mapping moves into **per-device lowering tables**
in `plan_ir`; IrModel consumes the already-optimal device-lowered graph with no runtime remap.

1. `lower(plan, device_profile=<cpu|mars|…>)` — each profile maps source ops to that
   device's **best** native op (fused where the device ships one, split where it doesn't).
2. **Artifacts stay portable**: the base plan is unchanged; the device lowering is a variant
   (`plan.lowered.mars` section or sidecar). One capture still serves every device.
3. **IrModel atrophies**: the C++ remap/flag layer becomes a fallback; profiles roll out per
   family (Qwen3 first).
4. **Adaptation = write a table + kernels**: new device ports by authoring a profile; the
   device-coverage preflight lists gaps by name (completes M17 §5b: today's contract fails
   incrementally at first-submit — the preflight makes it a one-shot inventory).
5. **Contract integration**: an op a profile maps but the device lacks still declines by
   name; fused-vs-split choices are explicit and reviewable in the table.

Non-goals: per-device artifacts (no device pin — portability preserved); consuming vLLM
compiled caches (Source B captures graphs only); replacing the runtime dispatcher (it stays
as fallback while profiles roll out).

## 3. Steps

| # | step | action | exit criterion |
|---|---|---|---|
| W0 ✅ | kernel inventory | enumerate the vendored InfiniOps device implementation surface per device (cpu/mars — from the vendored tree's ops dirs + public API), diff vs the plan_ir lowering table's emitted native ops; identify every fusion opportunity (fused kernels whose split pair the current table emits) | DONE — mars/cpu inventories in `profiles.py` (mars 61 ops, cpu 57); fusion decision points annotated; qk_norm/qk_rms_norm flagged vendored-only (kernels exist, no csrc submit site) |
| W1 ✅ | profile mechanism | `lower(plan, device_profile=…)` + profile tables in `tools/plan_ir/` (data-driven, torch-free); artifact layout: variant section/sidecar; coverage preflight generator | DONE — `lower(plan, device_profile="mars")` torch-free on the 8B plan; sidecar `<plan>.profile.mars.json`; default lowering proven byte-identical (SSA minus `fused` flag) |
| W2 ✅ | first fused win | Qwen3-8B: mars profile lowers `add+rms_norm` pairs → the mars fused `add_rms_norm` native op everywhere the pair appears; IrModel consumes the variant and serves | DONE (as derivation record) — **runtime resolution: IrModel already submits FusedAddRmsNorm unconditionally on kMars** (rmsnorm.cpp; trace shows ×72 on both legs) — no runtime switch to flip; G2 GPU TP1 bf16: ir sha == native ref `410135c4` bitwise; serving p50 15.1683 ms/tok vs recorded ir 15.3421 |
| W3 ✅ | preflight | device-coverage preflight at the gate + `plan_ir` sidecar (`plan.coverage.<device>.json`, torch-free) | DONE — CLI `profiles.py preflight <plan> <device>` (8B×mars: 12 kinds covered, qk_norm/qk_rms_norm named gaps; ×newdevice: full 12-gap listing); gate: generated `op_coverage_mars.h` + opt-in `INFINILM_IR_MODEL_DEVICE` preflight in `create_ir_model_config`; real captures: 8B×mars constructs; census-extended plan one-shot declines `missing [mhc, mla_sparse, w8a8_grouped_moe]`; DSv4×mars still declines at §5b first (`native.supported != true [unsupported: …]`); no-table/unset devices unchanged (m5-w3-gate.py all 5 cases PASS, pod tj-112) |
| W4 ✅ | close | doc section (§ Device profiles), STATE.md, ledger per measured run; commit/push; ITW pin if requested | DONE — `docs/ir_model_usage.md` "Device profiles" section (resolution finding, sidecar+CLI with real output, gate behavior with the real decline, surfaced fused_qk_norm adaptation item); milestone table updated; committed on `irmodel-m3` (no push per instruction) |

## 4. Risks
- Fused-kernel numerics: a fused op may not be bitwise vs its split pair (reduction order) —
  gate per the M2 recorded-class precedent, never silently accept.
- Profile staleness vs kernel availability: W0's inventory is generated from the vendored
  tree; regenerate on vendored bumps.
- Vocab coupling: new fused native kinds extend the gate vocabulary deliberately (named, not
  silent).

## 5. References
- MILESTONE-M17 §5b (not-implemented contract), §IR-M4b (Source B), STATE.md (IR-M1–M3b records).
- In-session evidence: the add+rms_norm pair lowering; Source-B's 4 lowering entries; the
  mars fused `add_rms_norm` kernel (`src/native/cuda/mars/ops/add_rms_norm`).
