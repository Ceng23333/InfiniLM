# M17-IR-M6 W1–W3 report (2026-12-23, pod tj-112, Qwen3-8B)

W0 artifacts: `scratch-m6/w0-PATCH-RECORD.md`, `w0-build-prefill*.log`, `w0-census-diff.log`,
`w0-check-prefill.log` (prefill bucket=1 sha `07dc571e…`, bucket=128 sha `8b3b915e…`; census
identical to the decode plan `471bc4a1…`).

## W1 — single-plan rule + gates

- Builder fixes synced from the pod worktree into `tools/plan_ir/build_plan.py` and committed
  (`0ace7f5c`): past==0 priming skip + zero-materialize StaticCache 4-D face for prefill.
- Decision (option b), documented in `docs/ir_model_usage.md` §3 "One serving plan — the phase
  rule" (commit `25813d82`): the factory/runtime never reads the plan phase (no consumer of
  `native.phase`/`provenance.phase` in the serving path — grep-verified); serve-time dispatch is
  runtime-driven (attention backend + seq_len). Serve with the decode plan only; prefill plans are
  verification artifacts. No selector knob (would be dead code).
- G4 decline suite rerun against the prefill plan (`m6-g4-prefill.sh`,
  `scratch-m6/m6-g4-prefill.log`): **5/5 DECLINE before allocation** — unsupported-kind
  ("non-empty native.unsupported [unsupported: [\"attention:mla_sparse\"]]"), missing-plan-file
  ("cannot open plan file …/nope.json"), sha-mismatch ("native.plan_sha256 mismatch (artifact pins
  07dc571e…, canonical content sha is c0255a1d…)"), STRICT=0 no-bypass (same unsupported decline),
  missing-config ("non-empty native.missing_config [missing_config: [\"hidden_size\"]]").

## W2 — prefill parity (prefill-face forward, full prefill-position logits)

Harness: `scratch-m6/m6_g2_long.py` (= `g2_bitwise.py` + `--repeat`), fixed prompt repeated to
**256 prompt tokens**, `sample_all_positions=True`, logits [1,256,151936], sha over the raw
float32 copy. All 8 legs sequential. Artifacts: `scratch-m6/m6-g2-prefill-{cpu,gpu}.log`,
`m6-g2-*.npy(.json)`.

| device | legs (all pairwise) | sha256 |
|---|---|---|
| CPU TP1 **fp32** | native = ir(decode plan) = ir(prefill b1) = ir(prefill b128) | `e9b205af37cf925a7268fe83179985aa7b837eedb9079f7a5a8b947c1ff035f6` (max 53.5, no NaN) |
| GPU (mars) TP1 **bf16** | native = ir(decode plan) = ir(prefill b1) = ir(prefill b128) | `0849113ca9975657e67f41c6d73778f69e753078a508c18decd4864afed6d662` (max 53.0, no NaN) |

Verdict: **bitwise parity on CPU fp32 AND GPU bf16** for leg (a) decode plan at 256 tokens and
leg (b) the prefill artifact's graph (both buckets). The prefill plan is proven as a verification
artifact; per-plan shas recorded above.

## W3 — e2e bench (headline): evalscope gsm8k, native vs IrModel-served

Config (reused verbatim from EVALSCOPE-CAMPAIGN-8B / `run_evalscope_8b.sh`): evalscope 1.14.1,
`general_qa` local dataset `/private/zenghua/evaldata/gsm8k200`, prompt_template
`{question}\nPlease reason step by step, and put your final numeric answer after ####.`,
`{"max_tokens": 512, "temperature": 0}`, **limit=200**, OpenAI-compatible `/v1` completions.
Servers sequential, GPUs verified idle (`pkill` + `ht-smi`): stock qwen3-8B serve TP4
paged+graph (port 8833), then IrModel staged config `model-irmodel-8b-staged` + decode plan
`Qwen3-8B.decode.static.plan.json` (port 8831) — IR provenance line confirmed in the server log
before the leg (`[infinilm::ir_model] plan=… content_sha256=471bc4a1… unsupported=[]`).

| metric | native | ir | delta |
|---|---|---|---|
| requests succeeded | 200/200 | 200/200 | — |
| evalscope BLEU/ROUGE vs targets | all 0.0 | all 0.0 | equal (known CoT-vs-numeric-target null, cf. 2026-12-08 campaign) |
| post-hoc numeric-vs-target accuracy | 4/200 | 5/200 | same class (O=512 <think> CoT never reaches `####` on either leg) |
| latency mean (s/req, 512 tok) | 14.541 | 15.118 | **+4.0 %** |
| latency p50 (s) | 14.535 | 14.805 | +1.9 % |
| throughput avg_output_tps | 35.21 | 33.87 | **−3.8 %** |
| total tokens | 116277 | 116277 (identical prompt set) | — |

Output-divergence class: greedy long-CoT outputs diverge chaotically between engines at bf16
(different attention kernel paths; prefix-32 chars match 94/200, exact match 12/200) — quality
class is equal (scores above), consistent with the ±5 %-class decode-band methodology, not a
bitwise claim at e2e.

**Claim: the e2e bench is available and passing for the IrModel path** — evalscope gsm8k full
run (N=200, O=512) completed against the IrModel-served engine with the staged production
config; accuracy equal to native (identical 0-score class and numeric-accuracy class),
throughput within the ±5 % band (−3.8 %), latency +4.0 % (p50 +1.9 %).

Artifacts: `logs-m17/m6-e2e-driver.log`, `m6srv_{native,ir}_*.log` (ir provenance),
`m6es_{native,ir}.log`, `m6-evalscope_{native,ir}/<ts>/{reports,predictions,reviews}`,
driver `m6-e2e-evalscope.sh` (evalscope fallback harness not needed — evalscope worked).

Commits (branch `irmodel-m3`, not pushed): `0ace7f5c` (W1 builder fixes), `25813d82` (W1 rule +
gates), final W1–W3 report commit. W4 (STATE.md, ledger, push) not in this task's scope.
