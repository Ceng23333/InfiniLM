#!/usr/bin/env python
"""M17-IR-M5 W3 gate verification — the device-coverage preflight in the factory.

Cases (INFINILM_IR_MODEL_DEVICE = opt-in per-device covered-op table):
  A pass-8b-mars   : Qwen3-8B plan x mars  -> preflight adds NO decline, construct OK
  B decline-oneshot: 0.6B plan census extended with mla_sparse/w8a8_grouped_moe/mhc
                     (tamper ONLY the `lowered` block — the pinned sha excludes it,
                     exactly the m3-g4 flow) x mars -> ONE PlanDecline listing all three
  C no-table-no-op : same tampered plan x device 'newdevice' (no generated table)
                     -> preflight stays out of the way, construct OK (§5b unchanged)
  C2 unset-no-op   : same tampered plan, INFINILM_IR_MODEL_DEVICE unset -> construct OK
  D dsv4-5b-first  : DSv4.vllm-source.plan.json x mars -> §5b gate (native.supported
                     != true) fires first — captured verbatim for the doc.

Exit 0 iff all cases behave as designed.
"""
import json
import os
import subprocess
import sys

W = "/private/zenghua/worktrees-irmodel-m3-20261220"
PLANS = os.path.join(W, "plans")
MODEL_8B = "/private/zenghua/Qwen3-8B"
MODEL_06B = "/private/zenghua/Qwen3-0.6B"

BASE_ENV = dict(os.environ)
BASE_ENV["INFINILM_IR_MODEL_OVERRIDE"] = "qwen3"

CODE = (
    "import infinilm.llm as L;"
    "llm=L.LLM(model_path=%r, device='cpu', dtype='bfloat16',"
    " tensor_parallel_size=1, cache_type='static', max_cache_len=256,"
    " static_cache_capacity=1, enable_graph=False, enable_prefix_caching=False);"
    "print('## CONSTRUCT OK')"
)


def run_case(name, expect, model, plan, extra_env):
    env = dict(BASE_ENV)
    env["INFINILM_IR_MODEL_PLAN"] = plan
    env.update(extra_env or {})
    proc = subprocess.run([sys.executable, "-c", CODE % model],
                          env=env, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    constructed = "## CONSTRUCT OK" in proc.stdout
    declined = (not constructed) and "PlanDecline" in out
    ok = (constructed if expect == "construct" else declined)
    lines = [l for l in out.splitlines() if "PlanDecline" in l or "CONSTRUCT OK" in l]
    print(f"## W3GATE {name}: expect={expect} -> "
          f"{'OK' if ok else 'FAIL'} rc={proc.returncode} constructed={constructed}")
    for l in lines[:3]:
        print("   " + l.strip()[:400])
    return ok


def main() -> int:
    ok = True
    p8b = os.path.join(PLANS, "Qwen3-8B.decode.static.plan.json")
    p06 = os.path.join(PLANS, "Qwen3-0.6B.decode.static.plan.json")

    # Tamper ONLY the lowered block (excluded from the pinned sha — m3-g4 rule).
    with open(p06) as fh:
        tam = json.load(fh)
    tam["lowered"]["lowered"]["census"]["mla_sparse"] = 1
    tam["lowered"]["lowered"]["census"]["w8a8_grouped_moe"] = 1
    tam["lowered"]["lowered"]["census"]["mhc"] = 1
    ptam = os.path.join(PLANS, "m5-w3-census-extended.json")
    with open(ptam, "w") as fh:
        json.dump(tam, fh)

    ok &= run_case("A-pass-8b-mars", "construct", MODEL_8B, p8b,
                   {"INFINILM_IR_MODEL_DEVICE": "mars"})
    ok &= run_case("B-decline-oneshot-mars", "decline", MODEL_06B, ptam,
                   {"INFINILM_IR_MODEL_DEVICE": "mars"})
    ok &= run_case("C-no-table-newdevice", "construct", MODEL_06B, ptam,
                   {"INFINILM_IR_MODEL_DEVICE": "newdevice"})
    ok &= run_case("C2-device-unset", "construct", MODEL_06B, ptam, {})
    ok &= run_case("D-dsv4-mars-5b-first", "decline", MODEL_06B,
                   os.path.join(PLANS, "DSv4.vllm-source.plan.json"),
                   {"INFINILM_IR_MODEL_DEVICE": "mars"})
    print("## W3GATE RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
