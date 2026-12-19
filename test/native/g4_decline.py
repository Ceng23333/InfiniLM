#!/usr/bin/env python
"""IR-M1 G4 decline tests — the fail-closed factory gate.

Sha rule of record (plan_sha.hpp): sha256(json.dumps(raw, sort_keys=True)) over
the plan BEFORE the "lowered"/"native" blocks are embedded. Therefore:
  - tampering ONLY inside the native block leaves the pinned sha valid, so the
    gate reaches the unsupported-kind / decline checks (case 1, 4);
  - tampering the raw plan (case 3) breaks the sha and must decline at the sha gate.

Cases (all must throw at engine init, BEFORE weight/allocation work):
  1. unsupported-kind plan : native.layers["0"].attention.kind = mla_sparse
  2. missing plan file     : INFINILM_IR_MODEL_PLAN -> nonexistent path
  3. sha-mismatch plan     : raw config.hidden_size perturbed (sha no longer matches)
  4. STRICT=0 no bypass    : case 1 + INFINILM_IR_MODEL_STRICT=0 must still decline

Exit 0 iff every case declines.
"""
import json
import os
import subprocess
import sys

W = "/private/zenghua/worktrees-irmodel-m1-20261218"
MODEL = "/private/zenghua/Qwen3-8B"
CANONICAL_PLAN = os.path.join(W, "plans/Qwen3-8B.decode.static.plan.json")


def run_case(name: str, env_plan: str, extra_env=None) -> bool:
    env = dict(os.environ)
    env["INFINILM_IR_MODEL_OVERRIDE"] = "qwen3"
    env["INFINILM_IR_MODEL_PLAN"] = env_plan
    env.update(extra_env or {})
    code = (
        "from infinilm.llm import LLM;"
        "llm = LLM(model_path=%r, device='cpu', dtype='bfloat16',"
        " tensor_parallel_size=1, cache_type='static', max_cache_len=256,"
        " static_cache_capacity=1, enable_graph=False, enable_prefix_caching=False);"
        "print('## UNEXPECTED CONSTRUCT')" % MODEL
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    declined = proc.returncode != 0 and "UNEXPECTED CONSTRUCT" not in proc.stdout
    msg = (proc.stderr + proc.stdout).strip().splitlines()
    tail = " | ".join(m for m in msg if "UNEXPECTED" not in m)[-3:][-400:]
    print(f"## G4 {name}: {'DECLINE' if declined else 'FAIL'} rc={proc.returncode}")
    print(f"   {tail}")
    return declined


def main() -> int:
    ok = True
    plans = os.path.join(W, "plans")
    with open(CANONICAL_PLAN) as fh:
        plan = json.load(fh)

    # Case 1 + 4: tamper ONLY inside the native block (sha untouched).
    p1 = os.path.join(plans, "g4-unsupported.json")
    plan["native"]["layers"]["0"]["attention"]["kind"] = "mla_sparse"
    plan["native"]["unsupported"] = ["attention:mla_sparse"]
    with open(p1, "w") as fh:
        json.dump(plan, fh)

    # Case 3: tamper the raw plan so the pinned sha no longer matches.
    p3 = os.path.join(plans, "g4-sha-mismatch.json")
    plan3 = json.loads(json.dumps(plan))
    plan3["config"]["hidden_size"] += 1
    plan3["native"]["layers"]["0"]["attention"]["kind"] = "gqa"
    plan3["native"]["unsupported"] = []
    with open(p3, "w") as fh:
        json.dump(plan3, fh)

    ok &= run_case("unsupported-kind", p1)
    ok &= run_case("missing-plan-file", os.path.join(plans, "g4-does-not-exist.json"))
    ok &= run_case("sha-mismatch", p3)
    ok &= run_case("strict-0-no-bypass", p1, extra_env={"INFINILM_IR_MODEL_STRICT": "0"})

    # Case 5: missing config key — the builder records the gap in
    # native.missing_config (gate contract: non-empty list declines).
    p5 = os.path.join(plans, "g4-missing-config.json")
    with open(CANONICAL_PLAN) as fh:
        plan5 = json.load(fh)
    plan5["native"]["missing_config"] = ["hidden_size"]
    with open(p5, "w") as fh:
        json.dump(plan5, fh)
    ok &= run_case("missing-config-key", p5)

    print("## G4 RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
