#!/usr/bin/env python3
"""M17-IR-M5 W1/W3 smoke (torch-free): profile variant + coverage preflight on a plan.

Usage: python3 profile_smoke.py <plan.json> [device]
Checks (exit 1 on failure):
  1. default lower() is unchanged by the profiles import (the profile pass never
     mutates the default path);
  2. lower(plan, device_profile=<device>) runs and records fused add+rms_norm pairs;
  3. coverage_preflight(plan, device) reports the vendored-only fusions (qk_norm…)
     as coverage gaps, never as silent declines.
"""
import json
import sys

import plan_ir


def main() -> int:
    plan_path = sys.argv[1]
    device = sys.argv[2] if len(sys.argv) > 2 else "mars"
    plan = json.load(open(plan_path))
    plan["_sha256"] = plan["provenance"]["plan_sha256"]
    plan_ir.validate_raw(plan)

    lp_default = plan_ir.lower(json.loads(json.dumps(plan)))
    lp_prof = plan_ir.lower(json.loads(json.dumps(plan)), device_profile=device)

    strip = lambda op: {k: v for k, v in op.items() if k != "fused"}
    core = lambda lp: {"ops": [strip(o) for o in lp["ops"]], "derived": lp["derived"]}
    assert json.dumps(core(lp_default), sort_keys=True) == json.dumps(core(lp_prof), sort_keys=True), \
        "profile pass mutated the default lowering — SSA must stay identical"
    var = lp_prof["profile"]
    print(f"## PROFILE {device}: fused_op={var['fused_op']} pairs={len(var['fused_pairs'])} "
          f"enabled={var['enabled_fusions']}")
    print(f"## COVERAGE_GAPS {json.dumps(var['coverage_gaps'])}")
    pre = plan_ir.coverage_preflight(lp_prof, device)
    print(f"## PREFLIGHT covered={len(pre['covered'])} kinds, "
          f"uncovered={json.dumps(pre['gaps'])}, "
          f"fusions_disabled={json.dumps(pre['fusions_disabled'])}")
    assert var["fused_pairs"], "expected fused add+rms_norm pairs on the 8B plan"
    assert pre["fusions_disabled"], "expected vendored-only fusions reported as gaps"
    return 0


if __name__ == "__main__":
    sys.exit(main())
