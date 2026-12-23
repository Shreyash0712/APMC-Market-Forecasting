"""
File: docs/research_practicals/code/practical_01_gap_audit.py
Role: Practical 1 Reproducible Research-Gap Audit Script
Description: Inspects st_gnn_v2_meta.json, phase6a_benchmark_results.json, and
phase6b_benchmark_results.json to verify the quantitative motivation for
Research Gaps RG1-RG4 (calibration shift, spatial attention gain, herding loss).
Dependencies: json, pathlib (standard library)
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "data" / "processed" / "st_gnn_v2_meta.json"
P6A = ROOT / "data" / "processed" / "phase6a" / "phase6a_benchmark_results.json"
P6B = ROOT / "data" / "processed" / "phase6b" / "phase6b_benchmark_results.json"


def run_audit() -> dict:
    meta = json.loads(META.read_text(encoding="utf-8"))
    p6a = json.loads(P6A.read_text(encoding="utf-8"))
    p6b = json.loads(P6B.read_text(encoding="utf-8"))

    tcn = p6a["models"]["Causal TCN (No-Graph)"]["raw"]
    raw = p6a["models"]["ST_GNN v2 (GATv2 + Causal TCN)"]["raw"]
    cal = p6a["models"]["ST_GNN v2 (GATv2 + Causal TCN)"]["calibrated_temp_bias"]
    sev = p6b["experiment_4_non_circular_misspecification"]["Severe Misspecification"]

    print(f"Canonical Graph: {meta['num_nodes']} nodes | "
          f"Horizon: {meta['horizon']}d | Embargo: {meta['embargo_days']}d")
    delta_pct = (cal["crash_ece"] / raw["crash_ece"] - 1.0) * 100.0
    print(f"RG1 Calibration: Crash ECE {raw['crash_ece']:.4f} -> "
          f"{cal['crash_ece']:.4f} ({delta_pct:.1f}%)")
    print(f"RG1 Graph Gain : Crash AP {tcn['crash_ap']:.4f} -> "
          f"{raw['crash_ap']:.4f} | Spike AP {tcn['spike_ap']:.4f} -> "
          f"{raw['spike_ap']:.4f}")
    print(f"RG3/4 Severe   : Herding {sev['HerdingApp']['profit_mean']:.2f} vs "
          f"SQ {sev['StatusQuo']['profit_mean']:.2f} vs "
          f"UE {sev['Intervention']['profit_mean']:.2f} INR/d")
    return {"meta": meta, "raw": raw, "cal": cal, "sev": sev}


def verify(res: dict) -> None:
    assert res["meta"]["num_nodes"] == 1054
    assert res["cal"]["crash_ece"] < res["raw"]["crash_ece"]
    assert res["raw"]["spike_ap"] > 0.44
    sq = res["sev"]["StatusQuo"]["profit_mean"]
    hd = res["sev"]["HerdingApp"]["profit_mean"]
    ue = res["sev"]["Intervention"]["profit_mean"]
    assert hd < sq < ue
    print("CHECK: All RG1-RG4 audit assertions PASSED.")


if __name__ == "__main__":
    verify(run_audit())
