"""
File: docs/research_practicals/code/practical_01_gap_audit.py
Role: Practical 1 Simple Research-Gap Check
Description: Confirms market count, tuning gain, and herding vs. balanced profit.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "data" / "processed" / "st_gnn_v2_meta.json"
P6A = ROOT / "data" / "processed" / "phase6a" / "phase6a_benchmark_results.json"
P6B = ROOT / "data" / "processed" / "phase6b" / "phase6b_benchmark_results.json"
meta = json.loads(META.read_text(encoding="utf-8"))
p6a = json.loads(P6A.read_text(encoding="utf-8"))
p6b = json.loads(P6B.read_text(encoding="utf-8"))
raw = p6a["models"]["ST_GNN v2 (GATv2 + Causal TCN)"]["raw"]
cal = p6a["models"]["ST_GNN v2 (GATv2 + Causal TCN)"]["calibrated_temp_bias"]
sev = p6b["experiment_4_non_circular_misspecification"]["Severe Misspecification"]
print(f"Markets tracked : {meta['num_nodes']} mandis ({meta['horizon']}-day outlook)")
print(f"Crash alert err : {raw['crash_ece']:.4f} -> {cal['crash_ece']:.4f}")
print(f"Chasing 1 price : INR {sev['HerdingApp']['profit_mean']:.0f}/day")
print(f"Local market    : INR {sev['StatusQuo']['profit_mean']:.0f}/day")
print(f"Balanced routing: INR {sev['Intervention']['profit_mean']:.0f}/day")
assert cal["crash_ece"] < raw["crash_ece"]
assert sev["HerdingApp"]["profit_mean"] < sev["StatusQuo"]["profit_mean"]
assert sev["StatusQuo"]["profit_mean"] < sev["Intervention"]["profit_mean"]
print("Result: All gap checks PASSED.")
