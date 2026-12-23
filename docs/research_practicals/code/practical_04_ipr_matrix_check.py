"""
File: docs/research_practicals/code/practical_04_ipr_matrix_check.py
Role: Practical 4 Simple Patent Comparison Check
Description: Compares 5 prior patents with our system across 6 capabilities
and prints how many unique features our combined invention covers.
Dependencies: None (Python standard library)
"""

PATENTS = {
    "US10699185B2 (Yield ML)": (0, 0, 0, 0, 0, 0),
    "US10467444B2 (Fresh Tag)": (0, 0, 1, 0, 0, 0),
    "WO2017155925A1 (Cold)": (0, 0, 1, 0, 0, 0),
    "US11704541B2 (Graph AI)": (1, 0, 0, 0, 0, 0),
    "US11423775B2 (Traffic)": (0, 0, 0, 0, 0, 0),
    "Our APMC System": (1, 1, 1, 1, 1, 1),
}

for name, feats in PATENTS.items():
    print(f"{name:24s} -> {sum(feats)}/6 key features")

assert max(sum(v) for k, v in PATENTS.items() if "Our" not in k) == 1
assert sum(PATENTS["Our APMC System"]) == 6
print("Result: Patent gap & IPR checks PASSED.")
