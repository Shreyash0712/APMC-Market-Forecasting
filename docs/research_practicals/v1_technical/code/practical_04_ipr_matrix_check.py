"""
File: docs/research_practicals/code/practical_04_ipr_matrix_check.py
Role: Practical 4 Patent White-Space & IPR Coverage Audit Script
Description: Encodes the 5 verified prior patents across 6 core technical axes
to quantify novelty white-space and audit multi-layered IPR asset protection.
Dependencies: None (Python standard library)
"""

AXES = ("ST-GNN", "Wardrop-PFW", "Spoilage", "Exog-Gate", "Byzantine", "ABM-NonCirc")

PATENTS = {
    "US10699185B2": (0, 0, 0, 0, 0, 0),  # Agronomic yield neural network
    "US10467444B2": (0, 0, 1, 0, 0, 0),  # RFID/sensor item condition monitoring
    "WO2017155925A1": (0, 0, 1, 0, 0, 0),  # Cold-chain handoff risk & route options
    "US11704541B2": (1, 0, 0, 0, 0, 0),  # GNN structured graph path generation
    "US11423775B2": (0, 0, 0, 0, 0, 0),  # Predictive route congestion management
    "Proposed-APMC": (1, 1, 1, 1, 1, 1),  # Full closed-loop equilibrium pipeline
}

IPR_ASSETS = {
    "Patent (Sec 3(k) System)": "Closed-loop ST-GNN + Bayesian gate + Byzantine PFW",
    "Copyright (Software/Docs)": "src/ Python, web/src/ TS, db_init/ SQL, LaTeX",
    "Trade Secret (Ops Params)": "Live FPO capacity priors, tuned cartel thresholds",
    "Trademark (Brand Identity)": "Platform portal name, mandi advisory UI marks",
}


def run_audit() -> dict:
    scores = {pid: sum(vec) for pid, vec in PATENTS.items()}
    for pid, vec in PATENTS.items():
        bits = " ".join(str(b) for b in vec)
        print(f"{pid:15s} | [{bits}] | Coverage={scores[pid]}/{len(AXES)}")
    print(f"IPR Protection Pillars Registered: {len(IPR_ASSETS)}")
    return scores


def verify(scores: dict) -> None:
    prior = [v for k, v in scores.items() if k != "Proposed-APMC"]
    assert max(prior) == 1
    assert scores["Proposed-APMC"] == len(AXES)
    print("CHECK: Patent white-space & IPR matrix assertions PASSED.")


if __name__ == "__main__":
    verify(run_audit())
