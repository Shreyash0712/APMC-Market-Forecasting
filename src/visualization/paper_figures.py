"""
File: src/visualization/paper_figures.py
Role: Phase 6D Publication Figure Generator
Description: Generates the five multi-panel, 300-DPI publication figures for the
APMC Market Forecasting & Game-Theoretic Routing manuscript directly from verified
Phase 6A/6B/6C benchmark JSONs and live multi-seed Mesa misspecification trajectories.
Dependencies: matplotlib, numpy, pandas, src.simulation.model, src.visualization.utils
"""

import json
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from src.simulation.model import APMCMesaModel
from src.visualization.utils import safe_savefig


def _style_ctx():
    style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    return plt.style.context(style)


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class PaperFigureVisualizer:
    """Renders high-DPI multi-panel figures for Phase 6D research publication."""

    @staticmethod
    def plot_forecasting_baselines_and_calibration(
        phase6a_json_path: str,
        save_png_path: str,
    ):
        """Figure 08: Forecasting Baselines, Regime Stratification, Calibration & Spatial Ablation."""
        data = _load_json(phase6a_json_path)
        models = data["models"]
        regime = data["regime_transition_analysis"]
        spatial = data["spatial_diagnostics"]

        ordered_keys = [
            ("Prior (Train Frequency)", "Prior"),
            ("Persistence (Latest Realized Shift)", "Persistence"),
            ("7-Day Seasonal Naive (P_t -> P_{t+7})", "7d Seasonal"),
            ("GBDT (Weighted, Local-Only)", "GBDT Local"),
            ("GBDT (Weighted, Local+Spatial)", "GBDT L+S (W)"),
            ("GBDT (Unweighted, Local+Spatial)", "GBDT L+S (U)"),
            ("Causal TCN (No-Graph)", "Causal TCN"),
            ("GraphSAGE + Causal TCN", "GraphSAGE+TCN"),
            ("GCN + Causal TCN", "GCN+TCN"),
            ("ST_GNN v2 (GATv2 + Causal TCN)", "ST_GNN v2"),
        ]
        labels = [lbl for _, lbl in ordered_keys]
        crash_ap = [models[k]["raw"]["crash_ap"] for k, _ in ordered_keys]
        spike_ap = [models[k]["raw"]["spike_ap"] for k, _ in ordered_keys]

        with _style_ctx():
            fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300)

            # (A) Crash AP vs Spike AP across all 10 models
            ax1 = axes[0, 0]
            x = np.arange(len(labels))
            w = 0.36
            b1 = ax1.bar(x - w / 2, crash_ap, w, label="Crash AP (Tie-Safe)", color="#d95f02", alpha=0.88)
            b2 = ax1.bar(x + w / 2, spike_ap, w, label="Spike AP (Tie-Safe)", color="#1b9e77", alpha=0.88)
            ax1.axhline(models["Prior (Train Frequency)"]["raw"]["crash_ap"], color="#d95f02", ls=":", lw=1.0, alpha=0.6)
            ax1.axhline(models["Prior (Train Frequency)"]["raw"]["spike_ap"], color="#1b9e77", ls=":", lw=1.0, alpha=0.6)
            ax1.set_xticks(x)
            ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5, fontweight="bold")
            ax1.set_ylabel("Average Precision (AP)")
            ax1.set_ylim(0, 0.54)
            ax1.set_title("(A) Held-Out Embargoed Test Precision-Recall (6,233 Targets)", fontweight="bold")
            ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
            ax1.grid(True, linestyle=":", alpha=0.6)
            ax1.annotate(
                "Peak Spike AP: 0.4427\n(+0.0257 vs No-Graph TCN)",
                xy=(9 + w / 2, spike_ap[-1]),
                xytext=(5.4, 0.475),
                arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.3),
                fontsize=8,
                fontweight="bold",
                color="#0f6b4f",
            )

            # (B) Regime-Transition Stratification
            ax2 = axes[0, 1]
            reg_models = [
                ("7-Day Seasonal Naive", "7d Seasonal"),
                ("GBDT (Weighted, Local-Only)", "GBDT Local"),
                ("Causal TCN (No-Graph)", "Causal TCN"),
                ("ST_GNN v2 (GATv2 + Causal TCN)", "ST_GNN v2"),
            ]
            em_key = "Emergent Regime (Currently Stable at t)"
            on_key = "Ongoing Extreme (Already Crash/Spike at t)"
            em_spike = [regime[em_key]["models"][mk]["spike_ap"] for mk, _ in reg_models]
            on_crash = [regime[on_key]["models"][mk]["crash_ap"] for mk, _ in reg_models]
            on_spike = [regime[on_key]["models"][mk]["spike_ap"] for mk, _ in reg_models]
            x_r = np.arange(len(reg_models))
            w_r = 0.25
            ax2.bar(x_r - w_r, em_spike, w_r, label="Emergent Spike AP (n=5,007)", color="#377eb8", alpha=0.9)
            ax2.bar(x_r, on_spike, w_r, label="Ongoing Extreme Spike AP (n=1,226)", color="#4daf4a", alpha=0.9)
            ax2.bar(x_r + w_r, on_crash, w_r, label="Ongoing Extreme Crash AP (n=1,226)", color="#e41a1c", alpha=0.85)
            ax2.set_xticks(x_r)
            ax2.set_xticklabels([n for _, n in reg_models], fontsize=9, fontweight="bold")
            ax2.set_ylabel("Average Precision (AP)")
            ax2.set_ylim(0, 0.74)
            ax2.set_title("(B) Regime-Transition Stratification (Emergent vs Ongoing)", fontweight="bold")
            ax2.legend(loc="upper left", fontsize=8, framealpha=0.95)
            ax2.grid(True, linestyle=":", alpha=0.6)

            # (C) Calibration Impact on ST_GNN v2
            ax3 = axes[1, 0]
            st = models["ST_GNN v2 (GATv2 + Causal TCN)"]
            cal_stages = ["raw", "calibrated_temp_only", "calibrated_temp_bias"]
            cal_names = ["Raw Logits", "Temp-Only\n(T=1.224)", "Temp+Class-Bias\n(T=2.060)"]
            cal_metrics = [
                ("ece", "Overall ECE", "#377eb8"),
                ("crash_ece", "Crash ECE", "#e41a1c"),
                ("spike_ece", "Spike ECE", "#4daf4a"),
                ("brier_score", "Brier Score", "#984ea3"),
            ]
            x_c = np.arange(len(cal_names))
            w_c = 0.19
            for idx, (m_key, m_lbl, col) in enumerate(cal_metrics):
                vals = [st[s][m_key] for s in cal_stages]
                rects = ax3.bar(x_c + (idx - 1.5) * w_c, vals, w_c, label=m_lbl, color=col, alpha=0.88)
                for r in rects:
                    h = r.get_height()
                    ax3.text(r.get_x() + r.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
            ax3.set_xticks(x_c)
            ax3.set_xticklabels(cal_names, fontsize=9, fontweight="bold")
            ax3.set_ylabel("Calibration / Proper Score (Lower = Better)")
            ax3.set_ylim(0, 0.68)
            ax3.set_title("(C) Post-Hoc Calibration of ST_GNN v2 (Validation-Fit)", fontweight="bold")
            ax3.legend(loc="upper right", fontsize=8, framealpha=0.95)
            ax3.grid(True, linestyle=":", alpha=0.6)
            ax3.annotate(
                "Crash ECE -80.1%\n(0.2448 -> 0.0487)",
                xy=(2 - 0.5 * w_c, st["calibrated_temp_bias"]["crash_ece"] + 0.032),
                xytext=(1.15, 0.36),
                arrowprops=dict(arrowstyle="->", color="#e41a1c", lw=1.3),
                fontsize=8,
                fontweight="bold",
                color="#b30000",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fee0d2", edgecolor="#e41a1c"),
            )

            # (D) Spatial Coupling Tertile Ablation & Decomposed Fidelity+
            ax4 = axes[1, 1]
            dens = spatial["pr_auc_delta_by_density"]
            tertiles = list(dens.keys())
            short_t = ["Low Coupling\n(<=11.34)", "Med Coupling\n(11.34-13.25)", "High Coupling\n(>13.25)"]
            d_crash = [dens[t]["delta_crash_ap"] for t in tertiles]
            d_spike = [dens[t]["delta_spike_ap"] for t in tertiles]
            x_d = np.arange(len(tertiles))
            w_d = 0.32
            r_dc = ax4.bar(x_d - w_d / 2, d_crash, w_d, label="Delta Crash AP (GATv2 - NoGraph TCN)", color="#d95f02", alpha=0.88)
            r_ds = ax4.bar(x_d + w_d / 2, d_spike, w_d, label="Delta Spike AP (GATv2 - NoGraph TCN)", color="#1b9e77", alpha=0.88)
            for rect in list(r_dc) + list(r_ds):
                h = rect.get_height()
                ax4.text(rect.get_x() + rect.get_width() / 2, h + 0.001, f"+{h:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            fid = spatial["fidelity_overall"]
            ax4.text(
                0.03,
                0.68,
                f"Decomposed Fidelity+ (n={fid['count']} nodes):\n"
                f"  Combined: {fid['fid_plus_combined']:+.4f}\n"
                f"  Temporal-Only: {fid['fid_plus_temporal_only']:+.4f} (85.0%)\n"
                f"  Spatial-Top3: {fid['fid_plus_spatial_top3']:+.4f}\n"
                f"  Fidelity- (Suff.): {fid['fid_minus']:.4f}",
                transform=ax4.transAxes,
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f4f8", edgecolor="#377eb8"),
            )
            ax4.set_xticks(x_d)
            ax4.set_xticklabels(short_t, fontsize=9, fontweight="bold")
            ax4.set_ylabel("AP Gain from GATv2 Message Passing")
            ax4.set_ylim(0, 0.068)
            ax4.set_title("(D) Spatial Coupling Tertile Ablation & XAI Fidelity+", fontweight="bold")
            ax4.legend(loc="upper right", fontsize=8, framealpha=0.95)
            ax4.grid(True, linestyle=":", alpha=0.6)

            plt.suptitle(
                "Phase 6A Evaluation: Forecasting Baselines, Post-Hoc Calibration & Spatial Ablations",
                fontsize=14,
                fontweight="bold",
                y=0.98,
            )
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved Figure 08 to: {save_png_path}")

    @staticmethod
    def plot_equilibrium_herding_poa(
        phase6b_json_path: str,
        save_png_path: str,
    ):
        """Figure 09: Closed-Loop Coupling, FW Convergence, Price of Anarchy & Mesa Policies."""
        data = _load_json(phase6b_json_path)
        exp1 = data["experiment_1_closed_loop_coupling"]["real_data_policies"]
        conv = data["experiment_2_convergence_and_poa"]["convergence_comparison"]
        poa_list = data["experiment_2_convergence_and_poa"]["price_of_anarchy_sweep"]
        mesa = data["experiment_3_mesa_baselines"]["regional_catchment_baselines"]

        with _style_ctx():
            fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300)

            # (A) Real-Data Closed-Loop Dispatch (68 episodes)
            ax1 = axes[0, 0]
            pol_keys = ["Herding (Max SMA)", "Static PFW", "Uncalibrated ST-GNN+PFW", "Calibrated ST-GNN+PFW"]
            pol_lbls = ["Herding\n(Max SMA)", "Static PFW\n(Uninformed)", "Uncalibrated\nST-GNN+PFW", "Calibrated\nST-GNN+PFW"]
            profs = [exp1[k]["mean_realized_profit_inr_per_t"] for k in pol_keys]
            pdis = [exp1[k]["mean_realized_pdi"] for k in pol_keys]
            x1 = np.arange(len(pol_keys))
            w1 = 0.36
            b_prof = ax1.bar(x1 - w1 / 2, profs, w1, label="Realized Profit (INR/t)", color="#1b9e77", alpha=0.88)
            ax1.axhline(0, color="black", lw=0.8)
            ax1.set_ylabel("Mean Realized Profit (INR / tonne)", color="#1b9e77", fontweight="bold")
            ax1.tick_params(axis="y", labelcolor="#1b9e77")
            ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
            ax1.set_ylim(-3500, 17500)
            ax1.set_xticks(x1)
            ax1.set_xticklabels(pol_lbls, fontsize=8.5, fontweight="bold")
            ax1_r = ax1.twinx()
            b_pdi = ax1_r.bar(x1 + w1 / 2, pdis, w1, label="Realized PDI (CV)", color="#d95f02", alpha=0.85)
            ax1_r.set_ylabel("Realized PDI (Lower = Better)", color="#d95f02", fontweight="bold")
            ax1_r.tick_params(axis="y", labelcolor="#d95f02")
            ax1_r.set_ylim(0, 0.55)
            ax1.legend([b_prof, b_pdi], ["Realized Profit (INR/t)", "Realized PDI"], loc="upper right", fontsize=8)
            ax1.set_title("(A) Closed-Loop Real Tomato Dispatch (68 Held-Out Episodes)", fontweight="bold")
            ax1.grid(True, linestyle=":", alpha=0.6)
            for rect in b_prof:
                h = rect.get_height()
                va = "bottom" if h >= 0 else "top"
                dy = 250 if h >= 0 else -350
                ax1.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:,.0f}", ha="center", va=va, fontsize=7.5, fontweight="bold")

            # (B) Convergence Comparison: Standard 2/(k+2) FW vs Pairwise FW
            ax2 = axes[0, 1]
            iters = [row["max_iter"] for row in conv]
            sfw_gap = [row["std_fw_gap"] for row in conv]
            pfw_gap = [row["pfw_gap"] for row in conv]
            ax2.semilogy(iters, sfw_gap, "o--", color="#e41a1c", lw=2.2, ms=7, label="Standard 2/(k+2) FW")
            ax2.semilogy(iters, pfw_gap, "s-", color="#377eb8", lw=2.5, ms=7, label="Pairwise FW (Beckmann Line Search)")
            ax2.set_xlabel("Iteration Budget (k)")
            ax2.set_ylabel("Frank-Wolfe Duality Gap (INR/t, log scale)")
            ax2.set_xticks(iters)
            ax2.set_title("(B) Optimization Convergence (V=1,200t vs Cap=1,000t)", fontweight="bold")
            ax2.legend(loc="center right", fontsize=8.5, framealpha=0.95)
            ax2.grid(True, which="both", linestyle=":", alpha=0.6)
            ax2.annotate(
                f"PFW: 0.0011 INR/t\nin 0.72 ms (k=10)",
                xy=(10, pfw_gap[0]),
                xytext=(42, 0.012),
                arrowprops=dict(arrowstyle="->", color="#377eb8", lw=1.4),
                fontsize=8.5,
                fontweight="bold",
                color="#1f5a8a",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f1fa", edgecolor="#377eb8"),
            )

            # (C) Price of Anarchy across Congestion Load Factors
            ax3 = axes[1, 0]
            rhos = [r["load_factor"] for r in poa_list]
            w_ue = [r["welfare_ue_inr"] / 1e6 for r in poa_list]
            w_so = [r["welfare_so_inr"] / 1e6 for r in poa_list]
            poa_vals = [r["price_of_anarchy"] for r in poa_list]
            x3 = np.arange(len(rhos))
            w3 = 0.34
            bu = ax3.bar(x3 - w3 / 2, w_ue, w3, label="Wardrop UE Welfare (M INR)", color="#377eb8", alpha=0.85)
            bs = ax3.bar(x3 + w3 / 2, w_so, w3, label="Social Optimum Welfare (M INR)", color="#4daf4a", alpha=0.85)
            ax3.set_xticks(x3)
            ax3.set_xticklabels([f"ρ={r:.1f}" for r in rhos], fontweight="bold")
            ax3.set_ylabel("System Welfare (Million INR)")
            ax3.set_ylim(0, 22.5)
            ax3_r = ax3.twinx()
            lp = ax3_r.plot(x3, poa_vals, "D-", color="#984ea3", lw=2.3, ms=7, label="Price of Anarchy (W_SO / W_UE)")
            ax3_r.set_ylabel("Price of Anarchy (PoA)", color="#984ea3", fontweight="bold")
            ax3_r.tick_params(axis="y", labelcolor="#984ea3")
            ax3_r.set_ylim(1.0, 1.42)
            ax3.legend([bu, bs, lp[0]], ["Wardrop UE Welfare", "Social Optimum Welfare", "Price of Anarchy"], loc="upper left", fontsize=8)
            ax3.set_title("(C) Congestion Load Sweep: Welfare & Price of Anarchy", fontweight="bold")
            ax3.grid(True, linestyle=":", alpha=0.6)

            # (D) Mesa ABM Policy Comparison (5 seeds x 30 days)
            ax4 = axes[1, 1]
            sc_keys = ["Baseline", "HerdingApp", "StatusQuo", "StandardFW", "Intervention", "SocialOptimum"]
            sc_lbls = ["Cobweb\nBaseline", "Herding\nApp", "Status\nQuo", "Standard\nFW", "Wardrop\nUE", "Social\nOptimum"]
            m_prof = [mesa[k]["profit_mean"] for k in sc_keys]
            m_prof_std = [mesa[k]["profit_std"] for k in sc_keys]
            m_pdi = [mesa[k]["pdi_mean"] for k in sc_keys]
            x4 = np.arange(len(sc_keys))
            w4 = 0.42
            colors4 = ["#e41a1c", "#ff7f00", "#999999", "#a65628", "#377eb8", "#4daf4a"]
            bars4 = ax4.bar(x4, m_prof, w4, yerr=m_prof_std, capsize=4, color=colors4, alpha=0.88, edgecolor="black", lw=0.7)
            ax4.set_xticks(x4)
            ax4.set_xticklabels(sc_lbls, fontsize=8.5, fontweight="bold")
            ax4.set_ylabel("Mean Daily Farmer Profit (INR / day)", fontweight="bold")
            ax4.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
            ax4.set_ylim(0, 46000)
            ax4_r = ax4.twinx()
            p_line = ax4_r.plot(x4, m_pdi, "ko--", lw=1.8, ms=6, label="Mean PDI (CV)")
            ax4_r.set_ylabel("Price Dispersion Index (PDI)", fontweight="bold")
            ax4_r.set_ylim(0, 0.85)
            for idx, rect in enumerate(bars4):
                h = rect.get_height()
                if h >= 13000:
                    ax4.text(rect.get_x() + rect.get_width() / 2, h * 0.45, f"{h:,.0f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
                else:
                    ax4.text(rect.get_x() + rect.get_width() / 2, h + m_prof_std[idx] + 650, f"{h:,.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            ax4.legend(p_line, ["Mean PDI (RHS)"], loc="upper left", fontsize=8.5)
            ax4.set_title("(D) Mesa ABM Policy Comparison (1,000 Farmers, 5 Seeds × 30d)", fontweight="bold")
            ax4.grid(True, linestyle=":", alpha=0.6)

            plt.suptitle(
                "Phase 6B Evaluation: Closed-Loop Coupling, Equilibrium vs. Herding & Price of Anarchy",
                fontsize=14,
                fontweight="bold",
                y=0.98,
            )
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved Figure 09 to: {save_png_path}")

    @staticmethod
    def plot_misspecification_trajectories(
        phase6b_json_path: str,
        save_png_path: str,
    ):
        """Figure 10: Live Multi-Seed Mesa Trajectories Under Oracle vs Severe Misspecification."""
        data = _load_json(phase6b_json_path)
        exp4 = data["experiment_4_non_circular_misspecification"]

        regional_mandis = {
            "Market A (Premium)": {"baseline_price": 25000.0, "current_price": 25000.0, "capacity": 1000.0, "distance_km": 120.0, "arriving_volume": 0.0, "downside_risk": 0.0},
            "Market B (Standard)": {"baseline_price": 15000.0, "current_price": 15000.0, "capacity": 700.0, "distance_km": 40.0, "arriving_volume": 0.0, "downside_risk": 0.0},
            "Market C (Low)": {"baseline_price": 10000.0, "current_price": 10000.0, "capacity": 500.0, "distance_km": 10.0, "arriving_volume": 0.0, "downside_risk": 0.0},
        }
        catchment = {"Market A (Premium)": 0.10, "Market B (Standard)": 0.25, "Market C (Low)": 0.65}
        severe_cfg = {
            "capacity_shock_std": 0.25,
            "elasticity_mandi_std": 0.20,
            "elasticity_daily_std": 0.10,
            "price_shock_std": 0.15,
            "price_obs_noise_std": 0.12,
            "spoilage_noise_std": 0.0004,
        }
        scenarios = ["StatusQuo", "HerdingApp", "Intervention", "SocialOptimum"]
        seeds = [42, 43, 44, 45, 46]
        days = 30

        def _collect(misspec):
            out = {}
            for sc in scenarios:
                pdi_mat = np.zeros((len(seeds), days))
                prof_mat = np.zeros((len(seeds), days))
                for s_idx, sd in enumerate(seeds):
                    m = APMCMesaModel(
                        num_agents=1000,
                        scenario=sc,
                        state="Maharashtra",
                        compliance_rate=1.0,
                        seed=sd,
                        mandi_configs=regional_mandis,
                        catchment_weights=catchment,
                        misspecification=misspec,
                        fw_max_iter=200,
                    )
                    for _ in range(days):
                        m.step()
                    df = m.datacollector.get_model_vars_dataframe()
                    pdi_mat[s_idx] = df["Price_Dispersion_Index"].to_numpy()
                    prof_mat[s_idx] = df["Avg_Farmer_Profit"].to_numpy()
                out[sc] = {
                    "pdi_mean": pdi_mat.mean(axis=0),
                    "pdi_std": pdi_mat.std(axis=0),
                    "prof_mean": prof_mat.mean(axis=0),
                    "prof_std": prof_mat.std(axis=0),
                }
            return out

        oracle_traj = _collect(None)
        severe_traj = _collect(severe_cfg)
        t_days = np.arange(1, days + 1)

        style_map = {
            "StatusQuo": ("StatusQuo (100% Local)", "#7f7f7f", "--"),
            "HerdingApp": ("HerdingApp (Greedy Chaser)", "#e41a1c", "-."),
            "Intervention": ("Intervention (Wardrop UE)", "#377eb8", "-"),
            "SocialOptimum": ("SocialOptimum (Centralized)", "#2ca02c", ":"),
        }

        with _style_ctx():
            fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300)

            # (A) Oracle PDI
            ax1 = axes[0, 0]
            for sc in scenarios:
                lbl, col, ls = style_map[sc]
                mu, sd = oracle_traj[sc]["pdi_mean"], oracle_traj[sc]["pdi_std"]
                ax1.plot(t_days, mu, ls=ls, color=col, lw=2.3, label=lbl)
                ax1.fill_between(t_days, mu - sd, mu + sd, color=col, alpha=0.14)
            ax1.set_title("(A) Oracle (Zero Mismatch): Daily PDI Trajectories", fontweight="bold")
            ax1.set_xlabel("Simulation Day")
            ax1.set_ylabel("Price Dispersion Index (PDI)")
            ax1.set_ylim(0, 0.85)
            ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.57), fontsize=8.5, framealpha=0.95)
            ax1.grid(True, linestyle=":", alpha=0.6)

            # (B) Severe Misspecification PDI
            ax2 = axes[0, 1]
            for sc in scenarios:
                lbl, col, ls = style_map[sc]
                mu, sd = severe_traj[sc]["pdi_mean"], severe_traj[sc]["pdi_std"]
                ax2.plot(t_days, mu, ls=ls, color=col, lw=2.3, label=lbl)
                ax2.fill_between(t_days, np.maximum(0, mu - sd), mu + sd, color=col, alpha=0.14)
            ax2.set_title("(B) Severe Misspecification: Daily PDI Trajectories (±1σ)", fontweight="bold")
            ax2.set_xlabel("Simulation Day")
            ax2.set_ylabel("Price Dispersion Index (PDI)")
            ax2.set_ylim(0, 0.85)
            ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
            ax2.grid(True, linestyle=":", alpha=0.6)

            # (C) Severe Misspecification Daily Profit
            ax3 = axes[1, 0]
            for sc in scenarios:
                lbl, col, ls = style_map[sc]
                mu, sd = severe_traj[sc]["prof_mean"], severe_traj[sc]["prof_std"]
                ax3.plot(t_days, mu, ls=ls, color=col, lw=2.3, label=lbl)
                ax3.fill_between(t_days, mu - sd, mu + sd, color=col, alpha=0.14)
            ax3.set_title("(C) Severe Misspecification: Daily Farmer Net Profit (±1σ)", fontweight="bold")
            ax3.set_xlabel("Simulation Day")
            ax3.set_ylabel("Mean Daily Farmer Profit (INR / day)")
            ax3.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
            ax3.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
            ax3.grid(True, linestyle=":", alpha=0.6)

            # (D) Robustness Degradation Summary across 4 Regimes
            ax4 = axes[1, 1]
            reg_keys = ["Oracle (Zero Mismatch)", "Low Misspecification", "Moderate Misspecification", "Severe Misspecification"]
            reg_lbls = ["Oracle\n(0% Noise)", "Low\n(±8% Cap)", "Moderate\n(±15% Cap)", "Severe\n(±25% Cap)"]
            gain_sq = [exp4[r]["ue_profit_gain_vs_status_quo_pct"] for r in reg_keys]
            drop_pdi = [exp4[r]["ue_pdi_reduction_vs_status_quo_pct"] for r in reg_keys]
            x4 = np.arange(len(reg_keys))
            w4 = 0.34
            bg = ax4.bar(x4 - w4 / 2, gain_sq, w4, label="UE Profit Gain vs StatusQuo (%)", color="#1b9e77", alpha=0.88)
            bd = ax4.bar(x4 + w4 / 2, drop_pdi, w4, label="UE PDI Reduction vs StatusQuo (%)", color="#377eb8", alpha=0.88)
            for rect in list(bg) + list(bd):
                h = rect.get_height()
                ax4.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
            ax4.set_xticks(x4)
            ax4.set_xticklabels(reg_lbls, fontsize=9, fontweight="bold")
            ax4.set_ylabel("Relative Policy Improvement (%)")
            ax4.set_ylim(0, 102)
            ax4.set_title("(D) Wardrop UE Advantage Across Model Misspecification Regimes", fontweight="bold")
            ax4.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
            ax4.grid(True, linestyle=":", alpha=0.6)

            plt.suptitle(
                "Non-Circular Validation: Mismatch-Robust Mesa Trajectories (5 Seeds × 30 Days × 1,000 Farmers)",
                fontsize=14,
                fontweight="bold",
                y=0.98,
            )
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved Figure 10 to: {save_png_path}")

    @staticmethod
    def plot_cartel_collusion_breakdown(
        phase6c_json_path: str,
        save_png_path: str,
    ):
        """Figure 11: Theorem 2 Byzantine Collusion Breakdown Sweep (10% to 60%)."""
        data = _load_json(phase6c_json_path)
        exp2 = data["experiment_2_theorem2_collusion_sweep"]
        ctrl = exp2["controlled_20_mandi_sweep"]
        mh = exp2["real_maharashtra_20_mandi_sweep"]

        pct_c = [r["collusion_pct"] for r in ctrl]
        alpha_c = [r["max_cartel_alpha"] for r in ctrl]
        tpr_c = [r["tpr"] for r in ctrl]
        fpr_c = [r["fpr"] for r in ctrl]
        mape_c = [r["consensus_mape_pct"] for r in ctrl]
        naive_bait = [r["naive_spoofed_share_pct"] for r in ctrl]
        def_bait = [r["defended_spoofed_share_pct"] for r in ctrl]
        naive_mgn = [r["naive_margin_inr"] for r in ctrl]
        def_mgn = [r["defended_margin_inr"] for r in ctrl]

        pct_m = [r["collusion_pct"] for r in mh]
        alpha_m = [r["mean_max_alpha"] for r in mh]
        tpr_m = [r["mean_tpr"] for r in mh]
        mape_m = [r["mean_consensus_mape_pct"] for r in mh]
        def_mgn_m = [r["mean_defended_margin_inr"] for r in mh]

        with _style_ctx():
            fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300)

            # (A) Detection TPR/FPR Phase Transition
            ax1 = axes[0, 0]
            ax1.plot(pct_c, tpr_c, "o-", color="#1b9e77", lw=2.5, ms=7, label="Controlled 20-Mandi TPR")
            ax1.plot(pct_m, tpr_m, "s--", color="#377eb8", lw=2.2, ms=6, label="Real MH 20-Mandi Subgraph TPR")
            ax1.plot(pct_c, fpr_c, "^:", color="#7570b3", lw=2.0, ms=6, label="False Positive Rate (Both Graphs)")
            ax1.axvline(52.5, color="crimson", ls="--", lw=1.8)
            ax1.axvspan(52.5, 62, color="crimson", alpha=0.08, label="Byzantine Breakdown (α_c > 0.50)")
            ax1.set_title("(A) Cartel Detection Phase Transition (Theorem 2: α_c <= 0.50)", fontweight="bold")
            ax1.set_xlabel("Colluding Mandis (%)")
            ax1.set_ylabel("Detection Rate (TPR / FPR)")
            ax1.set_xlim(8, 62)
            ax1.set_ylim(-0.06, 1.12)
            ax1.legend(loc="center left", fontsize=8.5, framealpha=0.95)
            ax1.grid(True, linestyle=":", alpha=0.6)

            # (B) Pass-2 Consensus MAPE vs Corrupted Weight Fraction alpha_c
            ax2 = axes[0, 1]
            ax2.plot(alpha_c, mape_c, "o-", color="#e41a1c", lw=2.4, ms=7, label="Controlled Graph Pass-2 MAPE")
            ax2.plot(alpha_m, mape_m, "s--", color="#ff7f00", lw=2.2, ms=6, label="Real MH Subgraph Pass-2 MAPE")
            ax2.axvline(0.50, color="crimson", ls="--", lw=1.8, label="Theoretical Threshold α_c = 0.50")
            ax2.set_title("(B) Zero-Contamination Consensus up to α_c = 0.50", fontweight="bold")
            ax2.set_xlabel("Max Corrupted Neighbor Weight Fraction (α_c)")
            ax2.set_ylabel("Honest-Node Consensus MAPE (%)")
            ax2.set_ylim(-2, 48)
            ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
            ax2.grid(True, linestyle=":", alpha=0.6)
            ax2.annotate(
                "0.00% Contamination\nfor all α_c <= 0.483",
                xy=(0.48, 0.0),
                xytext=(0.12, 16),
                arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.4),
                fontsize=8.5,
                fontweight="bold",
                color="#0f6b4f",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#e6f5ed", edgecolor="#1b9e77"),
            )

            # (C) Spoofed Bait Volume Capture
            ax3 = axes[1, 0]
            ax3.plot(pct_c, naive_bait, "o--", color="#e41a1c", lw=2.2, ms=6, label="Naive Router (Bait Volume %)")
            ax3.plot(pct_c, def_bait, "s-", color="#377eb8", lw=2.5, ms=6, label="Defended Router (Bait Volume %)")
            ax3.fill_between(pct_c, def_bait, naive_bait, where=(np.array(naive_bait) >= np.array(def_bait)), color="#377eb8", alpha=0.14, label="Bait Volume Diverted")
            ax3.axvline(52.5, color="crimson", ls="--", lw=1.6)
            ax3.set_title("(C) Volume Diverted Away from Cartel Bait Mandis", fontweight="bold")
            ax3.set_xlabel("Colluding Mandis (%)")
            ax3.set_ylabel("Flow Directed to Spoofed Mandis (%)")
            ax3.set_ylim(10, 108)
            ax3.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
            ax3.grid(True, linestyle=":", alpha=0.6)

            # (D) Weighted Farmer Net Margin Protected
            ax4 = axes[1, 1]
            ax4.plot(pct_c, naive_mgn, "o--", color="#e41a1c", lw=2.2, ms=6, label="Naive Router Net Margin (Controlled)")
            ax4.plot(pct_c, def_mgn, "s-", color="#2ca02c", lw=2.5, ms=7, label="Defended Router Net Margin (Controlled)")
            ax4.plot(pct_m, def_mgn_m, "^:", color="#1b9e77", lw=2.0, ms=6, label="Defended Net Margin (Real MH Subgraph)")
            ax4.axvline(52.5, color="crimson", ls="--", lw=1.6)
            ax4.set_title("(D) Farmer Realized Net Margin Protection (INR / tonne)", fontweight="bold")
            ax4.set_xlabel("Colluding Mandis (%)")
            ax4.set_ylabel("Volume-Weighted Net Margin (INR / t)")
            ax4.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
            ax4.set_ylim(11500, 23500)
            ax4.legend(loc="lower left", fontsize=8.5, framealpha=0.95)
            ax4.grid(True, linestyle=":", alpha=0.6)
            ax4.annotate(
                "+INR 7,915/t Shielded\n(25% Collusion)",
                xy=(25, naive_mgn[3]),
                xytext=(16, 15200),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.4),
                fontsize=8.5,
                fontweight="bold",
                color="#145c14",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#e6f5ed", edgecolor="#2ca02c"),
            )

            plt.suptitle(
                "Phase 6C Theorem 2: Adversarial Cartel Breakdown Sweep (10%–60% Collusion)",
                fontsize=14,
                fontweight="bold",
                y=0.98,
            )
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved Figure 11 to: {save_png_path}")

    @staticmethod
    def plot_prospect_rbi_sensitivity_heatmaps(
        phase6c_json_path: str,
        save_png_path: str,
    ):
        """Figure 12: Prospect Theory Stability & RBI/NABCONS Sensitivity Heatmaps."""
        data = _load_json(phase6c_json_path)
        exp3 = data["experiment_3_theorem3_prospect_stability"]
        exp4 = data["experiment_4_rbi_nabcons_sweeps"]

        grid3 = exp3["grid"]
        lambdas = sorted({r["lambda"] for r in grid3})
        qs = sorted({r["precision_q"] for r in grid3})
        comp_mat = np.zeros((len(lambdas), len(qs)))
        pdi_mat = np.zeros((len(lambdas), len(qs)))
        q_star_by_lam = []
        for i, lam in enumerate(lambdas):
            q_star_by_lam.append(next(r["theoretical_q_star"] for r in grid3 if r["lambda"] == lam))
            for j, q in enumerate(qs):
                rec = next(r for r in grid3 if r["lambda"] == lam and r["precision_q"] == q)
                comp_mat[i, j] = rec["terminal_compliance_mean"]
                pdi_mat[i, j] = rec["mean_pdi"]

        poa_grid = exp4["poa_and_tipping_surface"]
        gammas = sorted({r["gamma"] for r in poa_grid})
        deltas = sorted({r["delta"] for r in poa_grid})
        poa_mat = np.zeros((len(gammas), len(deltas)))
        dstar_mat = np.zeros((len(gammas), len(deltas)))
        for i, g in enumerate(gammas):
            for j, d in enumerate(deltas):
                rec = next(r for r in poa_grid if r["gamma"] == g and r["delta"] == d)
                poa_mat[i, j] = rec["poa"]
                dstar_mat[i, j] = rec["diesel_tipping_point_d_star"]

        mesa_dom = exp4["mesa_policy_dominance"]

        with _style_ctx():
            fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300)

            # (A) Terminal Compliance Heatmap + Theoretical q*(lambda)
            ax1 = axes[0, 0]
            im1 = ax1.imshow(comp_mat, aspect="auto", origin="lower", cmap="YlGnBu", vmin=0.0, vmax=1.0)
            ax1.set_xticks(range(len(qs)))
            ax1.set_xticklabels([f"{q:.2f}" for q in qs], fontweight="bold")
            ax1.set_yticks(range(len(lambdas)))
            ax1.set_yticklabels([f"{l:.2f}" for l in lambdas], fontweight="bold")
            ax1.set_xlabel("Forecast Precision (q)")
            ax1.set_ylabel("Prospect Loss Aversion (λ)")
            ax1.set_title("(A) Terminal Compliance Heatmap & Phase Boundary q*(λ)", fontweight="bold")
            for i in range(len(lambdas)):
                for j in range(len(qs)):
                    val = comp_mat[i, j]
                    ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color=("white" if val > 0.58 else "black"))
            # Overlay q*(lambda) interpolated onto x-axis index coordinates
            q_arr = np.array(qs)
            q_star_x = np.interp(q_star_by_lam, q_arr, np.arange(len(qs)))
            ax1.plot(q_star_x, np.arange(len(lambdas)), "r--o", lw=2.4, ms=5, label="Theorem 3 Boundary q*(λ)")
            ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)
            fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="Terminal Compliance")

            # (B) Regional Mean PDI Heatmap
            ax2 = axes[0, 1]
            im2 = ax2.imshow(pdi_mat, aspect="auto", origin="lower", cmap="RdYlGn_r", vmin=0.08, vmax=0.82)
            ax2.set_xticks(range(len(qs)))
            ax2.set_xticklabels([f"{q:.2f}" for q in qs], fontweight="bold")
            ax2.set_yticks(range(len(lambdas)))
            ax2.set_yticklabels([f"{l:.2f}" for l in lambdas], fontweight="bold")
            ax2.set_xlabel("Forecast Precision (q)")
            ax2.set_ylabel("Prospect Loss Aversion (λ)")
            ax2.set_title("(B) Macroeconomic Volatility (PDI) Across (λ, q) Regimes", fontweight="bold")
            for i in range(len(lambdas)):
                for j in range(len(qs)):
                    val = pdi_mat[i, j]
                    ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color=("white" if val > 0.60 else "black"))
            ax2.plot(q_star_x, np.arange(len(lambdas)), "k--o", lw=2.2, ms=5, label="Theory q*(λ) (100% Match)")
            ax2.legend(loc="upper left", fontsize=8, framealpha=0.9)
            fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="Mean PDI (CV)")

            # (C) RBI Elasticity x NABCONS Spoilage PoA Heatmap
            ax3 = axes[1, 0]
            im3 = ax3.imshow(poa_mat, aspect="auto", origin="lower", cmap="viridis", vmin=1.15, vmax=1.41)
            ax3.set_xticks(range(len(deltas)))
            ax3.set_xticklabels([f"{d:.4f}" for d in deltas], rotation=20, fontweight="bold", fontsize=8.5)
            ax3.set_yticks(range(len(gammas)))
            ax3.set_yticklabels([f"{g:.3f}" for g in gammas], fontweight="bold")
            ax3.set_xlabel("NABCONS Transit Spoilage Rate δ (/hr)")
            ax3.set_ylabel("RBI Congestion Sensitivity γ")
            ax3.set_title("(C) Price of Anarchy & Diesel Tipping Point D* Surface", fontweight="bold")
            for i in range(len(gammas)):
                for j in range(len(deltas)):
                    ax3.text(
                        j,
                        i,
                        f"{poa_mat[i, j]:.3f}\n({dstar_mat[i, j]:.0f})",
                        ha="center",
                        va="center",
                        fontsize=7,
                        fontweight="bold",
                        color=("white" if poa_mat[i, j] < 1.32 else "black"),
                    )
            fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04, label="Price of Anarchy (Cell: PoA / D*)")

            # (D) Mesa ABM Policy Dominance across (gamma, delta) Regimes
            ax4 = axes[1, 1]
            reg_labels = [f"({r['gamma']:.2f},\n{r['delta']:.4f})" for r in mesa_dom]
            x4 = np.arange(len(mesa_dom))
            w4 = 0.20
            sq_p = [r["scenarios"]["StatusQuo"]["profit_mean"] for r in mesa_dom]
            hd_p = [r["scenarios"]["HerdingApp"]["profit_mean"] for r in mesa_dom]
            ue_p = [r["scenarios"]["Intervention"]["profit_mean"] for r in mesa_dom]
            so_p = [r["scenarios"]["SocialOptimum"]["profit_mean"] for r in mesa_dom]
            ax4.bar(x4 - 1.5 * w4, sq_p, w4, label="StatusQuo", color="#7f7f7f", alpha=0.88)
            ax4.bar(x4 - 0.5 * w4, hd_p, w4, label="HerdingApp", color="#e41a1c", alpha=0.88)
            ax4.bar(x4 + 0.5 * w4, ue_p, w4, label="Wardrop UE (Intervention)", color="#377eb8", alpha=0.92)
            ax4.bar(x4 + 1.5 * w4, so_p, w4, label="SocialOptimum", color="#2ca02c", alpha=0.88)
            ax4.set_xticks(x4)
            ax4.set_xticklabels(reg_labels, fontsize=8.5, fontweight="bold")
            ax4.set_xlabel("Economic Regime (γ, δ/hr)")
            ax4.set_ylabel("Mean Daily Farmer Profit (INR / day)")
            ax4.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
            ax4.set_ylim(0, 52000)
            ax4.set_title("(D) Mesa Policy Dominance Across (γ, δ) Corner Regimes", fontweight="bold")
            ax4.legend(loc="upper right", fontsize=8, framealpha=0.95)
            ax4.grid(True, linestyle=":", alpha=0.6)

            plt.suptitle(
                "Phase 6C Theorem 3: Prospect Theory Stability & RBI/NABCONS Sensitivity Surfaces",
                fontsize=14,
                fontweight="bold",
                y=0.98,
            )
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved Figure 12 to: {save_png_path}")
