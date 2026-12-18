"""figs_infor.py -- Figures 1-6 at 600 dpi (effective >= 300 dpi at print size).

Reads the result CSV files in output/ and writes figures/fig01_capacity.png ...
fig06_costratio.png. Run with a Python environment that has numpy and matplotlib.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
if not os.path.isdir(OUT):
    OUT = os.path.join(HERE, "..", "infor", "output")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

DPI = 600
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
    "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": DPI, "savefig.bbox": "tight", "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "hatch.linewidth": 0.45,
})
C1, C2, C3, C4 = "#1f3b73", "#b03a2e", "#7f8c8d", "#c98a00"
SAVE_KW = dict(dpi=DPI, bbox_inches="tight", pad_inches=0.04)


def rd(name):
    with open(os.path.join(OUT, name), newline="") as f:
        return list(csv.DictReader(f))


def fig1():
    """Figure 1: Stage-I decision."""
    r = [x for x in rd("t1_stage1.csv") if x["Delta_max"] == "150.0"]
    T = [float(x["TST_h"]) for x in r]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax[0].plot(T, [float(x["NV_cost"]) for x in r], "o-", color=C3, ms=3.4,
               lw=1.3, label="newsvendor model (Eq. 11)")
    ax[0].plot(T, [float(x["APP_cost"]) for x in r], "^--", color=C4, ms=3.4,
               lw=1.2, label="append (simulated)")
    ax[0].plot(T, [float(x["BDI_cost"]) for x in r], "s-", color=C1, ms=3.4,
               lw=1.4, label="BDI (simulated)")
    ax[0].axvline(11.5, color="k", ls=":", lw=0.8)
    ax[0].set_xlabel("staffed horizon $T$ (h/day)")
    ax[0].set_ylabel("expected daily cost")
    ax[0].set_title("(a) capacity decision")
    ax[0].legend(fontsize=7.0, frameon=False, loc="upper right")

    ax[1].plot(T, [float(x["APP_Wmax"]) for x in r], "^--", color=C4, ms=3.4,
               lw=1.2, label="append")
    ax[1].plot(T, [float(x["BDI_Wmax"]) for x in r], "s-", color=C1, ms=3.4,
               lw=1.4, label="BDI")
    ax[1].set_xlabel("staffed horizon $T$ (h/day)")
    ax[1].set_ylabel("maximum dynamic wait $W_{max}$ (h)")
    ax[1].set_ylim(0, 6.6)
    ax[1].set_title("(b) waiting is almost $T$-invariant")
    ax[1].legend(fontsize=7.0, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig01_capacity.png"), **SAVE_KW)
    plt.close(fig)


def fig2():
    """Figure 2: policy comparison at the operating point."""
    r = sorted(rd("t2_policies.csv"), key=lambda x: float(x["Wmax_h"]))
    lab = [{"APP": "append", "BDI": "BDI", "IAC": "insert-after-current",
            "IAC-RS": "reseq + insert", "EF": "emergency-first", "FCFS": "FCFS",
            "SPT": "SPT", "LPT": "LPT", "SRPT": "SRPT", "GA": "GA",
            "SBO": "SBO", "BDI-RS": "reseq + BDI"}[x["key"]] for x in r]
    viol = [float(x["viol_pct"]) for x in r]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    ys = np.arange(len(r))
    cols = [C1 if v < 0.5 else C2 for v in viol]
    bars0 = ax[0].barh(ys, [float(x["Wmax_h"]) for x in r], color=cols, height=0.66)
    bars1 = ax[1].barh(ys, [float(x["cost"]) for x in r], color=cols, height=0.66)
    for b, v in zip(bars0, viol):
        if v >= 0.5:
            b.set_hatch("////")
            b.set_edgecolor("white")
            b.set_linewidth(0.0)
    for b, v in zip(bars1, viol):
        if v >= 0.5:
            b.set_hatch("////")
            b.set_edgecolor("white")
            b.set_linewidth(0.0)
    for y, x in zip(ys, r):
        ax[0].text(float(x["Wmax_h"]) + 0.1, y,
                   f"{float(x['Wmax_h']):.2f}", va="center", fontsize=6.3)
        ax[1].text(float(x["cost"]) + 60, y, f"{float(x['cost']):.0f}",
                   va="center", fontsize=6.3)
    ax[0].set_yticks(ys)
    ax[0].set_yticklabels(lab, fontsize=7.0)
    ax[0].set_xlabel("maximum dynamic wait $W_{max}$ (h)")
    ax[1].set_xlabel("total daily cost")
    ax[0].set_xlim(0, 6.8)
    ax[1].set_xlim(0, 5000)
    ax[0].legend(handles=[mpatches.Patch(color=C1, label="satisfies the bound"),
                          mpatches.Patch(facecolor=C2, edgecolor="white",
                                         hatch="////", label="breaches the bound")],
                 fontsize=6.6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig02_policies.png"), **SAVE_KW)
    plt.close(fig)


def fig3():
    """Figure 3: compliance versus responsiveness (bound sweep)."""
    r = rd("t3_bound.csv")
    D = [float(x["Delta_max"]) for x in r]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.plot(D, [float(x["BDI_Wmax_h"]) for x in r], "o-", color=C1, ms=3.6,
            lw=1.5, label="BDI (guaranteed)")
    ax.plot(D, [float(x["IACRS_Wmax_h"]) for x in r], "s--", color=C2, ms=3.2,
            lw=1.1, label="resequence + insert (breaches)")
    ax.plot(D, [float(x["SRPT_Wmax_h"]) for x in r], "d:", color=C4, ms=3.2,
            lw=1.1, label="SRPT (breaches)")
    ax.axhline(5.98, color=C3, ls=":", lw=0.9)
    ax.text(330, 6.12, "append baseline", fontsize=6, color=C3)
    ax.set_xlabel("declared displacement bound $\\Delta_{max}$ (min)")
    ax.set_ylabel("maximum dynamic wait (h)")
    ax.set_ylim(0, 6.6)
    ax.legend(fontsize=6.0, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.25), ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig03_bound.png"), **SAVE_KW)
    plt.close(fig)


def fig4():
    """Figure 4: decomposition of the gap on small instances."""
    g = {x["term"]: float(x["value"]) for x in rd("t5_gap.csv")}
    stab = g["stability premium OPT_constr - OPT_unconstr (min)"]
    mech = g["mechanism gap BDI - OPT_constr (min)"]
    tot = g["total gap BDI - OPT unconstr (min)"]
    fig, ax = plt.subplots(figsize=(3.2, 1.5))
    ax.barh([0], [stab], color=C1, height=0.42)
    ax.barh([0], [mech], left=[stab], color=C2, height=0.42)
    ax.annotate(f"price of the guarantee\n{stab:.0f} min ({100*stab/tot:.0f}%)",
                xy=(stab * 0.45, 0.21), xytext=(stab * 0.45, 0.78),
                ha="center", fontsize=6, color=C1,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C1))
    ax.annotate(f"rule\n{mech:.0f}", xy=(stab + mech * 0.5, 0.21),
                xytext=(stab + mech * 0.5, 0.78), ha="center", fontsize=6,
                color=C2, arrowprops=dict(arrowstyle="-", lw=0.6, color=C2))
    ax.set_yticks([])
    ax.set_ylim(-0.2, 1.15)
    ax.set_xlabel("minutes of maximum dynamic waiting")
    ax.set_xlim(0, tot * 1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig04_gap.png"), **SAVE_KW)
    plt.close(fig)


def fig5():
    """Figure 5: out-of-distribution battery."""
    r = rd("t7_robust.csv")
    lab = [x["scenario"] for x in r][::-1]
    red = [float(x["reduction_pct"]) for x in r][::-1]
    fig, ax = plt.subplots(figsize=(3.9, 3.9))
    ys = np.arange(len(lab))
    ax.barh(ys, red, color=C1, height=0.66)
    ax.set_yticks(ys)
    ax.set_yticklabels([l[:36] for l in lab], fontsize=5.8)
    ax.set_xlabel("reduction of $W_{max}$ versus append (%)")
    ax.set_xlim(0, 72)
    m = float(np.mean(red))
    ax.axvline(m, color=C2, ls="--", lw=0.9)
    ax.text(m + 0.7, len(lab) - 0.4, f"mean {m:.1f}%", fontsize=5.8, color=C2)
    for y, v in zip(ys, red):
        ax.text(v + 0.8, y, f"{v:.0f}", va="center", fontsize=5.2)
    ax.set_ylim(-0.7, len(lab) + 0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig05_robust.png"), **SAVE_KW)
    plt.close(fig)


def fig6():
    """Figure 6: sensitivity to the critical ratio."""
    r = rd("t8_costratio.csv")
    x = [float(a["crit_ratio"]) for a in r]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(x, [float(a["T_grid_h"]) for a in r], "o-", color=C1, ms=4, lw=1.5)
    ax.set_xlabel("critical ratio $c_b/(c_D-c_{OT})$")
    ax.set_ylabel("optimal staffed horizon $T^*$ (h/day)", color=C1)
    ax.tick_params(axis="y", colors=C1)
    ax2 = ax.twinx()
    ax2.plot(x, [float(a["util_BDI_pct"]) for a in r], "s--", color=C2, ms=3.2,
             lw=1.2)
    ax2.set_ylabel("OR utilisation at $T^*$ (%)", color=C2)
    ax2.tick_params(axis="y", colors=C2)
    ax2.spines["right"].set_visible(True)
    ax2.set_ylim(58, 105)
    ax.set_ylim(8.5, 14.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig06_costratio.png"), **SAVE_KW)
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
    print("figures written to", FIG)
