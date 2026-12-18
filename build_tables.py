"""build_tables.py -- emit the booktabs tables of the manuscript."""
import csv
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def rd(name):
    with open(os.path.join(OUT, name), newline="") as f:
        return list(csv.DictReader(f))


def head(cols, spec):
    return ("\\begin{tabular}{%s}\n\\hline\n" % spec
            + " & ".join(cols) + " \\\\\n\\hline\n")


def tbl(caption, label, cols, spec, rows, note=None, size="\\small",
        placement="p"):
    s = ["\\begin{table}[%s]\\setlength{\\tabcolsep}{4pt}" % placement, "\\caption{%s}\\label{%s}" % (caption, label),
         size, head(cols, spec)]
    for r in rows:
        s.append(" & ".join(str(c) for c in r) + " \\\\")
    s.append("\\hline\n\\end{tabular}")
    if note:
        s.append("\\par\\vspace{2pt}{\\footnotesize %s}" % note)
    s.append("\\end{table}")
    return "\n".join(s) + "\n\n"


def esc(x):
    """escape LaTeX specials in plain text cells (never applied to LaTeX)"""
    x = str(x)
    x = re.sub(r"(?<!\\)%", r"\\%", x)
    x = re.sub(r"(?<!\\)&", r"\\&", x)
    x = re.sub(r"(?<!\\)_", r"\\_", x)
    return x


def pv(x):
    x = str(x)
    if "e" in x:
        m, e = x.split("e")
        return "$%s\\times10^{%d}$" % (m, int(e))
    return "$%s$" % x


def f(x, d=2):
    return f"{float(x):.{d}f}"


def main():
    parts = []
    parts.append("% ---------------- Table 5 ----------------")
    rows = []
    for x in rd("t1_stage1.csv"):
        if x["Delta_max"] != "150.0":
            continue
        rows.append([x["TST_h"], f(x["buffer_min"], 0), f(x["NV_cost"], 1),
                     f(x["APP_cost"], 1), f(x["APP_overrun"], 1),
                     f(x["APP_lost"], 1), f(x["BDI_cost"], 1),
                     f(x["BDI_Wmax"], 2), f(x["BDI_prompt"], 1)])
    parts.append(tbl(
        "Stage-I cost against the staffed horizon ($\\Delta_{\\max}=150$ min; "
        "30 weekly replications of 5 days). Costs are normalised units per day "
        "and include the staffing cost of the buffer; overrun and deferral are "
        "minutes per day.",
        "tab:stage1",
        ["$T$", "$b$", "NV", "APP cost", "APP overr.", "APP defer.",
         "BDI cost", "BDI $W_{\\max}$", "BDI prompt"],
        "@{}lrrrrrrrr@{}", rows,
        "The newsvendor column evaluates \\eqref{eq:nv} on the simulated "
        "workload distribution; the remaining columns are simulated."))

    parts.append("% ---------------- Table 6 ----------------")
    rows = []
    for x in rd("t2_policies.csv"):
        rows.append([x["policy"],
                     "%.2f [%.2f, %.2f]" % (float(x["Wmax_h"]), float(x["Wmax_lo"]),
                                            float(x["Wmax_hi"])),
                     f(x["Wtot_h"]), f(x["Delta_h"]), f(x["dmax_min"], 1),
                     f(x["viol_pct"]), f(x["lost_min"], 0), f(x["prompt_pct"], 1),
                     f(x["cost"], 0)])
    parts.append(tbl(
        "Policy comparison at $T=690$ min and $\\Delta_{\\max}=150$ min (mean "
        "over 30 paired weekly replications; 95\\% confidence intervals for "
        "$W_{\\max}$).",
        "tab:policies",
        ["Policy", "$W_{\\max}$ [95\\% CI]", "$\\sum w$",
         "$\\Delta$", "max $|\\Delta_i|$", "outside", "defer.",
         "prompt", "cost"],
        "@{}lrrrrrrrr@{}", rows,
        "$W_{\\max}$, $\\sum w$, $\\Delta$ in hours per day; max "
        "$|\\Delta_i|$ and deferral in minutes per day; cost in normalised "
        "units per day including the buffer. ``Outside'' is the share of "
        "served electives whose realized displacement exceeds "
        "$\\Delta_{\\max}$: rows with a non-zero entry do not satisfy the "
        "guarantee. Prompt is the share of emergencies starting within 60 min.",
        size="\\scriptsize"))

    parts.append("% ---------------- Table 7 ----------------")
    rows = []
    for x in rd("t2_tests.csv"):
        rows.append([x["comparison"], pv(x["p_Wmax"]), f(x["r_Wmax"], 3),
                     pv(x["p_cost"]), f(x["r_cost"], 3)])
    parts.append(tbl(
        "Paired Wilcoxon signed-rank tests on $W_{\\max}$ and on total daily "
        "cost, BDI against each alternative ($n=30$ weekly replications, "
        "two-sided). $r$ is the matched-pairs rank-biserial correlation; "
        "positive values favour BDI.",
        "tab:tests",
        ["Comparison", "$p$ ($W_{\\max}$)", "$r$", "$p$ (cost)", "$r$"],
        "@{}lrrrr@{}", rows))

    parts.append("% ---------------- Table 8 ----------------")
    rows = []
    for x in rd("t3_bound.csv"):
        rows.append([x["Delta_max"], f(x["BDI_Wmax_h"]), f(x["BDI_Wtot_h"]),
                     f(x["BDI_prompt_pct"], 1), f(x["BDI_cost"], 0),
                     f(x["BDI_viol_pct"]), f(x["IACRS_Wmax_h"]),
                     f(x["IACRS_viol_pct"]), f(x["SRPT_Wmax_h"]),
                     f(x["SRPT_viol_pct"])])
    parts.append(tbl(
        "Responsiveness and compliance against the declared tolerance "
        "(30 weekly replications). $W_{\\max}$ in hours, cost in normalised "
        "units per day, breach rates in per cent of served electives.",
        "tab:bound",
        ["$\\Delta_{\\max}$", "BDI $W_{\\max}$", "BDI prompt", "BDI cost",
         "BDI breach", "I+R $W_{\\max}$", "I+R breach", "SRPT $W_{\\max}$",
         "SRPT breach"],
        "@{}rrrrrrrrrr@{}", rows,
        "$\\Delta_{\\max}$ in minutes, $W_{\\max}$ in hours, cost in "
        "normalised units per day, breach rate in \\% of served electives. "
        "I+R is resequence + insert-after-current, the natural implementation of "
        "a planned-sequence bound. Only BDI has a zero breach rate at every "
        "tolerance; the unguaranteed rules have a waiting time that does not "
        "respond to the tolerance and a breach rate that does.",
        size="\\scriptsize"))

    parts.append("% ---------------- Table 9 ----------------")
    rows = []
    for x in rd("t4_split.csv"):
        rows.append([f(x["Delta_max"], 0), f(x["plan_fraction"], 2),
                     f(x["Wmax_h"]), f(x["Wtot_h"]), f(x["Delta_h"]),
                     f(x["cost"], 0), f(x["viol_pct"])])
    parts.append(tbl(
        "Splitting the displacement budget between planned replanning and "
        "insertion (30 weekly replications).",
        "tab:split",
        ["$\\Delta_{\\max}$", "plan share", "$W_{\\max}$", "$\\sum w$",
         "$\\Delta$", "cost", "breach"],
        "@{}rrrrrrr@{}", rows,
        "$\\Delta_{\\max}$ in minutes, $W_{\\max}$ and $\\sum w$ in hours, "
        "$\\Delta$ in hours per day, breach in \\% of served electives."))

    parts.append("% ---------------- Table 10 ----------------")
    g = {x["term"]: x["value"] for x in rd("t5_gap.csv")}
    rows = [
        ["Instances", g["n instances"]],
        ["Mean $W_{\\max}$, unconstrained optimum (min)",
         g["mean OPT unconstrained (min)"]],
        ["Mean $W_{\\max}$, constrained optimum (min)",
         g["mean OPT constrained (min)"]],
        ["Mean $W_{\\max}$, BDI (min)", g["mean BDI (min)"]],
        ["Total gap, BDI $-$ unconstrained optimum (min)",
         g["total gap BDI - OPT unconstr (min)"]],
        ["Stability premium, constrained $-$ unconstrained (min)",
         "%s (84.1\\%%)" % g["stability premium OPT_constr - OPT_unconstr (min)"]],
        ["Rule shortfall, BDI $-$ constrained (min)",
         "%s (15.9\\%%)" % g["mechanism gap BDI - OPT_constr (min)"]],
        ["Instances where BDI attains the constrained optimum (\\%)",
         g["share instances BDI = OPT_constr (%)"]],
        ["Insert+replan minus constrained optimum (min)",
         g["mean gap of IAC-RS vs OPT_constr (min)"]],
        ["SRPT minus constrained optimum (min)",
         g["mean gap of SRPT vs OPT_constr (min)"]],
    ]
    parts.append(tbl(
        "Decomposition of the optimality gap on 240 small single-room instances "
        "(4--6 electives plus 2--3 emergencies).",
        "tab:gap", ["Quantity", "Value"], "@{}lr@{}", rows,
        "Negative entries indicate policies that appear better than the "
        "constrained optimum because they breach the bound or because the "
        "24-hour benchmark horizon makes deferral irrelevant."))

    parts.append("% ---------------- Table 11 ----------------")
    med = rd("t6_medium.csv")
    rows = []
    for m in ("10", "12", "15"):
        sub = [x for x in med if x["m"] == m]
        prov = [x for x in sub if x["proven"] == "True"]
        gaps = [float(x["BDI"]) - float(x["OPT_constr"]) for x in prov]
        rel = [100 * gp / float(x["OPT_constr"]) for gp, x in zip(gaps, prov)]
        rows.append([m, len(sub), len(prov),
                     f(f"{sum(gaps)/len(gaps):.1f}", 1) if gaps else "---",
                     f(f"{statistics.median(gaps):.1f}", 1) if gaps else "---",
                     "%.1f--%.1f" % (min(rel), max(rel)) if rel else "---"])
    parts.append(tbl(
        "Medium-scale exact benchmark: one room, 10--15 electives plus three "
        "emergencies, 30-second solver limit per instance.",
        "tab:medium",
        ["Electives", "Inst.", "Proven", "Mean gap", "Med. gap",
         "Rel. gap (\\%)"],
        "@{}rrrrrr@{}", rows,
        "The gap is BDI minus the constrained optimum; it is reported only for "
        "instances in which optimality was proven. At 15 electives the solver "
        "reaches the limit without a proof in three of four instances."))

    parts.append("% ---------------- Table 12 ----------------")
    rows = []
    for x in rd("t7_robust.csv"):
        rows.append([esc(x["scenario"]), f(x["Wmax_APP_h"]), f(x["Wmax_BDI_h"]),
                     f(x["reduction_pct"], 1), f(x["Wtot_BDI_h"]),
                     f(x["saving_pct"], 1), f(x["viol_BDI_pct"])])
    parts.append(tbl(
        "Out-of-distribution battery: 25 scenarios, each with 30 paired weekly "
        "replications (150 days).",
        "tab:robust",
        ["Scenario", "APP $W_{\\max}$", "BDI $W_{\\max}$",
         "reduction", "BDI $\\sum w$", "saving", "breach"],
        "@{}p{5.4cm}rrrrrr@{}", rows,
        "The first row is the nominal setting; the next three vary the "
        "duration law, the next three the arrival profile, the next three "
        "seasonality and specialty composition, the next five scale, four the "
        "demand intensity and six the cost weights. BDI never breaches the "
        "bound.", size="\\scriptsize"))

    parts.append("% ---------------- Table 13 ----------------")
    rows = []
    for x in rd("t8_costratio.csv"):
        rows.append([f(x["crit_ratio"], 3), f(x["T_cont_h"]), f(x["T_grid_h"], 1),
                     f(x["util_BDI_pct"], 1), f(x["Wmax_APP_h"]),
                     f(x["Wmax_BDI_h"]), f(x["reduction_pct"], 1),
                     f(x["cost_APP"], 0), f(x["cost_BDI"], 0)])
    parts.append(tbl(
        "Sensitivity to the critical ratio $\\rho=c_b/(c_D-c_{OT})$. The "
        "ratio determines the recommended horizon and utilisation but not the "
        "value of bounded insertion; the reduction is measured against the "
        "append policy at the same horizon.",
        "tab:costratio",
        ["$\\rho$", "$T^{*}_{c}$", "$T$ grid", "util.", "APP $W_{\\max}$",
         "BDI $W_{\\max}$", "reduct.", "APP cost", "BDI cost"],
        "@{}rrrrrrrrr@{}", rows,
        "$T$ in hours per day, utilisation in \\% of staffed time, "
        "$W_{\\max}$ in hours, cost in normalised units per day. $T^{*}_{c}$ "
        "is the continuous optimum of \\eqref{eq:fractile}; $T$ grid is the "
        "0.5-hour decision grid used in the simulation.", size="\\small"))

    parts.append("% ---------------- Table 14 ----------------")
    rows2 = []
    for x in rd("t9_threshold.csv"):
        rows2.append([f(x["ratio_cDel_cw"], 2), f(x["cost_APP"], 0),
                      f(x["cost_BDI"], 0), f(x["saving_vs_APP_pct"], 1)])
    parts.append(tbl(
        "Price of displacement: the ratio of the displacement cost to the "
        "waiting cost determines whether the guarantee pays for itself.",
        "tab:threshold",
        ["$c_\\Delta/c_w$", "append cost", "BDI cost", "saving (\\%)"],
        "@{}rrrr@{}", rows2,
        "At the nominal weights the ratio is 0.25. Above 1.0 the guarantee "
        "costs more than it saves, which is a statement about the hospital's "
        "cost structure rather than about the rule.", size="\\small"))

    parts.append("% ---------------- Table 14 ----------------")
    rows = []
    for x in rd("t12_displacement.csv"):
        rows.append([{"BDI": "BDI", "IAC": "Insert-after-current"}[x["policy"]],
                     x["n"], f(x["mean_h"]), f(x["p50"], 0), f(x["p95"], 1),
                     f(x["p99"], 1), f(x["max"], 1), f(x["within_pct"], 1)])
    parts.append(tbl(
        "Realized end-of-day displacement of served electives over 150 "
        "simulated days.",
        "tab:displacement",
        ["Policy", "Cases", "Mean (h)", "Median", "P95", "P99", "Max",
         "within bound (\\%)"],
        "@{}lrrrrrrr@{}", rows,
        "Minutes for all columns except the mean. The bound is 150 min."))

    parts.append("% ---------------- Table 15 ----------------")
    v = json.load(open(os.path.join(OUT, "t13_validation.json")))
    rows = [
        ["Emergency arrival counts (chi-square)", "Poisson(2.2)",
         "%.2f" % v["chi2"], "%.3f" % v["p_chi"], "---"],
        ["Emergency durations (KS, tail above the 10-min floor)", "Exp(120)",
         "%.3f" % v["ks_emg"], "%.3f" % v["p_ks_emg"], "---"],
        ["Elective durations (KS, uncensored law)", "LogNormal(90, 0.55)",
         "%.3f" % v["ks_elec"], "$<0.001$", "mean %.1f, CV %.2f"
         % (v["elec_mean"], v["elec_cv"])],
        ["Mean daily dynamic load (min)", "%.1f" % v["target_load"],
         "%.1f" % v["mean_load"], "---",
         "[%.1f, %.1f]" % tuple(v["ci_mean"])],
        ["87.5th percentile of daily load (min)", "---",
         "%.1f" % v["p875"], "---", "[%.1f, %.1f]" % tuple(v["ci_p875"])],
    ]
    parts.append(tbl(
        "Generator validation on 1,200 simulated days (bootstrap intervals "
        "from 2,000 resamples).",
        "tab:validation",
        ["Check", "Target", "Statistic", "$p$", "95\\% interval / realized"],
        "@{}p{6.2cm}rrrl@{}", rows,
        "The elective-duration law is rejected because each room is booked to "
        "exactly 100\\% of capacity and the last case is censored; Section~6.10 "
        "discusses the consequence.", size="\\scriptsize"))

    parts.append("% ---------------- Table 17 ----------------")
    rows = []
    for x in rd("t17_slack.csv"):
        rows.append([x["panel"], x["setting"], f(x["idle_min"], 0),
                     f(x["mean_admitted_min"], 1), f(x["max_admitted_min"], 1),
                     f(x["cap_min"], 0),
                     "---" if x["share_over_cap_pct"] == "" else
                     f(x["share_over_cap_pct"], 2)])
    parts.append(tbl(
        "Does the $\\Delta_{\\max}$ cap survive idle time? $A$ is the emergency "
        "operating time served ahead of a room's elective queue, in minutes; the "
        "cap column is $\\Delta_{\\max}+\\sigma$.",
        "tab:slack",
        ["Panel", "Setting", "Idle $\\sigma$", "mean $A$", "max $A$", "cap",
         "over cap (\\%)"],
        "@{}p{0.9cm}p{6.4cm}rrrrr@{}", rows,
        "Panel A: the elective day is booked to a fraction of capacity, so the "
        "idle time follows the list (600 room-days per setting). Panel B: the "
        "list is released after the room opens, so the idle time precedes it "
        "(300 room-days per setting); arrivals remain uniform over the day. "
        "Panel C: constructed single-room instances, one case each, to show the "
        "mechanism; \"---\" marks the constructed rows, where a breach count is "
        "not defined.", size="\\scriptsize"))

    with open(os.path.join(HERE, "tables.tex"), "w", encoding="utf8") as fh:
        fh.write("\n".join(parts))
    print("tables.tex written")


if __name__ == "__main__":
    main()
