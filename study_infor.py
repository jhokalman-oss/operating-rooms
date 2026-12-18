"""
study_infor.py -- all tables of the INFOR manuscript.

Run:  python study_infor.py
Writes CSVs to ./output.
"""
from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
from scipy import stats

from model import (P, baseline, evaluate, load_sample, newsvendor_cost,
                   tst_newsvendor, milp_min_wmax, gen_day)
from model_infor import (P2, gen_day2, run_any, POLICIES, milp_soft)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

NSEED, DAYS = 30, 5
P0 = P2(T=690.0, Delta=150.0)

LABEL = {"APP": "Append (no insertion)",
         "IAC": "Insert-after-current",
         "IAC-RS": "Resequence + insert-after-current",
         "BDI": "BDI (proposed)",
         "BDI-RS": "Resequence + BDI",
         "EF": "Emergency-first",
         "FCFS": "FCFS", "SPT": "SPT", "LPT": "LPT",
         "SRPT": "SRPT insertion",
         "GA": "Genetic algorithm",
         "SBO": "Simulation-based optimisation"}


def w(path, rows):
    if not rows:
        return
    with open(os.path.join(OUT, path), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("   wrote", path, len(rows))


def ci(x, conf=0.95):
    x = np.asarray(x, float)
    n = x.size
    m, sd = float(x.mean()), float(x.std(ddof=1)) if n > 1 else 0.0
    t = stats.t.ppf((1 + conf) / 2, n - 1) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    return m, sd, m - t * se, m + t * se


def wilcoxon(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    d = d[np.abs(d) > 1e-12]
    if d.size < 2:
        return float("nan"), float("nan")
    try:
        _, pv = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    except ValueError:
        pv = float("nan")
    rk = stats.rankdata(np.abs(d))
    r = (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()
    return float(pv), float(r)


# --------------------------------------------------------------------------- #
def days_for(p: P2, nseed=NSEED, days=DAYS, key=1000):
    out = []
    for s in range(nseed):
        rng = np.random.default_rng(key + s)
        for d in range(days):
            out.append(gen_day2(rng, p, weekday=d))
    return out


def weekly(name, p: P2, daylist=None, nseed=NSEED, days=DAYS, key=1000):
    if daylist is None:
        daylist = days_for(p, nseed, days, key)
    out = []
    per = nseed * days
    for s in range(nseed):
        agg = []
        for d in range(days):
            day = daylist[s * days + d]
            b = baseline(day["el"], p)
            agg.append(evaluate(run_any(name, day, p, seed=s * 100 + d), p, b["start"]))
        out.append({k: float(np.mean([a[k] for a in agg])) for k in agg[0]})
    return out


def collect(names, p: P2, daylist=None):
    dl = daylist if daylist is not None else days_for(p)
    return {n: weekly(n, p, dl) for n in names}


# --------------------------------------------------------------------------- #
def t_stage1():
    E = load_sample(P0)
    tg = list(range(510, 871, 30))
    nv = newsvendor_cost([t - P0.C for t in tg], E, P0)
    rows = []
    for D in (150.0, 240.0):
        for T in tg:
            p = P2(T=float(T), Delta=D)
            r = {"TST_h": T / 60, "TST_min": T, "buffer_min": p.b,
                 "Delta_max": D,
                 "NV_cost": round(float(nv[tg.index(T)]), 1)}
            for nm in ("APP", "BDI"):
                wk = weekly(nm, p, nseed=50)
                r[f"{nm}_cost"] = round(float(np.mean([x["cost_full"] for x in wk])), 1)
                r[f"{nm}_Wtot"] = round(float(np.mean([x["Wtot"] for x in wk])) / 60, 2)
                r[f"{nm}_Wmax"] = round(float(np.mean([x["Wmax"] for x in wk])) / 60, 2)
                r[f"{nm}_overrun"] = round(float(np.mean([x["overrun"] for x in wk])), 1)
                r[f"{nm}_lost"] = round(float(np.mean([x["lost"] for x in wk])), 1)
                r[f"{nm}_prompt"] = round(float(np.mean([x["prompt"] for x in wk])), 1)
            rows.append(r)
    w("t1_stage1.csv", rows)
    Tnv = float(tst_newsvendor(P0, E, True))
    out = {"T_newsvendor_h": round(Tnv / 60, 2)}
    for D in (150.0, 240.0):
        rr = [r for r in rows if r["Delta_max"] == D]
        for nm in ("APP", "BDI"):
            b = min(rr, key=lambda r: r[f"{nm}_cost"])
            out[f"Topt_{nm}_D{int(D)}h"] = b["TST_h"]
            out[f"cost_{nm}_D{int(D)}"] = b[f"{nm}_cost"]
            base = [r for r in rr if r["TST_h"] == 11.5][0]
            out[f"regret_{nm}_D{int(D)}_pct"] = round(
                100 * (base[f"{nm}_cost"] / b[f"{nm}_cost"] - 1), 2)
    print("   ", out)
    return out


def t_policies():
    dl = days_for(P0)
    res = collect(POLICIES, P0, dl)
    rows, tests = [], []
    for nm in POLICIES:
        r = res[nm]
        m, sd, lo, hi = ci([x["Wmax"] for x in r])
        viol = 100 * float(np.mean([x["nviol"] / max(1e-9, x["n_served"]) for x in r]))
        rows.append({"policy": LABEL[nm], "key": nm,
                     "Wmax_h": round(m / 60, 2), "Wmax_lo": round(lo / 60, 2),
                     "Wmax_hi": round(hi / 60, 2),
                     "Wtot_h": round(float(np.mean([x["Wtot"] for x in r])) / 60, 2),
                     "Delta_h": round(float(np.mean([x["Delta"] for x in r])) / 60, 2),
                     "dmax_min": round(float(np.mean([x["dmax"] for x in r])), 1),
                     "viol_pct": round(viol, 2),
                     "lost_min": round(float(np.mean([x["lost"] for x in r])), 1),
                     "prompt_pct": round(float(np.mean([x["prompt"] for x in r])), 1),
                     "cost": round(float(np.mean([x["cost_full"] for x in r])), 1)})
        if nm != "BDI":
            pv, rr_ = wilcoxon([x["Wmax"] for x in res["BDI"]], [x["Wmax"] for x in r])
            pc, rc = wilcoxon([x["cost_full"] for x in res["BDI"]],
                              [x["cost_full"] for x in r])
            tests.append({"comparison": f"BDI vs {LABEL[nm]}",
                          "p_Wmax": f"{pv:.2e}" if pv == pv else "n/a",
                          "r_Wmax": round(rr_, 3) if rr_ == rr_ else "n/a",
                          "p_cost": f"{pc:.2e}" if pc == pc else "n/a",
                          "r_cost": round(rc, 3) if rc == rc else "n/a"})
    w("t2_policies.csv", rows)
    w("t2_tests.csv", tests)
    return rows


def t_runtime():
    """Per-day wall-clock cost of each policy (ms), single core."""
    reps = 30
    days = [gen_day2(np.random.default_rng(500 + i), P0, weekday=i % 5)
            for i in range(reps)]
    rows = []
    for nm in POLICIES:
        ts = []
        for d in days:
            t0 = time.perf_counter()
            run_any(nm, d, P0, seed=7)
            ts.append((time.perf_counter() - t0) * 1000)
        rows.append({"policy": LABEL[nm], "key": nm,
                     "mean_ms": round(float(np.mean(ts)), 2),
                     "max_ms": round(float(np.max(ts)), 1)})
    w("t_runtime.csv", rows)
    return rows


def t_bound():
    rows = []
    for D in (60, 90, 120, 150, 180, 210, 240, 300, 360, 450, 600):
        p = P2(T=P0.T, Delta=float(D))
        acc = {nm: weekly(nm, p) for nm in ("BDI", "IAC-RS", "APP", "SRPT")}
        g = lambda nm, k: float(np.mean([x[k] for x in acc[nm]]))
        rows.append({"Delta_max": D,
                     "BDI_Wmax_h": round(g("BDI", "Wmax") / 60, 2),
                     "BDI_Wtot_h": round(g("BDI", "Wtot") / 60, 2),
                     "BDI_prompt_pct": round(g("BDI", "prompt"), 1),
                     "BDI_cost": round(g("BDI", "cost_full"), 1),
                     "BDI_dmax": round(g("BDI", "dmax"), 1),
                     "BDI_viol_pct": round(100 * g("BDI", "nviol")
                                           / max(1e-9, g("BDI", "n_served")), 2),
                     "IACRS_Wmax_h": round(g("IAC-RS", "Wmax") / 60, 2),
                     "IACRS_cost": round(g("IAC-RS", "cost_full"), 1),
                     "IACRS_viol_pct": round(100 * g("IAC-RS", "nviol")
                                             / max(1e-9, g("IAC-RS", "n_served")), 2),
                     "SRPT_Wmax_h": round(g("SRPT", "Wmax") / 60, 2),
                     "SRPT_viol_pct": round(100 * g("SRPT", "nviol")
                                            / max(1e-9, g("SRPT", "n_served")), 2),
                     "APP_Wmax_h": round(g("APP", "Wmax") / 60, 2)})
    w("t3_bound.csv", rows)
    return rows


def t_split():
    rows = []
    for D in (150.0, 240.0):
        for frac in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
            p = P2(T=P0.T, Delta=D, Delta_plan=(frac * D) if frac > 0 else None)
            wk = weekly("BDI-RS" if frac > 0 else "BDI", p)
            v = {k: float(np.mean([x[k] for x in wk]))
                 for k in ("Wmax", "Wtot", "cost_full", "Delta", "nviol", "n_served")}
            rows.append({"Delta_max": D, "plan_fraction": frac,
                         "Wmax_h": round(v["Wmax"] / 60, 2),
                         "Wtot_h": round(v["Wtot"] / 60, 2),
                         "Delta_h": round(v["Delta"] / 60, 2),
                         "cost": round(v["cost_full"], 1),
                         "viol_pct": round(100 * v["nviol"] / max(1e-9, v["n_served"]), 2)})
    w("t4_split.csv", rows)
    return rows


def small_day(rng, m, n_emg, p):
    el = [{"id": f"e{i}", "or": 0, "ready": 0.0,
           "dur": max(20.0, float(rng.normal(90, 30))), "emg": False} for i in range(m)]
    dy = [{"id": f"r{i}", "or": None, "ready": float(rng.uniform(30, 300)),
           "dur": max(20.0, float(rng.exponential(120))), "emg": True}
          for i in range(n_emg)]
    return {"el": el, "dy": dy}


def t_gap(n_inst=240, m_lo=5, m_hi=7, tag="t5_gap", tlim=20.0):
    rows = []
    rng = np.random.default_rng(2024)
    for _ in range(n_inst):
        m = int(rng.integers(m_lo, m_hi + 1))
        n_emg = int(rng.integers(2, 4))
        p = P2(K=1, T=1440.0, Delta=P0.Delta)
        day = small_day(rng, m, n_emg, p)
        b = baseline(day["el"], p)
        wu, _ = milp_min_wmax(day["el"] + day["dy"], time_limit=tlim)
        wc, _ = milp_min_wmax(day["el"] + day["dy"], base_start=b["start"],
                              order=b["order"], Delta=p.Delta, T=p.T, q=p.q,
                              time_limit=tlim)
        if wu is None or wc is None:
            continue
        v = {}
        for nm in ("BDI", "IAC-RS", "SRPT", "SBO"):
            v[nm] = evaluate(run_any(nm, day, p, seed=3), p, b["start"])
        rows.append({"m": m, "n_emg": n_emg, "OPT_unconstr": round(wu, 2),
                     "OPT_constr": round(wc, 2),
                     **{f"{k}_Wmax": round(x["Wmax"], 1) for k, x in v.items()},
                     **{f"{k}_viol": x["nviol"] for k, x in v.items()}})
    w(f"{tag}_raw.csv", rows)
    U = np.array([r["OPT_unconstr"] for r in rows])
    C = np.array([r["OPT_constr"] for r in rows])
    B = np.array([r["BDI_Wmax"] for r in rows])
    I = np.array([r["IAC-RS_Wmax"] for r in rows])
    S = np.array([r["SRPT_Wmax"] for r in rows])
    mech = B - C
    tot = B - U
    summ = [{"term": "n instances", "value": len(rows)},
            {"term": "mean OPT unconstrained (min)", "value": round(float(U.mean()), 1)},
            {"term": "mean OPT constrained (min)", "value": round(float(C.mean()), 1)},
            {"term": "mean BDI (min)", "value": round(float(B.mean()), 1)},
            {"term": "total gap BDI - OPT unconstr (min)", "value": round(float(tot.mean()), 1)},
            {"term": "stability premium OPT_constr - OPT_unconstr (min)",
             "value": round(float((C - U).mean()), 1)},
            {"term": "stability share of total gap (%)",
             "value": round(100 * float((C - U).mean() / max(1e-9, tot.mean())), 1)},
            {"term": "mechanism gap BDI - OPT_constr (min)",
             "value": round(float(mech.mean()), 1)},
            {"term": "mechanism share of total gap (%)",
             "value": round(100 * float(mech.mean() / max(1e-9, tot.mean())), 1)},
            {"term": "share instances BDI = OPT_constr (%)",
             "value": round(100 * float(np.mean(np.abs(mech) < 1e-6)), 1)},
            {"term": "mean gap of IAC-RS vs OPT_constr (min)",
             "value": round(float((I - C).mean()), 1)},
            {"term": "mean gap of SRPT vs OPT_constr (min)",
             "value": round(float((S - C).mean()), 1)}]
    w(f"{tag}.csv", summ)
    for s in summ:
        print("     ", s["term"], s["value"])
    return summ


def t_longshare():
    """Mean-preserving increase in the share of long emergency cases."""
    rows = []
    for th in (0.0, 0.10, 0.20, 0.30, 0.40):
        p = P2(**{**P0.__dict__, "long_share": th})
        dl = days_for(p)
        wa = weekly("APP", p, dl)
        wb = weekly("BDI", p, dl)
        f = lambda wk, k: float(np.mean([x[k] for x in wk]))
        rng = np.random.default_rng(99)
        durs = np.array([c["dur"] for _ in range(1500)
                         for c in gen_day2(rng, p)["dy"] if c["id"].startswith("R")])
        rows.append({"long_share": th,
                     "mean_dur": round(float(durs.mean()), 0),
                     "p90": round(float(np.percentile(durs, 90)), 0),
                     "share_above_bound_pct": round(100 * float(np.mean(durs > 150)), 1),
                     "Wmax_APP_h": round(f(wa, "Wmax") / 60, 2),
                     "Wmax_BDI_h": round(f(wb, "Wmax") / 60, 2),
                     "reduction_pct": round(100 * (1 - f(wb, "Wmax")
                                                   / max(1e-9, f(wa, "Wmax"))), 1),
                     "prompt_BDI_pct": round(f(wb, "prompt"), 1),
                     "cost_saving_pct": round(100 * (1 - f(wb, "cost_full")
                                                     / max(1e-9, f(wa, "cost_full"))), 1),
                     "viol_BDI_pct": round(100 * f(wb, "nviol")
                                           / max(1e-9, f(wb, "n_served")), 2)})
    w("t19_longshare.csv", rows)
    for r in rows:
        print("     ", r)
    return rows


def t_capture(n_inst=240):
    """Bounded efficiency: share of the append->constrained-optimum improvement
    that BDI captures on each small instance (identical instances to Table 10)."""
    rows = []
    rng = np.random.default_rng(2024)
    for _ in range(n_inst):
        m = int(rng.integers(5, 8))
        n_emg = int(rng.integers(2, 4))
        p = P2(K=1, T=1440.0, Delta=P0.Delta)
        day = small_day(rng, m, n_emg, p)
        b = baseline(day["el"], p)
        wc, _, _ = milp_soft(day["el"] + day["dy"], base_start=b["start"],
                             order=b["order"], Delta=p.Delta, T=p.T, q=p.q,
                             time_limit=20.0)
        if wc is None:
            continue
        va = evaluate(run_any("APP", day, p), p, b["start"])["Wmax"]
        vb = evaluate(run_any("BDI", day, p), p, b["start"])["Wmax"]
        if va - wc < 1e-6:
            continue
        rows.append({"m": m, "W_APP": round(va, 1), "W_BDI": round(vb, 1),
                     "OPT_constr": round(wc, 1),
                     "capture": round((va - vb) / (va - wc), 3)})
    cap = np.array([r["capture"] for r in rows])
    out = [{"stat": "instances", "value": len(rows)},
           {"stat": "mean capture", "value": round(float(cap.mean()), 3)},
           {"stat": "median capture", "value": round(float(np.median(cap)), 3)},
           {"stat": "10th percentile", "value": round(float(np.percentile(cap, 10)), 3)},
           {"stat": "share capture >= 0.9 (%)",
            "value": round(100 * float(np.mean(cap >= 0.9)), 1)},
           {"stat": "share capture >= 0.5 (%)",
            "value": round(100 * float(np.mean(cap >= 0.5)), 1)},
           {"stat": "share capture < 0 (%)  (BDI worse than append)",
            "value": round(100 * float(np.mean(cap < 0)), 1)}]
    w("t18_capture.csv", out)
    for r in out:
        print("     ", r)
    w("t18_capture_raw.csv", rows)
    return out


def t_medium(tlim=30.0, per_cell=4):
    """Medium-scale exact benchmark: 10-15 electives per room, one room."""
    rows = []
    rng = np.random.default_rng(77)
    for m in (10, 12, 15):
        for _ in range(per_cell):
            p = P2(K=1, T=1440.0, Delta=P0.Delta)
            day = small_day(rng, m, 3, p)
            b = baseline(day["el"], p)
            wc, okc, tc = milp_soft(day["el"] + day["dy"], base_start=b["start"],
                                    order=b["order"], Delta=p.Delta, T=p.T,
                                    q=p.q, time_limit=tlim)
            wu, oku, _ = milp_soft(day["el"] + day["dy"], time_limit=tlim)
            if wc is None:
                rows.append({"m": m, "OPT_constr": "", "proven": False,
                             "OPT_unconstr": round(wu, 1) if wu else "",
                             "BDI": "", "SRPT": "", "SBO": "",
                             "BDI_viol": "", "SRPT_viol": "", "millp_s": round(tc, 1)})
                print(f"      m={m} constrained: no incumbent in {tc:.0f}s")
                continue
            v = {nm: evaluate(run_any(nm, day, p, seed=5), p, b["start"])
                 for nm in ("BDI", "SRPT", "SBO")}
            rows.append({"m": m, "OPT_constr": round(wc, 1), "proven": okc,
                         "OPT_unconstr": round(wu, 1) if wu else "",
                         "BDI": round(v["BDI"]["Wmax"], 1),
                         "SRPT": round(v["SRPT"]["Wmax"], 1),
                         "SBO": round(v["SBO"]["Wmax"], 1),
                         "BDI_viol": v["BDI"]["nviol"],
                         "SRPT_viol": v["SRPT"]["nviol"],
                         "millp_s": round(tc, 1)})
            print(f"      m={m} OPTc={wc:7.1f} proven={okc} "
                  f"BDI={v['BDI']['Wmax']:7.1f} ({tc:5.1f}s)")
    w("t6_medium.csv", rows)
    return rows


def t_robust():
    scen = [
        ("Nominal (exponential, uniform)", {}),
        ("Gamma durations, CV 0.8", {"emg_family": "gamma", "emg_cv": 0.8}),
        ("Weibull durations (k=1.2)", {"emg_family": "weibull"}),
        ("Lognormal durations, CV 1.2", {"emg_family": "lognormal", "emg_cv": 1.2}),
        ("Morning arrival surge", {"arr_profile": "morning"}),
        ("Late-day arrival surge", {"arr_profile": "late"}),
        ("Bimodal arrivals", {"arr_profile": "bimodal"}),
        ("Weekday seasonality +/-20%", {"seasonality": 0.20}),
        ("Specialty duration mixture", {"spec_mix": True}),
        ("Mixture + seasonality", {"spec_mix": True, "seasonality": 0.20}),
        ("Elective load 0.90", {"elec_load": 0.90}),
        ("Elective load 0.95", {"elec_load": 0.95}),
        ("Two ORs", {"K": 2}),
        ("Four ORs", {"K": 4}),
        ("Five ORs", {"K": 5}),
        ("Emergency rate 1.5", {"lam_emg": 1.5}),
        ("Emergency rate 3.2", {"lam_emg": 3.2}),
        ("Mean emergency duration 90", {"emg_mean": 90.0}),
        ("Mean emergency duration 180", {"emg_mean": 180.0}),
        ("Overtime cost +50%", {"cOT": 1.5}),
        ("Postponement cost +50%", {"cD": 4.5}),
        ("Waiting cost +50%", {"cw": 3.0}),
        ("Displacement cost +50%", {"cDel": 0.75}),
        ("Buffer cost +50%", {"cb": 0.375}),
        ("All costs +50%", {"cOT": 1.5, "cD": 4.5, "cw": 3.0,
                            "cDel": 0.75, "cb": 0.375}),
    ]
    rows = []
    for lab, kw in scen:
        p = P2(**{**P0.__dict__, **kw})
        dl = days_for(p)
        wa = weekly("APP", p, dl)
        wb = weekly("BDI", p, dl)
        wc = weekly("IAC", p, dl)
        f = lambda wk, k: float(np.mean([x[k] for x in wk]))
        rows.append({"scenario": lab,
                     "Wmax_APP_h": round(f(wa, "Wmax") / 60, 2),
                     "Wmax_BDI_h": round(f(wb, "Wmax") / 60, 2),
                     "reduction_pct": round(100 * (1 - f(wb, "Wmax")
                                                   / max(1e-9, f(wa, "Wmax"))), 1),
                     "Wtot_BDI_h": round(f(wb, "Wtot") / 60, 2),
                     "cost_APP": round(f(wa, "cost_full"), 0),
                     "cost_BDI": round(f(wb, "cost_full"), 0),
                     "cost_IAC": round(f(wc, "cost_full"), 0),
                     "saving_pct": round(100 * (1 - f(wb, "cost_full")
                                                / max(1e-9, f(wa, "cost_full"))), 1),
                     "viol_BDI_pct": round(100 * f(wb, "nviol")
                                           / max(1e-9, f(wb, "n_served")), 2)})
    w("t7_robust.csv", rows)
    return rows


def t_costratio():
    """Stage-I sensitivity: the cost ratio cb/(cD-cOT) fixes T* analytically;
    this table reports T* and the realised outcomes at each ratio."""
    E = load_sample(P0)
    rows = []
    for rho in (0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.35, 0.50):
        p = P2(cb=rho * (P0.cD - P0.cOT))
        Tst = float(tst_newsvendor(p, E, True))
        Tgr = 30.0 * round(Tst / 30.0)          # snap to the 0.5-h decision grid
        q = P2(T=Tgr, Delta=P0.Delta, cb=p.cb)
        dl = days_for(q)
        wa, wb = weekly("APP", q, dl), weekly("BDI", q, dl)
        f = lambda wk, k: float(np.mean([x[k] for x in wk]))
        rows.append({"crit_ratio": rho, "T_cont_h": round(Tst / 60, 2),
                     "T_grid_h": round(Tgr / 60, 1),
                     "Wmax_APP_h": round(f(wa, "Wmax") / 60, 2),
                     "Wmax_BDI_h": round(f(wb, "Wmax") / 60, 2),
                     "reduction_pct": round(100 * (1 - f(wb, "Wmax")
                                                   / max(1e-9, f(wa, "Wmax"))), 1),
                     "prompt_BDI_pct": round(f(wb, "prompt"), 1),
                     "util_BDI_pct": round(100 * f(wb, "util"), 1),
                     "cost_APP": round(f(wa, "cost_full"), 0),
                     "cost_BDI": round(f(wb, "cost_full"), 0)})
    w("t8_costratio.csv", rows)
    return rows


def t_threshold():
    rows = []
    for ratio in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        p = P2(**{**P0.__dict__, "cDel": ratio * P0.cw})
        dl = days_for(p)
        wk = {nm: weekly(nm, p, dl) for nm in ("APP", "BDI", "IAC", "SRPT")}
        f = lambda nm: float(np.mean([x["cost_full"] for x in wk[nm]]))
        rows.append({"ratio_cDel_cw": ratio,
                     "cost_APP": round(f("APP")), "cost_BDI": round(f("BDI")),
                     "cost_IAC": round(f("IAC")), "cost_SRPT": round(f("SRPT")),
                     "saving_vs_APP_pct": round(100 * (1 - f("BDI") / f("APP")), 1),
                     "BDI_cheapest": f("BDI") <= min(f("APP"), f("IAC"), f("SRPT"))})
    w("t9_threshold.csv", rows)
    return rows


def t_joint():
    rows = []
    for D in (90.0, 120.0, 150.0, 180.0, 240.0, 300.0):
        for T in range(540, 871, 30):
            p = P2(T=float(T), Delta=D)
            wk = weekly("BDI", p, nseed=40)
            rows.append({"Delta_max": D, "TST_h": T / 60,
                         "cost": round(float(np.mean([x["cost_full"] for x in wk])), 0),
                         "Wmax_h": round(float(np.mean([x["Wmax"] for x in wk])) / 60, 2),
                         "lost_min": round(float(np.mean([x["lost"] for x in wk])), 1)})
    w("t10_joint.csv", rows)
    opt = {}
    for D in (90.0, 120.0, 150.0, 180.0, 240.0, 300.0):
        rr = [r for r in rows if r["Delta_max"] == D]
        b = min(rr, key=lambda r: r["cost"])
        opt[str(D)] = (b["TST_h"], b["cost"])
        print(f"      Delta={D}: T*={b['TST_h']:.1f}h cost={b['cost']}")
    w("t10_joint_opt.csv", [{"Delta_max": k, "T_opt_h": v[0], "cost": v[1]}
                            for k, v in opt.items()])
    return opt


def t_absorb():
    rng = np.random.default_rng(11)
    durs = np.array([c["dur"] for _ in range(4000)
                     for c in gen_day2(rng, P0)["dy"] if c["id"].startswith("R")])
    rows = [{"Delta_max": D,
             "share_prompt_pct": round(100 * float(np.mean(durs <= D)), 1)}
            for D in (60, 90, 120, 150, 180, 240, 300, 360, 450, 600)]
    w("t11_absorb.csv", rows)
    print("      p50", round(float(np.percentile(durs, 50))),
          "p90", round(float(np.percentile(durs, 90))))
    return rows


def t_displacement():
    """Distribution of realised end-of-day displacement under BDI and IAC."""
    out = {}
    for nm in ("BDI", "IAC"):
        dl = days_for(P0)
        vals = []
        for day in dl:
            b = baseline(day["el"], P0)
            plan = run_any(nm, day, P0)
            st = {c["id"]: s for c, _, s in plan["sched"] if not c["emg"]}
            for cid, s in st.items():
                if cid in b["start"]:
                    vals.append(abs(s - b["start"][cid]))
        a = np.array(vals)
        out[nm] = {"n": int(a.size), "mean_h": round(float(a.mean()) / 60, 2),
                   "p50": round(float(np.percentile(a, 50)), 1),
                   "p95": round(float(np.percentile(a, 95)), 1),
                   "p99": round(float(np.percentile(a, 99)), 1),
                   "max": round(float(a.max()), 1),
                   "within_pct": round(100 * float(np.mean(a <= P0.Delta)), 1)}
        print("     ", nm, out[nm])
    w("t12_displacement.csv", [{"policy": k, **v} for k, v in out.items()])
    return out


def t_wmaxdef():
    """How much of W_max is contributed by urgent (known-at-day-start) cases?"""
    rows = []
    for nm in ("APP", "BDI", "IAC"):
        dl = days_for(P0)
        allv, emgv, urg = [], [], []
        for day in dl:
            b = baseline(day["el"], P0)
            plan = run_any(nm, day, P0)
            wt = {c["id"]: max(0.0, s - c["ready"]) for c, _, s in plan["sched"]
                  if c["emg"]}
            allv.append(max(wt.values()) if wt else 0.0)
            e = [v for k, v in wt.items() if k.startswith("R")]
            u = [v for k, v in wt.items() if k.startswith("U")]
            emgv.append(max(e) if e else 0.0)
            urg.append(max(u) if u else 0.0)
        rows.append({"policy": {"APP": "Append", "BDI": "BDI", "IAC":
                                "Insert-after-current"}[nm],
                     "Wmax_all_h": round(float(np.mean(allv)) / 60, 2),
                     "Wmax_emg_only_h": round(float(np.mean(emgv)) / 60, 2),
                     "Wmax_urg_only_h": round(float(np.mean(urg)) / 60, 2),
                     "urg_is_max_pct": round(100 * float(np.mean(
                         [1.0 if a == b2 else 0.0 for a, b2 in zip(urg, allv)])), 1)})
    w("t14_wmaxdef.csv", rows)
    for r in rows:
        print("     ", r)
    return rows


def main():
    t0 = time.time()
    meta = {}
    print("[1] Stage I");      meta["stage1"] = t_stage1()
    print("[2] policies");     meta["policies"] = t_policies()
    print("[3] runtime");      meta["runtime"] = t_runtime()
    print("[4] bound");        meta["bound"] = t_bound()
    print("[5] split");        meta["split"] = t_split()
    print("[6] gap small");    meta["gap"] = t_gap()
    print("[7] robust");       meta["robust"] = t_robust()
    print("[8] cost ratio");   meta["costratio"] = t_costratio()
    print("[9] threshold");    meta["threshold"] = t_threshold()
    print("[10] absorb");      meta["absorb"] = t_absorb()
    print("[11] displacement"); meta["disp"] = t_displacement()
    print("[12] joint");       meta["joint"] = t_joint()
    print("[13] medium");      meta["medium"] = t_medium()
    print("[14] wmax definition"); meta["wmaxdef"] = t_wmaxdef()
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print("done in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
