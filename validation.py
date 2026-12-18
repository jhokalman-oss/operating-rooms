"""validation.py -- generator validation for the INFOR manuscript."""
import csv
import json
import os

import numpy as np
from scipy import stats

from model import P
from model_infor import P2, gen_day2

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
P0 = P2(T=690.0, Delta=150.0)
rng = np.random.default_rng(12345)
NDAY = 1200

counts, emg_dur, el_dur, loads = [], [], [], []
for _ in range(NDAY):
    d = gen_day2(rng, P0, weekday=2)
    n_emg = sum(1 for c in d["dy"] if c["id"].startswith("R"))
    counts.append(n_emg)
    emg_dur += [c["dur"] for c in d["dy"]]
    el_dur += [c["dur"] for c in d["el"]]
    loads.append(sum(c["dur"] for c in d["dy"]))

counts = np.array(counts)
emg_dur = np.array(emg_dur)
el_dur = np.array(el_dur)
loads = np.array(loads)

# chi-square on arrival counts vs Poisson(2.2)
lam = 2.2
obs = np.bincount(counts, minlength=8)[:7].astype(float)
obs = np.append(obs, (counts >= 7).sum())
probs = np.array([stats.poisson.pmf(k, lam) for k in range(7)])
probs = np.append(probs, 1 - probs.sum())
exp_ = probs * len(counts)
keep = exp_ >= 5
chi2, p_chi = stats.chisquare(obs[keep], exp_[keep] * obs[keep].sum() / exp_[keep].sum())
# KS tests (continuous part only: durations are floored at 10 min)
tail = emg_dur[emg_dur > 10.0]
ks_e, p_e = stats.kstest(tail - 10.0, "expon", args=(0, 120.0))
ks_l, p_l = stats.kstest(el_dur, "lognorm",
                         args=(np.sqrt(np.log(1 + 0.55 ** 2)),
                               0, 90 / np.sqrt(1 + 0.55 ** 2)))
mean_load = float(loads.mean())
p875 = float(np.percentile(loads, 87.5))
target = 312.0
# bootstrap
bs_mean, bs_p = [], []
for _ in range(2000):
    s = rng.choice(loads, size=loads.size, replace=True)
    bs_mean.append(s.mean())
    bs_p.append(np.percentile(s, 87.5))
res = {
    "days": NDAY,
    "mean_arrivals": round(float(counts.mean()), 3),
    "chi2": round(float(chi2), 2), "p_chi": round(float(p_chi), 3),
    "ks_emg": round(float(ks_e), 3), "p_ks_emg": round(float(p_e), 3),
    "ks_elec": round(float(ks_l), 3), "p_ks_elec": round(float(p_l), 3),
    "mean_load": round(mean_load, 1), "target_load": target,
    "rel_err_load_pct": round(100 * (mean_load / target - 1), 1),
    "p875": round(p875, 1),
    "ci_mean": [round(float(np.percentile(bs_mean, 2.5)), 1),
                round(float(np.percentile(bs_mean, 97.5)), 1)],
    "ci_p875": [round(float(np.percentile(bs_p, 2.5)), 1),
                round(float(np.percentile(bs_p, 97.5)), 1)],
    "emg_median": round(float(np.median(emg_dur)), 0),
    "emg_p90": round(float(np.percentile(emg_dur, 90)), 0),
    "emg_mean": round(float(emg_dur.mean()), 1),
    "elec_mean": round(float(el_dur.mean()), 1),
    "elec_cv": round(float(el_dur.std() / el_dur.mean()), 3),
}
with open(os.path.join(OUT, "t13_validation.json"), "w") as f:
    json.dump(res, f, indent=1)
for k, v in res.items():
    print(k, v)
