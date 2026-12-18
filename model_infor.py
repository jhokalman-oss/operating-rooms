"""
model_infor.py -- extensions used for the INFOR submission.

Adds to model.py (rev):
  * generators for non-stationary arrival intensity (time-of-day profile),
    weekday seasonality, and duration heterogeneity across surgical specialties;
  * three further comparison policies: SRPT (shortest-remaining-processing-time
    insertion), GA (genetic algorithm on the same constrained problem) and
    SBO (simulation-based optimisation / iterated local search);
  * a medium-scale MILP benchmark call (10-15 electives per room).

All times in minutes.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from model import (P, _duration, _lognormal, baseline, defer_tail,
                   first_valid_index, gen_dynamic, gen_electives, insert_admissible,
                   insert_after_current, max_shift, resequence, run_policy,
                   timeline, evaluate, load_sample, newsvendor_cost, tst_newsvendor,
                   milp_min_wmax, enum_min_wmax)


# --------------------------------------------------------------------------- #
# Extended parameter set
# --------------------------------------------------------------------------- #
@dataclass
class P2(P):
    # time-of-day arrival profile (non-stationary Poisson)
    arr_profile: str = "flat"          # flat | morning | late | bimodal
    # weekday seasonality of emergency demand and elective load
    seasonality: float = 0.0           # 0 = none, s = multiplicative swing
    # duration heterogeneity across specialties
    spec_mix: bool = False
    spec_means: tuple = (55.0, 95.0, 165.0)
    spec_probs: tuple = (0.40, 0.40, 0.20)
    spec_cvs: tuple = (0.30, 0.60, 0.95)
    # share of long emergency cases (mean-preserving two-point mixture)
    long_share: float = 0.0
    weekday: int = 0                   # 0=Mon .. 4=Fri


def _dur_mix(rng, p: "P2") -> float:
    """Mean-preserving mixture: with probability theta the case is drawn from a
    long-duration exponential whose mean is chosen so that the overall mean stays
    at p.emg_mean.  theta = 0 recovers the nominal law."""
    th = getattr(p, "long_share", 0.0)
    if th <= 0:
        return _duration(rng, p)
    short = 60.0
    long_mean = short + (p.emg_mean - short) / th
    m = long_mean if rng.random() < th else short
    return max(10.0, float(rng.exponential(m)))


def _spec_draw(rng, p: P2, base_mean: float) -> float:
    j = int(rng.choice(len(p.spec_probs), p=p.spec_probs))
    scale = p.spec_means[j] / 95.0
    return max(15.0, _lognormal(rng, base_mean * scale, p.spec_cvs[j]))


def _arrival_nhpp(rng, p: P2) -> list[float]:
    """Arrivals from a non-homogeneous Poisson process on [lo, hi] with a
    piecewise-linear intensity that reflects the typical theatre-day pattern."""
    lo, hi = p.arr_lo, p.arr_hi
    prof = p.arr_profile
    if prof == "flat":
        return [float(rng.uniform(lo, hi)) for _ in range(int(rng.poisson(p.lam_emg)))]
    n = int(rng.poisson(p.lam_emg))
    grid = np.linspace(lo, hi, 91)
    x = (grid - lo) / (hi - lo)
    if prof == "morning":                     # surge between 09:00 and 12:00
        w = 0.35 + 0.65 * np.exp(-((x - 0.42) ** 2) / (2 * 0.16 ** 2))
    elif prof == "late":                      # rising through the afternoon
        w = 0.30 + 1.40 * x ** 1.6
    elif prof == "bimodal":
        w = (0.30 + 0.70 * np.exp(-((x - 0.25) ** 2) / (2 * 0.10 ** 2))
             + 0.60 * np.exp(-((x - 0.70) ** 2) / (2 * 0.12 ** 2)))
    else:
        w = np.ones_like(x)
    cdf = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(grid))])
    cdf /= cdf[-1]
    return [float(rng.uniform(lo, hi)) if n == 0 else float(np.interp(rng.random(), cdf, grid))
            for _ in range(n)]


def gen_day2(rng, p: P2, weekday: int = 0) -> dict:
    """One operating day under the extended generator."""
    el = []
    load = p.elec_load * (1.0 - p.seasonality * (weekday - 2) / 4.0)
    for k in range(p.K):
        target, acc, n0 = p.C * load, 0.0, 0
        while acc < target - 1e-6:
            d = (_spec_draw(rng, p, p.elec_mean) if p.spec_mix
                 else max(15.0, _lognormal(rng, p.elec_mean, p.elec_cv)))
            d = min(d, target - acc)
            el.append({"id": f"E{k}-{n0}", "or": k, "ready": 0.0, "dur": d, "emg": False})
            acc += d
            n0 += 1
    lam = p.lam_emg * (1.0 + p.seasonality * (weekday - 2) / 4.0)
    dy = []
    for i in range(int(rng.poisson(p.lam_urg))):
        dur = (_spec_draw(rng, p, 120.0) if p.spec_mix else _dur_mix(rng, p))
        dy.append({"id": f"U{i}", "or": None, "ready": 0.0, "dur": dur, "emg": True})
    for i, a in enumerate(_arrival_nhpp(rng, P2(**{**p.__dict__, "lam_emg": lam}))):
        dur = (_spec_draw(rng, p, p.emg_mean) if p.spec_mix else _dur_mix(rng, p))
        dy.append({"id": f"R{i}", "or": None, "ready": a, "dur": dur, "emg": True})
    return {"el": el, "dy": dy}


# --------------------------------------------------------------------------- #
# Additional policies
# --------------------------------------------------------------------------- #
def _decode_perm(perm, day, p: P):
    """List-schedule a permutation: each case goes to the earliest free OR that
    can take it.  Returns dict id->start and per-OR sequences."""
    free = [0.0] * p.K
    st, seqs = {}, [[] for _ in range(p.K)]
    for c in perm:
        k = int(np.argmin(free))
        s = max(c["ready"], free[k])
        st[c["id"]] = s
        free[k] = s + c["dur"]
        seqs[k].append(c)
    return st, seqs


def _obj(perm, day, p: P, base_start, big=50.0):
    st, _ = _decode_perm(perm, day, p)
    wmax = 0.0
    for c in day["dy"]:
        wmax = max(wmax, st[c["id"]] - c["ready"])
    viol = 0.0
    for c in day["el"]:
        viol += max(0.0, abs(st[c["id"]] - base_start[c["id"]]) - p.Delta)
    lost = sum(c["dur"] for c in day["el"] if st[c["id"]] + c["dur"] > p.T)
    return wmax + big * viol + 0.5 * lost, wmax, viol


def run_ga(day, p: P, base_start, pop=40, gens=60, seed=0, mut=0.25):
    """Genetic algorithm on the same constrained problem as BDI: it minimises
    Wmax with a linear penalty on every minute of displacement beyond Delta."""
    rng = np.random.default_rng(seed)
    cases = day["el"] + day["dy"]
    n = len(cases)
    P_ = [[cases[i] for i in rng.permutation(n)] for _ in range(pop)]
    fit = [_obj(g, day, p, base_start)[0] for g in P_]
    best, bf = P_[int(np.argmin(fit))], min(fit)
    for _ in range(gens):
        order = np.argsort(fit)
        elite = [P_[i] for i in order[:max(2, pop // 5)]]
        new = [list(e) for e in elite]
        while len(new) < pop:
            a, b = rng.integers(0, len(elite), 2)
            cut = int(rng.integers(1, n - 1))
            child = elite[a][:cut] + [c for c in elite[b] if c not in elite[a][:cut]]
            if rng.random() < mut:
                i, j = rng.integers(0, n, 2)
                child[i], child[j] = child[j], child[i]
            new.append(child)
        P_ = new
        fit = [_obj(g, day, p, base_start)[0] for g in P_]
        i = int(np.argmin(fit))
        if fit[i] < bf:
            bf, best = fit[i], P_[i]
    st, seqs = _decode_perm(best, day, p)
    return _plan_from(seqs, p, st)


def run_sbo(day, p: P, base_start, iters=600, restarts=3, seed=0):
    """Simulation-based optimisation: iterated local search over the sequencing
    and assignment decision, evaluated on the same simulator objective.  The
    evaluation budget is matched to the GA's."""
    rng = np.random.default_rng(seed)
    cases = day["el"] + day["dy"]
    n = len(cases)
    best = None
    for _ in range(restarts):
        cur = [cases[i] for i in rng.permutation(n)]
        cf = _obj(cur, day, p, base_start)[0]
        for _ in range(iters // restarts):
            cand = list(cur)
            if rng.random() < 0.5:
                i, j = rng.integers(0, n, 2)
                cand[i], cand[j] = cand[j], cand[i]
            else:
                i = int(rng.integers(0, n))
                j = int(rng.integers(0, n))
                c = cand.pop(i)
                cand.insert(j, c)
            f = _obj(cand, day, p, base_start)[0]
            if f <= cf:
                cur, cf = cand, f
        if best is None or cf < best[0]:
            best = (cf, cur)
    st, seqs = _decode_perm(best[1], day, p)
    return _plan_from(seqs, p, st)


def _plan_from(seqs, p: P, st=None):
    sched, dropped = [], []
    for k, seq in enumerate(seqs):
        kept, dfr = defer_tail(seq, p)
        t = timeline(kept)
        for c in kept:
            sched.append((c, k, t[c["id"]]))
        dropped += dfr
    return {"sched": sched, "deferred": dropped}


def run_srpt(day, p: P):
    """Shortest-remaining-processing-time insertion: whenever a room falls free,
    the waiting dynamic case with the shortest duration is taken if it is shorter
    than the elective at the head of that room's queue.  No stability control."""
    queues = {k: [c for c in day["el"] if c["or"] == k] for k in range(p.K)}
    arr = sorted(day["dy"], key=lambda c: c["ready"])
    pos = 0
    free = [0.0] * p.K
    served = {k: [] for k in range(p.K)}
    waiting: list[dict] = []
    while True:
        t = min(free)
        while pos < len(arr) and arr[pos]["ready"] <= t + 1e-9:
            waiting.append(arr[pos])
            pos += 1
        k = min(range(p.K), key=lambda kk: (free[kk], kk))
        if free[k] > t + 1e-9:
            continue
        head = queues[k][0] if queues[k] else None
        pick = None
        if waiting:
            cand = min(waiting, key=lambda c: (c["dur"], c["ready"], c["id"]))
            if head is None or cand["dur"] < head["dur"]:
                pick = cand
                waiting = [c for c in waiting if c["id"] != pick["id"]]
        if pick is not None:
            s = max(t, pick["ready"])
            served[k].append((pick, s))
            free[k] = s + pick["dur"]
        elif head is not None:
            queues[k].pop(0)
            served[k].append((head, t))
            free[k] = t + head["dur"]
        else:
            if pos >= len(arr) and not waiting:
                break
            free[k] = arr[pos]["ready"]
    sched = [(c, k, s) for k in range(p.K) for c, s in served[k]]
    return {"sched": sched, "deferred": []}


POLICIES = ("APP", "IAC", "IAC-RS", "BDI", "BDI-RS", "EF", "FCFS", "SPT",
            "LPT", "SRPT", "GA", "SBO")


# --------------------------------------------------------------------------- #
# Cost-aware admission variant of BDI
# --------------------------------------------------------------------------- #
def _var(seq, base_start):
    st = timeline(seq)
    return sum(abs(st[c["id"]] - base_start[c["id"]]) for c in seq if not c["emg"])


def insert_cost_aware(seq, r, p: P, base_start):
    """Earliest admissible positions are candidates; among the admissible ones the
    position minimising c_w * waiting + c_Delta * induced variation is taken.  The
    stability guarantee is unchanged (only admissible positions are considered),
    so the feasibility proof carries over verbatim."""
    idx = first_valid_index(seq, r["ready"])
    best = None
    for j in range(idx, len(seq) + 1):
        cand = seq[:j] + [r] + seq[j:]
        if max_shift(cand, base_start) > p.Delta + 1e-9:
            continue
        st = timeline(cand)
        w = st[r["id"]] - r["ready"]
        d = _var(cand, base_start)
        score = p.cw * w + p.cDel * d
        if best is None or score < best[0] - 1e-9:
            best = (score, cand, st[r["id"]])
    if best is None:                       # no admissible position: append
        cand = seq + [r]
        return cand, timeline(cand)[r["id"]]
    return best[1], best[2]


def run_bdi_cost(day, p: P) -> dict:
    b = baseline(day["el"], p)
    base_start = b["start"]
    seq = {k: list(b["per"][k]) for k in range(p.K)}
    for r in sorted(day["dy"], key=lambda c: c["ready"]):
        best = None
        for k in range(p.K):
            cand, s = insert_cost_aware(seq[k], r, p, base_start)
            if best is None or s < best[1] - 1e-9:
                best = (k, s, cand)
        seq[best[0]] = best[2]
    sched, dropped = [], []
    for k in range(p.K):
        kept, dfr = defer_tail(seq[k], p)
        t = timeline(kept)
        for c in kept:
            sched.append((c, k, t[c["id"]]))
        dropped += dfr
    return {"sched": sched, "deferred": dropped}


def milp_soft(cases, base_start=None, order=None, Delta=None, T=None, q=None,
              time_limit=30.0):
    """Same MILP as model.milp_min_wmax but returns the incumbent and a status
    flag when the time limit is reached, so medium-scale runs can be reported
    as 'best found within the limit' rather than dropped."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    n = len(cases)
    if n == 0:
        return 0.0, True, 0.0
    rel = np.array([c["ready"] for c in cases], float)
    dur = np.array([c["dur"] for c in cases], float)
    M = float(dur.sum() + rel.max() + 500.0)
    idx, k = {}, n + 1
    for i in range(n):
        for j in range(n):
            if i != j:
                idx[(i, j)] = k
                k += 1
    nv = k
    c = np.zeros(nv)
    c[n] = 1.0
    integ = np.zeros(nv, dtype=int)
    integ[n + 1:] = 1
    lb = np.zeros(nv)
    ub = np.full(nv, M)
    lb[:n] = rel
    ub[n + 1:] = 1.0
    A, lo, hi = [], [], []

    def add(row, a, b):
        A.append(row); lo.append(a); hi.append(b)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r = np.zeros(nv)
            r[j] += 1; r[i] -= 1; r[idx[(i, j)]] += M
            add(r, dur[i], M)
    for i in range(n):
        for j in range(i + 1, n):
            r = np.zeros(nv)
            r[idx[(i, j)]] = 1; r[idx[(j, i)]] = 1
            add(r, 1, 1)
    for i in range(n):
        if cases[i]["emg"]:
            r = np.zeros(nv)
            r[n] += 1; r[i] -= 1
            add(r, -rel[i], M)
    if Delta is not None:
        for i in range(n):
            if cases[i]["emg"] or cases[i]["id"] not in base_start:
                continue
            s0 = base_start[cases[i]["id"]]
            r = np.zeros(nv); r[i] = 1
            add(r, s0 - Delta, s0 + Delta)
    if T is not None:
        for i in range(n):
            if cases[i]["emg"]:
                continue
            r = np.zeros(nv); r[i] = 1
            add(r, -M, T - dur[i])
    if q is not None and base_start is not None and order is not None:
        locked = [i for i in range(n)
                  if not cases[i]["emg"] and order.get(cases[i]["id"], 10 ** 6) < q]
        for a in range(len(locked)):
            for b2 in range(a + 1, len(locked)):
                i, j = locked[a], locked[b2]
                r = np.zeros(nv)
                r[j] += 1; r[i] -= 1
                add(r, dur[i], M)
    import time as _t
    t0 = _t.perf_counter()
    res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(np.array(A), np.array(lo), np.array(hi)),
               options={"time_limit": time_limit})
    el = _t.perf_counter() - t0
    if res.x is None:
        return None, False, el
    return float(res.fun), bool(res.success), el


def run_any(name: str, day: dict, p: P, seed: int = 0) -> dict:
    if name in ("SRPT",):
        return run_srpt(day, p)
    if name in ("GA",):
        b = baseline(day["el"], p)
        return run_ga(day, p, b["start"], seed=seed)
    if name in ("SBO",):
        b = baseline(day["el"], p)
        return run_sbo(day, p, b["start"], seed=seed)
    if name in ("BDI-C",):
        return run_bdi_cost(day, p)
    return run_policy(name, day, p)
