"""
model.py -- revised core model (HCMS resubmission).

What changed relative to the submitted version
----------------------------------------------
(1) The schedule-variation bound  |s_i - s_i^0| <= Delta_max  is enforced on the
    REALIZED schedule, i.e. after emergency insertion, not only on the planned
    elective sequence.  Every insertion candidate is validated on the complete
    timeline, so no emergency can be admitted at a position that pushes an
    elective beyond the bound.  (Submitted version: the bound was checked in the
    resequencing step only, and emergency insertions could violate it.)
(2) Stage II carries the staffed horizon T = C + b explicitly.  Electives that
    cannot be completed inside the staffed horizon are deferred to another day
    and charged c_D per minute of lost operating time (last-case-cancelled rule,
    which is standard OR practice).  Emergencies are clinically non-deferrable,
    may overrun the horizon, and the overrun is charged c_D.  The Stage-I
    decision therefore enters Stage II as a real constraint rather than as an
    accounting split.
(3) Insertion is cost-aware, and the displacement budget is split between
    planned resequencing (Delta_plan) and emergency insertion (the remainder up
    to Delta_max), so the two uses of the budget can be studied separately.
(4) Nested policy variants (APP -> IAC -> RS-IAC -> BDI) allow the value of
    emergency insertion, of planned resequencing, and of the stability
    guarantee to be separated.

All times are minutes.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class P:
    K: int = 3
    C: int = 480
    days: int = 5
    # elective demand
    elec_mean: float = 90.0
    elec_cv: float = 0.55
    elec_load: float = 1.0
    # dynamic demand
    lam_emg: float = 2.2
    lam_urg: float = 0.4
    emg_mean: float = 120.0
    arr_lo: float = 30.0
    arr_hi: float = 480.0
    # families for out-of-distribution robustness
    emg_family: str = "exp"
    emg_cv: float = 1.0
    arr_family: str = "uniform"
    # policy controls
    Delta: float = 150.0          # total per-case variation bound
    Delta_plan: Optional[float] = None   # budget used by resequencing (<= Delta)
    q: int = 4                    # electives with baseline position < q are locked
    # costs, per minute, normalised
    cOT: float = 1.0
    cD: float = 3.0
    cw: float = 2.0
    cDel: float = 0.5
    cb: float = 0.25
    # Stage-I decision
    T: float = 690.0

    @property
    def b(self) -> float:
        return self.T - self.C

    @property
    def dplan(self) -> float:
        return self.Delta if self.Delta_plan is None else min(self.Delta_plan,
                                                             self.Delta)


# --------------------------------------------------------------------------- #
# Data generation
# --------------------------------------------------------------------------- #
def _lognormal(rng, mean, cv):
    s2 = math.log(1.0 + cv * cv)
    return float(rng.lognormal(math.log(mean) - 0.5 * s2, math.sqrt(s2)))


def _duration(rng, p: P) -> float:
    f = p.emg_family
    if f == "exp":
        return max(10.0, float(rng.exponential(p.emg_mean)))
    if f == "gamma":
        k = 1.0 / (p.emg_cv ** 2)
        return max(10.0, float(rng.gamma(k, p.emg_mean / k)))
    if f == "weibull":
        k = 1.2
        return max(10.0, float(rng.weibull(k) * p.emg_mean / math.gamma(1 + 1 / k)))
    if f == "lognormal":
        return max(10.0, _lognormal(rng, p.emg_mean, p.emg_cv))
    raise ValueError(f)


def _arrival(rng, p: P) -> float:
    lo, hi = p.arr_lo, p.arr_hi
    f = p.arr_family
    if f == "uniform":
        return float(rng.uniform(lo, hi))
    if f == "beta":                      # U-shaped intensity
        return float(lo + (hi - lo) * rng.beta(0.7, 0.7))
    if f == "bimodal":                   # morning and mid-afternoon peaks
        if rng.random() < 0.5:
            return float(min(hi, max(lo, rng.normal(lo + 0.25 * (hi - lo), 40.0))))
        return float(min(hi, max(lo, rng.normal(lo + 0.75 * (hi - lo), 40.0))))
    if f == "sqrt_time":                 # increasing arrival intensity during the day
        return float(lo + (hi - lo) * math.sqrt(rng.random()))
    raise ValueError(f)


def gen_electives(rng, p: P) -> list[dict]:
    out = []
    for k in range(p.K):
        target, acc, n0 = p.C * p.elec_load, 0.0, 0
        while acc < target - 1e-6:
            d = max(15.0, _lognormal(rng, p.elec_mean, p.elec_cv))
            d = min(d, target - acc)
            out.append({"id": f"E{k}-{n0}", "or": k, "ready": 0.0,
                        "dur": d, "emg": False})
            acc += d
            n0 += 1
    return out


def gen_dynamic(rng, p: P) -> list[dict]:
    cases = []
    for i in range(int(rng.poisson(p.lam_urg))):
        cases.append({"id": f"U{i}", "or": None, "ready": 0.0,
                      "dur": _duration(rng, p), "emg": True})
    for i in range(int(rng.poisson(p.lam_emg))):
        cases.append({"id": f"R{i}", "or": None, "ready": _arrival(rng, p),
                      "dur": _duration(rng, p), "emg": True})
    return cases


def gen_day(rng, p: P) -> dict:
    return {"el": gen_electives(rng, p), "dy": gen_dynamic(rng, p)}


def baseline(el: list[dict], p: P) -> dict:
    start, order, per = {}, {}, {k: [] for k in range(p.K)}
    for c in sorted(el, key=lambda c: c["id"]):
        per[c["or"]].append(c)
    for k in range(p.K):
        t = 0.0
        for i, c in enumerate(per[k]):
            start[c["id"]] = t
            t += c["dur"]
            order[c["id"]] = i + 1
    return {"start": start, "order": order, "per": per}


# --------------------------------------------------------------------------- #
# Timeline and displacement
# --------------------------------------------------------------------------- #
def timeline(seq: list[dict], t0: float = 0.0) -> dict:
    st, t = {}, t0
    for c in seq:
        s = max(c["ready"], t)
        st[c["id"]] = s
        t = s + c["dur"]
    return st


def max_shift(seq, base_start, t0=0.0) -> float:
    st = timeline(seq, t0)
    m = 0.0
    for c in seq:
        if not c["emg"] and c["id"] in base_start:
            m = max(m, abs(st[c["id"]] - base_start[c["id"]]))
    return m


def defer_tail(seq, p: P):
    """Last-case-cancelled rule: repeatedly drop the latest-starting elective
    that cannot finish inside the staffed horizon T.  Removing the last elective
    leaves the start times of all remaining electives unchanged, so the
    per-case displacement bound is unaffected by deferral."""
    seq = list(seq)
    dropped = []
    for _ in range(len(seq) + 1):
        st = timeline(seq)
        late = [c for c in seq if not c["emg"]
                and st[c["id"]] + c["dur"] > p.T + 1e-9]
        if not late:
            break
        victim = max(late, key=lambda c: st[c["id"]])
        seq.remove(victim)
        dropped.append(victim)
    return seq, dropped


# --------------------------------------------------------------------------- #
# Insertion rules
# --------------------------------------------------------------------------- #
def first_valid_index(seq, a: float) -> int:
    """Index of the first admissible insertion position for a case arriving at
    time a.  Two rules apply:
      (i)  non-preemption -- the case cannot start before the case in progress
           at time a has finished;
      (ii) emergency FCFS -- a newly arriving emergency may not overtake an
           emergency that is already waiting in this OR.  Without (ii) a new
           arrival can jump the queue at zero displacement cost, which starves
           earlier emergencies (and would be clinically unacceptable).
    """
    t = 0.0
    idx = len(seq)
    for i, c in enumerate(seq):
        s = max(c["ready"], t)
        if s > a + 1e-9 and idx == len(seq):
            idx = i
        t = s + c["dur"]
        if t > a + 1e-9 and idx == len(seq):
            idx = i + 1
    last_emg = -1
    for i, c in enumerate(seq):
        if c["emg"]:
            last_emg = i
    return max(idx, last_emg + 1)


def insert_admissible(seq, r, p: P, base_start):
    """Earliest position at which r can start while keeping every elective inside
    its per-case variation bound.  The admissible set is an upper interval
    [idx, m] and the waiting time is nondecreasing in the position, so scanning
    upward returns the most responsive plan that satisfies the guarantee.
    Returns (new_seq, start_of_r)."""
    idx = first_valid_index(seq, r["ready"])
    for j in range(idx, len(seq) + 1):
        cand = seq[:j] + [r] + seq[j:]
        if max_shift(cand, base_start) <= p.Delta + 1e-9:
            return cand, timeline(cand)[r["id"]]
    cand = seq + [r]                      # append: no elective moves, always safe
    return cand, timeline(cand)[r["id"]]


def insert_after_current(seq, r, p: P):
    """Place r directly after the case in progress at the arrival time
    (standard practice in the emergency-insertion literature).  Disregards the
    downstream displacement, hence may violate the variation bound."""
    idx = first_valid_index(seq, r["ready"])
    cand = seq[:idx] + [r] + seq[idx:]
    return cand, timeline(cand)[r["id"]]


# --------------------------------------------------------------------------- #
# Planned resequencing
# --------------------------------------------------------------------------- #
def resequence(seq, p: P, base_start, order, on=True):
    """Bounded insertion sort toward shortest-first.  A swap is accepted only if
    it keeps every elective inside the bound and inside the portion of the budget
    reserved for planning (Delta_plan).  Cases with baseline position < q keep
    their relative order."""
    if not on:
        return list(seq)
    arr = list(seq)
    for i in range(len(arr)):
        if order[arr[i]["id"]] < p.q:
            continue
        j = i
        while j > 0 and arr[j]["dur"] < arr[j - 1]["dur"] - 1e-9 \
                and order[arr[j - 1]["id"]] >= p.q:
            trial = arr[:j - 1] + [arr[j], arr[j - 1]] + arr[j + 1:]
            if max_shift(trial, base_start) > min(p.dplan, p.Delta) + 1e-9:
                break
            arr = trial
            j -= 1
    return arr


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
DISPATCH = ("EF", "FCFS", "SPT", "LPT")


def run_policy(name: str, day: dict, p: P) -> dict:
    el, dy = day["el"], day["dy"]
    b = baseline(el, p)
    base_start, order = b["start"], b["order"]

    if name in DISPATCH:
        keyf = {
            "EF": lambda c: (0 if c["emg"] else 1, c["ready"], c["id"]),
            "FCFS": lambda c: (c["ready"], c["id"]),
            "SPT": lambda c: (c["dur"], c["ready"], c["id"]),
            "LPT": lambda c: (-c["dur"], c["ready"], c["id"]),
        }[name]
        free = [0.0] * p.K
        sched = []
        for c in sorted(el + dy, key=keyf):
            k = int(np.argmin(free))
            s = max(c["ready"], free[k])
            free[k] = s + c["dur"]
            sched.append((c, k, s))
        return {"sched": sched, "deferred": []}

    seq = {k: list(b["per"][k]) for k in range(p.K)}
    if name in ("IAC-RS", "BDI-RS"):
        for k in range(p.K):
            seq[k] = resequence(seq[k], p, base_start, order, on=True)

    for r in sorted(dy, key=lambda c: c["ready"]):
        if name == "APP":
            ends = {k: (timeline(seq[k])[seq[k][-1]["id"]] + seq[k][-1]["dur"])
                    if seq[k] else 0.0 for k in range(p.K)}
            k = min(ends, key=lambda kk: (ends[kk], kk))
            seq[k] = seq[k] + [r]
            continue

        best = None
        for k in range(p.K):
            if name in ("IAC", "IAC-RS"):
                cand, s = insert_after_current(seq[k], r, p)
            else:                              # BDI / BDI-RS
                cand, s = insert_admissible(seq[k], r, p, base_start)
            if best is None or s < best[1] - 1e-9:
                best = (k, s, cand)
        seq[best[0]] = best[2]

    sched, dropped = [], []
    for k in range(p.K):
        kept, dfr = defer_tail(seq[k], p)
        st = timeline(kept)
        for c in kept:
            sched.append((c, k, st[c["id"]]))
        dropped += dfr
    return {"sched": sched, "deferred": dropped}


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(plan: dict, p: P, base_start: dict) -> dict:
    sched, deferred = plan["sched"], plan["deferred"]
    Wmax = Wtot = 0.0
    fin = [0.0] * p.K
    estart = {}
    for c, k, s in sched:
        fin[k] = max(fin[k], s + c["dur"])
        if c["emg"]:
            w = max(0.0, s - c["ready"])
            Wtot += w
            Wmax = max(Wmax, w)
        else:
            estart[c["id"]] = s
    overrun = sum(max(0.0, f - p.T) for f in fin)
    ot = sum(min(max(0.0, f - p.C), max(p.b, 0.0)) for f in fin)
    lost = sum(c["dur"] for c in deferred)
    work = sum(c["dur"] for c, _, _ in sched)
    elec_done = sum(c["dur"] for c, _, _ in sched if not c["emg"])
    elec_tot = elec_done + lost
    n_emg = sum(1 for c, _, _ in sched if c["emg"])
    n_prompt = sum(1 for c, _, s in sched if c["emg"] and s - c["ready"] <= 60.0)
    delta = sum(abs(s - base_start[cid]) for cid, s in estart.items()
                if cid in base_start)
    dmax, nviol, n = 0.0, 0, 0
    for cid, s in estart.items():
        if cid in base_start:
            n += 1
            d = abs(s - base_start[cid])
            dmax = max(dmax, d)
            if d > p.Delta + 1e-9:
                nviol += 1
    cost = (p.cOT * ot + p.cD * (overrun + lost) + p.cw * Wtot
            + p.cDel * delta)
    return {"Wmax": Wmax, "Wtot": Wtot, "ot": ot, "overrun": overrun,
            "lost": lost, "n_deferred": len(deferred),
            "util": work / (p.K * p.T), "Delta": delta, "dmax": dmax,
            "nviol": nviol, "n_served": n, "cost": cost,
            "elec_done": 100.0 * elec_done / elec_tot if elec_tot > 0 else 100.0,
            "n_emg": n_emg,
            "prompt": 100.0 * n_prompt / n_emg if n_emg else 100.0,
            "cost_full": cost + p.cb * p.K * p.b}


# --------------------------------------------------------------------------- #
# Stage-I benchmarks
# --------------------------------------------------------------------------- #
def load_sample(p: P, n=4000, seed=987) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([sum(c["dur"] for c in gen_dynamic(rng, p)) for _ in range(n)])


def tst_newsvendor(p: P, E: np.ndarray, pooled=True) -> float:
    """Buffer implied by the critical-ratio rule  P(shortfall) = cb/(cD-cOT).
    pooled=True  : the K*b suite buffer is a single pool      (Eq. 2 of the ms)
    pooled=False : the buffer is per OR and cannot be pooled"""
    frac = p.cb / (p.cD - p.cOT)
    if pooled:
        return p.C + np.quantile(E, 1 - frac) / p.K
    return p.C + np.quantile(E / p.K, 1 - frac)


def newsvendor_cost(b_grid, E, p: P):
    out = []
    for b in b_grid:
        B = p.K * b
        ot = np.minimum(E, B).mean()
        de = np.maximum(0.0, E - B).mean()
        out.append(p.cOT * ot + p.cD * de + p.cb * B)
    return np.array(out)


# --------------------------------------------------------------------------- #
# Exact benchmarks
# --------------------------------------------------------------------------- #
def enum_min_wmax(cases, K=1):
    """Exhaustive minimisation of Wmax over all non-preemptive assignments and
    sequences (tiny instances only)."""
    n = len(cases)
    if K == 1:
        if n > 9:
            raise ValueError("n<=9")
        best, bp = float("inf"), None
        for perm in itertools.permutations(cases):
            t, w = 0.0, 0.0
            for c in perm:
                s = max(c["ready"], t)
                t = s + c["dur"]
                if c["emg"]:
                    w = max(w, s - c["ready"])
            if w < best - 1e-12:
                best, bp = w, perm
        return best, list(bp)
    from itertools import product
    best = float("inf")
    for assign in product(range(K), repeat=n):
        split = [[] for _ in range(K)]
        for i, k in enumerate(assign):
            split[k].append(cases[i])
        w = 0.0
        for jobs in split:
            if not jobs:
                continue
            w = max(w, enum_min_wmax(jobs, 1)[0])
        best = min(best, w)
    return best, None


def milp_min_wmax(cases, base_start=None, order=None, Delta=None, T=None,
                  q=None, time_limit=20.0):
    """Exact single-machine minimisation of Wmax by MILP (HiGHS), optionally with
    the per-case variation bound (Delta), the staffed horizon (T) and the locked
    prefix (q).  Returns (Wmax_opt, start_times) or (None, None)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    n = len(cases)
    if n == 0:
        return 0.0, {}
    rel = np.array([c["ready"] for c in cases], float)
    dur = np.array([c["dur"] for c in cases], float)
    M = float(dur.sum() + rel.max() + 500.0)
    idx = {}
    k = n + 1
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
    try:
        res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub),
                   constraints=LinearConstraint(np.array(A), np.array(lo),
                                                np.array(hi)),
                   options={"time_limit": time_limit})
    except Exception:
        return None, None
    if not res.success or res.x is None:
        return None, None
    st = {cases[i]["id"]: float(res.x[i]) for i in range(n)}
    return float(res.fun), st
