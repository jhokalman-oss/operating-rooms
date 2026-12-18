"""slack.py -- does the Delta_max cap survive idle time?

Two experiments.

Panel A: end-of-day slack.  For elective loads 1.00, 0.95, 0.90, 0.85 the room is
booked to a fraction of capacity, so the idle time sits *after* the elective
list.  We measure, per room and day, the emergency work served ahead of the
elective queue (A) and test A <= Delta_max.

Panel B: preceding slack.  A single room opens g minutes late, so there is g
minutes of idle time *before* the first elective.  The same measurement tests
whether the cap relaxes to Delta_max + g.

A is defined exactly as in Proposition 3: the total duration of the dynamic
cases that are sequenced before the last elective of the room.
"""
import csv
import os

import numpy as np

from model import P, baseline, timeline, _lognormal
from model_infor import P2, gen_day2, run_any

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
P0 = P2(T=690.0, Delta=150.0)


def admitted_ahead(plan, p):
    """Per room: total duration of dynamic cases placed before the last elective."""
    per = {}
    for c, k, s in plan["sched"]:
        per.setdefault(k, []).append((s, c))
    out = {}
    for k, rows in per.items():
        rows.sort(key=lambda r: r[0])
        elecs = [i for i, (_, c) in enumerate(rows) if not c["emg"]]
        if not elecs:
            continue
        last = elecs[-1]
        out[k] = sum(c["dur"] for _, c in rows[:last] if c["emg"])
    return out


def panel_a(nseed=40, days=5):
    rows = []
    for load in (1.00, 0.95, 0.90, 0.85):
        p = P2(**{**P0.__dict__, "elec_load": load})
        A, over, n = [], 0, 0
        for s in range(nseed):
            rng = np.random.default_rng(4000 + s)
            for d in range(days):
                day = gen_day2(rng, p, weekday=d)
                b = baseline(day["el"], p)
                plan = run_any("BDI", day, p)
                for k, a in admitted_ahead(plan, p).items():
                    A.append(a)
                    n += 1
                    if a > p.Delta + 1e-6:
                        over += 1
        rows.append({"panel": "A", "setting": f"elective load {load:.2f}",
                     "idle_min": round(480 * (1 - load), 1),
                     "mean_admitted_min": round(float(np.mean(A)), 1),
                     "max_admitted_min": round(float(np.max(A)), 1),
                     "cap_min": p.Delta,
                     "share_over_cap_pct": round(100 * over / n, 2),
                     "rooms": n})
    return rows


def panel_b(nseed=300):
    """Single room opening late: g minutes of idle before the first elective."""
    rows = []
    for g in (0, 30, 60, 90):
        over, A, adm = 0, [], 0
        for s in range(nseed):
            rng = np.random.default_rng(7000 + s)
            # elective list booked to the regular day
            el, acc = [], 0.0
            while acc < 480 - 1e-6:
                dur = min(max(15.0, _lognormal(rng, 90, 0.55)), 480 - acc)
                el.append({"id": f"e{len(el)}", "or": 0, "ready": float(g),
                           "dur": dur, "emg": False})
                acc += dur
            base = timeline(el, t0=0.0)
            seq = list(el)
            dyn = []
            for i in range(int(rng.poisson(2.2))):
                dyn.append({"id": f"r{i}", "or": None,
                            "ready": float(rng.uniform(30, 480)),
                            "dur": max(10.0, float(rng.exponential(120))),
                            "emg": True})
            for r in sorted(dyn, key=lambda c: c["ready"]):
                placed = False
                for j in range(len(seq) + 1):
                    cand = seq[:j] + [r] + seq[j:]
                    st = timeline(cand, t0=0.0)
                    if all(abs(st[c["id"]] - base[c["id"]]) <= 150 + 1e-6
                           for c in seq if not c["emg"]):
                        seq = cand
                        placed = True
                        break
                if not placed:
                    seq = seq + [r]
            st = timeline(seq, t0=0.0)
            last_e = max(i for i, c in enumerate(seq) if not c["emg"])
            a = sum(c["dur"] for c in seq[:last_e] if c["emg"])
            A.append(a)
            adm += 1
            if a > 150 + g + 1e-6:
                over += 1
        rows.append({"panel": "B", "setting": f"room opens {g} min late",
                     "idle_min": g, "mean_admitted_min": round(float(np.mean(A)), 1),
                     "max_admitted_min": round(float(np.max(A)), 1),
                     "cap_min": 150 + g,
                     "share_over_cap_pct": round(100 * over / adm, 2),
                     "rooms": adm})
    return rows


def panel_c():
    """Constructed instances: does preceding idle let the cap be exceeded?"""
    rows = []
    cases = [(0, 10, 140), (0, 10, 170), (120, 10, 170), (120, 10, 220),
             (120, 10, 280)]
    for g, a, pdur in cases:
        el = [{"id": f"e{i}", "or": 0, "ready": float(g), "dur": 100.0,
               "emg": False} for i in range(5)]
        base = timeline(el, t0=0.0)
        r = {"id": "r0", "or": None, "ready": float(a), "dur": float(pdur),
             "emg": True}
        seq = list(el)
        admitted = False
        for j in range(len(seq) + 1):
            cand = seq[:j] + [r] + seq[j:]
            st = timeline(cand, t0=0.0)
            if all(abs(st[c["id"]] - base[c["id"]]) <= 150 + 1e-6 for c in el):
                seq, admitted = cand, True
                break
        st = timeline(seq, t0=0.0)
        last_e = max(i for i, c in enumerate(seq) if not c["emg"])
        A = sum(c["dur"] for c in seq[:last_e] if c["emg"])
        disp = max(abs(st[c["id"]] - base[c["id"]]) for c in el)
        rows.append({"panel": "C",
                     "setting": f"gap {g} min, arrival {a} min, case {pdur} min",
                     "idle_min": g, "mean_admitted_min": round(A, 1),
                     "max_admitted_min": round(A, 1), "cap_min": 150 + g,
                     "share_over_cap_pct": "" if admitted else "refused",
                     "rooms": 1})
        print(f"   g={g} a={a} p={pdur}: admitted={admitted} A={A:.0f} "
              f"disp={disp:.0f}")
    return rows


def main():
    rows = panel_a() + panel_b() + panel_c()
    with open(os.path.join(OUT, "t17_slack.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r)
    print("wrote t17_slack.csv")


if __name__ == "__main__":
    main()
