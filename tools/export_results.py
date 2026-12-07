#!/usr/bin/env python3
"""Export the series that Figure 6 (fig6_results) plots to assets/results.js for the animated results figure.

Reads the paper repo's CSVs (never writes there) and follows make_figures.py: fig_results, run, branch,
offline_phase, power_xmax, res_power, power_axes, RESULT_TASKS, REWARD_TRAIN_MIN and the fig6 arm styles.
The success values are copied unchanged. Run from anywhere with
    python3 -I tools/export_results.py
"""
import csv
import json
import math
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
PAPER = SITE.parent / "Live-Imitation-Learning-v2"
RESULTS = PAPER / "data" / "results"
OUT = SITE / "assets" / "results.js"

TASKS = ["paper_cutting", "pour_wine", "digital_camera", "match_striking"]          # RESULT_TASKS
TITLE = {"paper_cutting": "Cut paper", "pour_wine": "Pour wine", "digital_camera": "Take a photo",
         "match_striking": "Strike a match"}
LIVE_VARIANTS = ["bc", "idql", "residual_rl"]
REFS = ["hilserl", "expo_ft", "bc_warm"]           # back to front, as fig_results draws them
REWARD_TRAIN_MIN = {"hilserl": 20, "expo_ft": 20}  # reward classifier minutes, already inside prep_min
BLACK, BLUE = "#333333", "#2C6FAD"
STYLE = {"bc_warm": (BLACK, .85), "expo_ft": (BLACK, .52), "hilserl": (BLACK, .25),   # fig_results overrides
         "bc": (BLUE, 1.0), "idql": (BLUE, 1.0), "residual_rl": (BLUE, 1.0)}
RL_SHORT = {"idql": "+ IDQL", "residual_rl": "+ residual RL"}
RL_TAG_COLOR = {"idql": "#7FB2DF", "residual_rl": "#163E6B"}                          # RL_BLUES
PHASE = {"collect": "#E6C77A", "train": "#AECFBD", "reward": "#8A96A3"}
HIGH = 75.0   # "high success" in the paper's results text (63% and 69% on taking a photo are not counted)

rows = list(csv.DictReader(open(RESULTS / "results_master.csv")))
axes = {r["task"]: r for r in csv.DictReader(open(RESULTS / "axes.csv")) if r["figure"] == "default"}
arms_csv = {r["arm"]: r for r in csv.DictReader(open(RESULTS / "arms.csv"))}
scalars = {r["name"]: r for r in csv.DictReader(open(RESULTS / "scalars.csv"))}   # not used by fig6; read for completeness


def num(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def sel(task, arm):
    return [r for r in rows if r["task"] == task and r["arm"] == arm]


def has(task, arm):
    return bool(sel(task, arm))


def colmax(d, c):
    v = [num(r.get(c)) for r in d]
    v = [x for x in v if x is not None]
    return max(v) if v else None


def linspace(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)] if n > 1 else [a]


def run(task, arm):
    """(x, mean success, placeholder) exactly as make_figures.run: points spread evenly from xmin to end_min/xmax."""
    d = sel(task, arm)
    seeds = {}
    for r in d:
        seeds.setdefault(r["seed"], []).append(r)
    ys = [[float(r["success_pct"]) for r in sorted(g, key=lambda r: int(r["point"]))] for g in seeds.values()]
    y = [sum(col) / len(col) for col in zip(*ys)]
    sp = axes[task]
    end = colmax(d, "end_min")
    x = linspace(float(sp["xmin"]), end if end is not None else float(sp["xmax"]), len(y))
    return x, y, any(r["status"] != "measured" for r in d)


def interp(x0, xs, ys):
    for i in range(len(xs) - 1):
        if xs[i] <= x0 <= xs[i + 1]:
            t = (x0 - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def offline_phase(task, arm):
    d = sel(task, arm)
    return colmax(d, "prep_min") or 0.0, colmax(d, "demo_min") or 0.0


def power_xmax(task, arms):
    sp = axes[task]
    span = float(sp["xmax"]) - float(sp["xmin"])
    end = span
    for a in arms:
        if has(task, a):
            p, _ = offline_phase(task, a)
            end = max(end, p + span)
    step = 20 if end > 60 else 10
    return float(math.ceil(end / step) * step)


def r6(v):
    return round(v, 6)


tasks = []
for key in TASKS:
    sp = axes[key]
    xmin = float(sp["xmin"])
    final = {a: run(key, a)[1][-1] for a in LIVE_VARIANTS if has(key, a)}
    best = max(final, key=lambda a: (final[a], a == "bc"))     # fig_results: best final, imitation alone on ties
    # the Live Imitation curve: a residual-RL run is drawn as Live imitation up to switch_min, then the residual
    pieces = []
    if best == "residual_rl":
        x, y, ph = run(key, "bc")
        sw = colmax(sel(key, "residual_rl"), "switch_min")
        keep = [i for i, v in enumerate(x) if v < sw]
        pieces.append({"arm": "bc", "x": [x[i] for i in keep] + [sw], "y": [y[i] for i in keep] + [interp(sw, x, y)],
                       "placeholder": ph})
    x, y, ph = run(key, best)
    sw = colmax(sel(key, best), "switch_min")
    if sw is not None and x[0] < sw <= x[-1]:                  # branch(): keep the part from switch_min on
        keep = [i for i, v in enumerate(x) if v > sw]
        x, y = [sw] + [x[i] for i in keep], [interp(sw, x, y)] + [y[i] for i in keep]
    pieces.append({"arm": best, "x": x, "y": y, "placeholder": ph})

    base = []
    for arm in REFS:
        if not has(key, arm):
            continue
        x, y, ph = run(key, arm)
        p, dm = offline_phase(key, arm)
        policy_end = p - REWARD_TRAIN_MIN.get(arm, 0)
        bars = []
        if dm > 0:
            bars.append({"phase": "collect", "x0": 0.0, "x1": dm})
        if policy_end > dm:
            bars.append({"phase": "train", "x0": dm, "x1": policy_end})
        if p > max(policy_end, dm):
            bars.append({"phase": "reward", "x0": max(policy_end, dm), "x1": p})
        base.append({"arm": arm, "label": arms_csv[arm]["label"], "color": STYLE[arm][0], "alpha": STYLE[arm][1],
                     "x": [v - xmin for v in x], "y": y, "placeholder": ph, "prep_min": p, "demo_min": dm,
                     "bars": bars})
    xm = power_xmax(key, REFS + [best])
    live_end_x, live_end_y = pieces[-1]["x"][-1], pieces[-1]["y"][-1]
    first_online = min(b["prep_min"] for b in base if b["prep_min"] > 0)
    best_base = max(base, key=lambda b: b["y"][-1])
    tasks.append({
        "key": key, "title": TITLE[key],
        "online_axis": {"xmin": xmin, "xmax": float(sp["xmax"]), "xticks": [float(t) for t in sp["xticks"].split()]},
        "power_axis": {"xmax": xm, "xticks": [0.0, float(int(xm / 2)), float(int(xm))]},
        "live": {"variant": best, "label": arms_csv["bc"]["label"], "tag": RL_SHORT.get(best),
                 "tag_color": RL_TAG_COLOR.get(best), "color": BLUE, "alpha": 1.0, "pieces": pieces},
        "baselines": base,
        "derived": {
            "live_end_min": live_end_x, "live_end_success": live_end_y,
            "first_baseline_online_min": first_online,
            "high_before_baselines_online": live_end_y >= HIGH and live_end_x <= first_online,
            "best_baseline": best_base["arm"], "best_baseline_final": best_base["y"][-1],
            "gap_points": live_end_y - best_base["y"][-1],
        },
    })

out = {
    "source": "Live-Imitation-Learning-v2/data/results (results_master.csv, axes.csv, arms.csv); fig6_results in make_figures.py",
    "phases": {"collect": {"label": "Collect demonstrations", "color": PHASE["collect"]},
               "train": {"label": "Train policy offline", "color": PHASE["train"]},
               "reward": {"label": "Train reward classifier", "color": PHASE["reward"]}},
    "legend": [{"arm": "bc", "label": arms_csv["bc"]["label"], "color": BLUE, "alpha": 1.0}] +
              [{"arm": a, "label": arms_csv[a]["label"], "color": STYLE[a][0], "alpha": STYLE[a][1]}
               for a in ["bc_warm", "expo_ft", "hilserl"]],
    "high_success_pct": HIGH,
    "tasks": tasks,
}
OUT.write_text("// Generated by tools/export_results.py from the paper's results CSVs. Do not edit by hand.\n"
               "window.RESULTS = " + json.dumps(out, indent=1) + ";\n")
print("wrote", OUT)
for t in tasks:
    d = t["derived"]
    print(f"{t['key']:15s} live={t['live']['variant']:12s} end {d['live_end_success']:.2f}% at {d['live_end_min']:g} min, "
          f"first baseline online {d['first_baseline_online_min']:g}, high before={d['high_before_baselines_online']}, "
          f"gap {d['gap_points']:+.2f} vs {d['best_baseline']} ({d['best_baseline_final']:.2f}), power xmax {t['power_axis']['xmax']:g}")
