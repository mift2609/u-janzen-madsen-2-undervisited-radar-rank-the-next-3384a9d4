#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads a snapshot of game records from /input/<id>.in and writes a ranked
shortlist of game ids (at most 10, eligible games only: visits < 25,000)
to /output/<id>.out. A logistic model fitted on the 12 public practice
snapshots scores each game's chance of reaching 100,000 total visits
within 30 days; a confidence gate returns an empty list for weeks whose
signal is too weak (weeks where nothing breaks out pass only empty).
Pure stdlib, deterministic, far under the 2 s cap.
"""
import json
import math
import os
import statistics
import sys

MU = [8.06029, 0.0524672, 4.96895, 13.8987, 3.65168, 1.16851, 1.0811, 0.123526, 0.0064206, 4.72752, 4.62482, 4.44536, 0.205903, 5.4628, 3.42128, 9.88995, 0.0492473, 9.1824]
SD = [1.31499, 0.029847, 1.41451, 7.74814, 1.48091, 2.17263, 1.93133, 0.204319, 0.0621187, 1.57101, 1.50224, 1.42948, 0.183199, 4.71219, 1.54052, 1.85915, 0.131951, 0.183168]
W = [-0.0244629, 0.344501, 0.246549, 0.204887, -0.565262, 0.207347, 0.0844897, -0.450754, 0.721084, 0.557236, 0.078853, 0.111617, 0.000114125, -0.161692, -0.0545404, 0.136092, 0.535777, -0.0526871]
B = -4.844657585072459
THRESH = 0.15
GATE = 0.15


def snap_stats(games):
    ratios, levels = [], []
    for g in games:
        dv = g["daily_visits"]
        if len(dv) >= 14:
            a = sum(dv[:7]) / 7.0
            b = sum(dv[-7:]) / 7.0
            ratios.append(math.log((b + 1) / (a + 1)))
        levels.append(math.log1p(g["visits"]))
    drift = statistics.median(ratios) if ratios else 0.0
    level = statistics.median(levels) if levels else 0.0
    return drift, level


def features(g, drift, level):
    dv = [float(v) for v in g["daily_visits"]]
    n = len(dv)
    visits = g["visits"]
    fav = g.get("favorites", 0)
    sess = g.get("avg_session_min", 0) or 0
    age = g.get("days_since_release", 1) or 1
    total14 = sum(dv)
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    first7 = sum(dv[:7]) / 7.0 if n >= 7 else total14 / max(1, n)
    prev7 = sum(dv[-14:-7]) / 7.0 if n >= 14 else first7
    if n >= 3:
        ys = [math.log1p(v) for v in dv]
        xm = (n - 1) / 2.0
        ym = sum(ys) / n
        num = sum((i - xm) * (v - ym) for i, v in enumerate(ys))
        den = sum((i - xm) ** 2 for i in range(n))
        slope = num / den if den else 0.0
    else:
        slope = 0.0
    s3 = [sum(dv[i:i + 3]) / 3.0 for i in range(0, n - 2)]
    if len(s3) >= 3:
        diffs = [math.log1p(s3[i + 1]) - math.log1p(s3[i]) for i in range(len(s3) - 1)]
        rslope = statistics.median(diffs)
    else:
        rslope = slope
    mx = max(dv) if dv else 0.0
    peak_share = mx / total14 if total14 else 0.0
    dsp = (n - 1 - dv.index(mx)) if dv else 0
    need_daily = max(0, 100000 - visits) / 30.0
    r = math.exp(max(-0.15, min(0.15, slope)))
    proj = last7 * sum(r ** t for t in range(30))
    return [
        math.log1p(visits),
        fav / visits if visits else 0.0,
        math.log1p(fav),
        float(sess),
        math.log1p(age),
        math.log((last3 + 1) / (prev7 + 1)),
        math.log((last7 + 1) / (first7 + 1)),
        slope,
        rslope,
        math.log1p(dv[-1] if dv else 0),
        math.log1p(last7),
        math.log1p(total14 / n if n else 0),
        peak_share,
        float(dsp),
        math.log((need_daily + 1) / (last7 + 1)),
        math.log1p(visits + proj),
        drift,
        level,
    ]


def rank_snapshot(snap):
    games = snap["games"]
    drift, level = snap_stats(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = features(g, drift, level)
        z = B + sum(((f[i] - MU[i]) / SD[i]) * W[i] for i in range(len(W)))
        p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        scored.append((g["id"], p))
    if not scored:
        return []
    if max(p for _, p in scored) < GATE:
        return []
    total_p = sum(p for _, p in scored)
    k = max(1, min(10, int(round(total_p)) + 2))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [gid for gid, p in scored if p >= THRESH][:k]


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
