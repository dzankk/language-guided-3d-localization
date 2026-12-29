"""Score predictions and print accuracy per condition with 95% bootstrap intervals.

Usage: python analyze.py   (reads predictions.csv and boxes.json)
A prediction is correct if the centre of the predicted box lies inside the target's true box.
Intervals resample whole images, because commands on the same photo are not independent.
"""
import json

import numpy as np
import pandas as pd

ORDER = ["en", "bs", "bs_nodiac", "bs_ekav", "bs_cyrl"]


def score(df, boxes):
    def correct(r):
        if pd.isna(r["x1"]) or r["x1"] == "":
            return 0  # unparseable output counts as a failure
        x1, y1, x2, y2 = boxes[r["image"]][r["target"]]
        cx, cy = (float(r["x1"]) + float(r["x2"])) / 2, (float(r["y1"]) + float(r["y2"])) / 2
        return int(x1 <= cx <= x2 and y1 <= cy <= y2)

    def iou(r):
        if pd.isna(r["x1"]) or r["x1"] == "":
            return 0.0
        a = boxes[r["image"]][r["target"]]
        b = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
        b = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]
        iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = iw * ih
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0
    df = df.copy()
    df["correct"] = df.apply(correct, axis=1)
    df["iou"] = df.apply(iou, axis=1)
    df["acc50"] = (df["iou"] >= 0.5).astype(int)   # standard Acc@0.5 used in grounding papers
    df["parsed"] = df["x1"].notna() & (df["x1"] != "")
    return df


def bootstrap(df, cond, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    images = df["image"].unique()
    per_img = df[df.condition == cond].groupby("image")["correct"].agg(["sum", "count"])
    per_img = per_img.reindex(images).fillna(0)
    accs = []
    for _ in range(n):
        s = per_img.iloc[rng.integers(0, len(images), len(images))]
        accs.append(s["sum"].sum() / max(s["count"].sum(), 1))
    return np.percentile(accs, [2.5, 97.5])


def paired_diff(df, a, b, n=2000, seed=0):
    """Bootstrap CI for accuracy(a) - accuracy(b) on the same commands, resampling images."""
    rng = np.random.default_rng(seed)
    p = df.pivot_table(index=["image", "id"], columns="condition", values="correct").reset_index()
    images = p["image"].unique()
    groups = {img: p[p.image == img] for img in images}
    diffs = []
    for _ in range(n):
        s = pd.concat([groups[images[i]] for i in rng.integers(0, len(images), len(images))])
        diffs.append(s[a].mean() - s[b].mean())
    return float(p[a].mean() - p[b].mean()), np.percentile(diffs, [2.5, 97.5])


def main(pred="predictions.csv", box_file="boxes.json"):
    boxes = json.load(open(box_file, encoding="utf-8"))
    df = score(pd.read_csv(pred, dtype={"id": str}), boxes)
    for model, d in df.groupby("model"):
        print(f"\nModel: {model}   ({d['image'].nunique()} images, {d['id'].nunique()} commands)")
        print(f"{'condition':12s} {'acc':>6s}   95% CI          Acc@0.5  parsed  median s")
        for cond in [c for c in ORDER if c in set(d.condition)]:
            dc = d[d.condition == cond]
            lo, hi = bootstrap(d, cond)
            print(f"{cond:12s} {dc.correct.mean():6.1%}   [{lo:5.1%}, {hi:5.1%}]   "
                  f"{dc.acc50.mean():6.1%}  {dc.parsed.mean():5.0%}   {dc.seconds.median():5.2f}")
        print("\nPaired differences vs English (negative = worse than English):")
        for cond in [c for c in ORDER[1:] if c in set(d.condition)]:
            diff, (lo, hi) = paired_diff(d, cond, "en")
            flag = "  <- interval excludes 0" if hi < 0 or lo > 0 else ""
            print(f"  {cond:12s} {diff:+6.1%}  [{lo:+6.1%}, {hi:+6.1%}]{flag}")
    df.to_csv("scored.csv", index=False)
    print("\nPer-command results saved to scored.csv (look at the failures by hand).")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
