"""Paired statistics for sim_results.csv: each condition vs English and vs Bosnian, resampling scenes,
plus accuracy per colour (where diacritics or Cyrillic change the colour word)."""
import sys

import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "sim_results.csv"
d = pd.read_csv(path)
COND = [c for c in ["en", "bs", "bs_nodiac", "bs_ekav", "bs_cyrl", "fix_hint", "fix_restore", "fix_redi"] if c in set(d.condition)]
rng = np.random.default_rng(0)

for model, m in d.groupby("model"):
    m = m.assign(colour=m.target.str.split("_").str[0], kind=m.target.str.split("_").str[1])
    print(f"\nModel: {model}  ({(m.condition == 'en').sum()} commands, {m.scene.nunique()} scenes)")
    for metric in ["grounded", "success"]:
        p = m.pivot_table(index=["scene", "target"], columns="condition", values=metric).reset_index()
        scenes = p.scene.unique()
        groups = [p[p.scene == s] for s in scenes]
        print(f"\n  {metric}: paired difference, 95% CI from 2000 scene resamples")
        for base in ["en", "bs", "bs_nodiac"]:
            for c in COND:
                if c == base or (base == "bs" and c == "en"):
                    continue
                if base == "bs_nodiac" and not c.startswith("fix"):
                    continue  # recovery: how much of the no-diacritics loss each fix wins back
                diff = (p[c] - p[base]).mean()
                boot = []
                for _ in range(2000):
                    s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                    boot.append((s[c] - s[base]).mean())
                lo, hi = np.percentile(boot, [2.5, 97.5])
                lost = int(((p[base] == 1) & (p[c] == 0)).sum())
                won = int(((p[base] == 0) & (p[c] == 1)).sum())
                flag = "  <- excludes 0" if hi < 0 or lo > 0 else ""
                print(f"    {c:11s} vs {base:9s} {diff:+6.1%}  [{lo:+6.1%}, {hi:+6.1%}]  lost {lost:3d} / won {won:3d}{flag}")
    print("\n  grounding by target colour (n = commands)")
    t = m.pivot_table(index="colour", columns="condition", values="grounded")[COND]
    t.insert(0, "n", m[m.condition == "en"].groupby("colour").size())
    print(t.round(2).to_string())
    print("\n  grounding by object kind")
    t = m.pivot_table(index="kind", columns="condition", values="grounded")[COND]
    t.insert(0, "n", m[m.condition == "en"].groupby("kind").size())
    print(t.round(2).to_string())
