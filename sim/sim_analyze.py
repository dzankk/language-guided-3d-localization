"""Paired statistics for sim_results.csv, resampling scenes (2000 bootstrap draws).

Pilot design (v1): every condition vs English and vs Bosnian, fixes vs no diacritics.
BiH design: the pre-registered primary comparisons (Holm-corrected), then secondary ones.
Also: grounding per colour and per object kind.

    python sim_analyze.py [results.csv]
"""
import sys

import numpy as np
import pandas as pd

# (name, condition, baseline) -- written down before the confirmation run
PRIMARY = [("H1a missing diacritics, Bosnian", "bs_nodiac", "bs"),
           ("H1b missing diacritics, Croatian", "hr_nodiac", "hr"),
           ("H2a REDI (hr lexicon) recovers, Bosnian", "bs_redi_hr", "bs_nodiac"),
           ("H2b REDI (hr lexicon) recovers, Croatian", "hr_redi_hr", "hr_nodiac"),
           ("H3  Cyrillic vs Latin, same words", "sr_cyrl", "bs")]
SECONDARY = [("REDI hr vs correct Bosnian", "bs_redi_hr", "bs"),
             ("REDI hr vs correct Croatian", "hr_redi_hr", "hr"),
             ("REDI sr recovers, Bosnian", "bs_redi_sr", "bs_nodiac"),
             ("REDI sr recovers, Croatian", "hr_redi_sr", "hr_nodiac"),
             ("Bosnian vs English", "bs", "en"),
             ("Croatian vs English", "hr", "en"),
             ("Serbian (Cyrillic) vs English", "sr_cyrl", "en"),
             ("Croatian vs Bosnian", "hr", "bs")]
V1 = [("bs vs en", "bs", "en"), ("bs_nodiac vs en", "bs_nodiac", "en"), ("bs_ekav vs en", "bs_ekav", "en"),
      ("bs_cyrl vs en", "bs_cyrl", "en"), ("bs_nodiac vs bs", "bs_nodiac", "bs"),
      ("bs_ekav vs bs", "bs_ekav", "bs"), ("bs_cyrl vs bs", "bs_cyrl", "bs")] + \
     [(f"{f} vs {b}", f, b) for f in ["fix_hint", "fix_restore", "fix_redi"] for b in ["en", "bs", "bs_nodiac"]]
ORDER = ["en", "bs", "hr", "sr_cyrl", "bs_nodiac", "hr_nodiac", "bs_redi_hr", "bs_redi_sr", "hr_redi_hr",
         "hr_redi_sr", "bs_ekav", "bs_cyrl", "fix_hint", "fix_restore", "fix_redi"]


def paired(p, groups, c, base, rng, n=2000):
    diff = (p[c] - p[base]).mean()
    boot = np.empty(n)
    for i in range(n):
        s = pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        boot[i] = (s[c] - s[base]).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pval = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))  # two-sided bootstrap p
    lost = int(((p[base] == 1) & (p[c] == 0)).sum())
    won = int(((p[base] == 0) & (p[c] == 1)).sum())
    return diff, lo, hi, pval, lost, won


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def report(title, comps, p, groups, rng, correct=False):
    comps = [c for c in comps if c[1] in p and c[2] in p]
    if not comps:
        return
    rows = [(name, *paired(p, groups, c, b, rng)) for name, c, b in comps]
    adj = holm([r[4] for r in rows]) if correct else [None] * len(rows)
    print(f"\n  {title}")
    for (name, diff, lo, hi, pv, lost, won), pa in zip(rows, adj):
        sig = (pa if pa is not None else pv) < 0.05
        ptxt = f"p={pv:.3f}" + (f" Holm={pa:.3f}" if pa is not None else "")
        print(f"    {name:42s} {diff:+6.1%} [{lo:+6.1%}, {hi:+6.1%}]  lost {lost:3d} / won {won:3d}  "
              f"{ptxt}{'  *' if sig else ''}")


def main(path="sim_results.csv"):
    d = pd.read_csv(path)
    rng = np.random.default_rng(0)
    for model, m in d.groupby("model"):
        m = m.assign(colour=m.target.str.split("_").str[0], kind=m.target.str.split("_").str[1])
        conds = [c for c in ORDER if c in set(m.condition)]
        bih = "hr" in conds
        print(f"\nModel: {model}  ({(m.condition == 'en').sum()} commands, {m.scene.nunique()} scenes, "
              f"design {'BiH' if bih else 'v1'})")
        for metric in ["grounded", "success"]:
            p = m.pivot_table(index=["scene", "target"], columns="condition", values=metric).reset_index()
            groups = [g for _, g in p.groupby("scene")]
            print(f"\n== {metric} ==")
            if bih:
                report("PRIMARY (pre-registered, Holm-corrected)", PRIMARY, p, groups, rng, correct=True)
                report("secondary (uncorrected, exploratory)", SECONDARY, p, groups, rng)
            else:
                report("paired differences", V1, p, groups, rng)
        for by in ["colour", "kind"]:
            print(f"\n  grounding by target {by} (n = commands)")
            t = m.pivot_table(index=by, columns="condition", values="grounded")[conds]
            t.insert(0, "n", m[m.condition == "en"].groupby(by).size())
            print(t.round(2).to_string())
        r = m[m["restored_exact"].notna()] if "restored_exact" in m else m.iloc[0:0]
        if len(r):
            print("\n  diacritics restored exactly:")
            print(r.groupby("condition").restored_exact.mean().round(2).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
