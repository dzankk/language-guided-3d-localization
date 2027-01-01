"""Analysis of ocid_results.csv, as pre-registered on 2026-12-31 (see the project doc).

Primary: five paired comparisons on acc50, bootstrap over scenes (2,000 draws), Holm-corrected.
  H1a bs_nodiac vs bs        on descriptions whose Bosnian text has a diacritic
  H1b hr_nodiac vs hr        on descriptions whose Croatian text has a diacritic
  H2a bs_redi_hr vs bs_nodiac  same subset as H1a
  H2b hr_redi_hr vs hr_nodiac  same subset as H1b
  H3  sr_cyrl vs bs          all descriptions
Secondary (uncorrected): each standard vs en, REDI sr, synonyms, the same on hit and ok3d,
breakdowns by OCID subset and description type, 3D error, exact diacritic restoration.

    python ocid_analyze.py [ocid_results.csv]
"""
import re
import sys

import numpy as np
import pandas as pd

N_BOOT = 2000
PRIMARY = [("H1a no diacritics, Bosnian", "bs_nodiac", "bs", "diac_bs"),
           ("H1b no diacritics, Croatian", "hr_nodiac", "hr", "diac_hr"),
           ("H2a REDI (hr) recovers, Bosnian", "bs_redi_hr", "bs_nodiac", "diac_bs"),
           ("H2b REDI (hr) recovers, Croatian", "hr_redi_hr", "hr_nodiac", "diac_hr"),
           ("H3  Cyrillic vs Bosnian", "sr_cyrl", "bs", None)]
SECONDARY = [("Bosnian vs English", "bs", "en", None),
             ("Croatian vs English", "hr", "en", None),
             ("Serbian (Cyrillic) vs English", "sr_cyrl", "en", None),
             ("Croatian vs Bosnian", "hr", "bs", None),
             ("REDI (sr) recovers, Bosnian", "bs_redi_sr", "bs_nodiac", "diac_bs"),
             ("REDI (hr) vs correct Bosnian", "bs_redi_hr", "bs", "diac_bs"),
             ("REDI (hr) vs correct Croatian", "hr_redi_hr", "hr", "diac_hr")]
ORDER = ["en", "bs", "hr", "sr_cyrl", "bs_nodiac", "hr_nodiac", "bs_redi_hr", "hr_redi_hr", "bs_redi_sr"]
METRICS = ["acc50", "hit", "ok3d"]


def paired(p, c, base, rng):
    """Mean difference c - base, 95% CI and two-sided p, resampling whole scenes."""
    q = p[[c, base, "scene_path"]].dropna()
    d = (q[c] - q[base]).to_numpy()
    codes, scenes = pd.factorize(q["scene_path"])
    sums = np.bincount(codes, weights=d)
    cnts = np.bincount(codes)
    idx = rng.integers(0, len(scenes), (N_BOOT, len(scenes)))
    boot = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pval = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    lost = int(((q[base] == 1) & (q[c] == 0)).sum())
    won = int(((q[base] == 0) & (q[c] == 1)).sum())
    return d.mean(), lo, hi, pval, lost, won, len(q)


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def report(title, comps, p, rng, correct=False):
    comps = [x for x in comps if x[1] in p and x[2] in p]
    if not comps:
        return
    rows = []
    for name, c, b, subset in comps:
        q = p[p[subset]] if subset else p
        rows.append((name, *paired(q, c, b, rng)))
    adj = holm([r[4] for r in rows]) if correct else [None] * len(rows)
    print(f"\n  {title}")
    for (name, diff, lo, hi, pv, lost, won, n), pa in zip(rows, adj):
        sig = (pa if pa is not None else pv) < 0.05
        ptxt = f"p={pv:.4f}" + (f" Holm={pa:.4f}" if pa is not None else "")
        print(f"    {name:34s} n={n:5d}  {diff:+6.1%} [{lo:+6.1%}, {hi:+6.1%}]  "
              f"lost {lost:4d} / won {won:4d}  {ptxt}{'  *' if sig else ''}")


def description_type(en):
    s = en.lower()
    if " of the " in s or re.search(r"\b(behind|in front of) the ", s):
        return "relative to another object"
    if re.search(r"\b(left|right|front|rear|top|bottom|up side|down side)\b", s):
        return "position in the scene"
    return "attributes only"


def main(path="ocid_results.csv"):
    d = pd.read_csv(path, dtype={"id": str}, keep_default_na=False, na_values=[""])
    rng = np.random.default_rng(0)
    base = d[d.condition != "bs_syn"]
    syn = d[d.condition == "bs_syn"]

    text = base.pivot_table(index="id", columns="condition", values="text", aggfunc="first")
    info = base.drop_duplicates("id").set_index("id")[["scene_path", "sub_dataset", "class"]]
    info["diac_bs"] = text["bs"] != text["bs_nodiac"]
    info["diac_hr"] = text["hr"] != text["hr_nodiac"]
    info["type"] = text["en"].map(description_type)
    conds = [c for c in ORDER if c in text.columns]

    print(f"{len(info)} descriptions, {info.scene_path.nunique()} scenes, conditions: {', '.join(conds)}")
    print(f"with a diacritic: Bosnian {info.diac_bs.sum()}, Croatian {info.diac_hr.sum()}")
    missing = (base.groupby("id").condition.nunique() < len(conds)).sum()
    if missing:
        print(f"WARNING: {missing} descriptions do not have every condition yet (run unfinished?)")

    print("\nAccuracy per condition")
    tab = pd.DataFrame({m: base.groupby("condition")[m].mean() for m in METRICS}).reindex(conds)
    print((tab * 100).round(1).to_string())

    for metric in METRICS:
        p = base.pivot_table(index="id", columns="condition", values=metric, aggfunc="first")
        p = p.join(info)
        print(f"\n== {metric} ==")
        report("PRIMARY (pre-registered, Holm-corrected)", PRIMARY, p, rng, correct=True)
        report("secondary (uncorrected)", SECONDARY, p, rng)

    p = base.pivot_table(index="id", columns="condition", values="acc50", aggfunc="first").join(info)
    for by in ["sub_dataset", "type"]:
        print(f"\nacc50 by {by} (n = descriptions)")
        t = p.groupby(by)[conds].mean() * 100
        t.insert(0, "n", p.groupby(by).size())
        print(t.round(1).to_string())

    print("\n3D error (cm) when the box centre is on the right object (hit = 1)")
    h = base[(base.hit == 1) & base.err3d_cm.notna()]
    print(h.groupby("condition").err3d_cm.describe(percentiles=[.5, .9])[["count", "50%", "90%"]]
          .reindex(conds).round(2).to_string())

    print("\nDiacritics restored exactly (REDI output == text with diacritics)")
    for c, ref, sub in [("bs_redi_hr", "bs", "diac_bs"), ("bs_redi_sr", "bs", "diac_bs"),
                        ("hr_redi_hr", "hr", "diac_hr")]:
        if c in text:
            m = info[sub]
            print(f"  {c:11s} {(text.loc[m, c] == text.loc[m, ref]).mean():.1%} of {m.sum()}")

    if len(syn):
        # A synonym can replace the object the robot should find (target, nominative, first noun
        # phrase) or the object it is located against (reference, genitive). The nominative form
        # only appears in the text when the synonym replaced the target.
        def role(r):
            return "target" if re.search(rf"(?i)(^|\W){re.escape(r.synonym)}(\W|$)", r.text) else "reference"
        bs = base[base.condition == "bs"].set_index("id")["acc50"]
        s = syn.assign(main=syn.id.map(bs), scene_path=syn.id.map(info.scene_path),
                       role=syn.apply(role, axis=1)).dropna(subset=["main"]).rename(columns={"acc50": "syn"})
        print("\nBosnian synonyms vs the main word (acc50, same descriptions, paired over scenes; uncorrected)")
        print("  all synonyms pooled:")
        for r, g in [("target", s[s.role == "target"]), ("reference", s[s.role == "reference"])]:
            if g.empty:
                continue
            diff, lo, hi, pv, lost, won, n = paired(g, "syn", "main", rng)
            print(f"    {r:9s} n={n:5d}  main {g.main.mean():.1%}  synonym {g.syn.mean():.1%}  "
                  f"{diff:+6.1%} [{lo:+6.1%}, {hi:+6.1%}]  p={pv:.4f}")
        rows = []
        for (word, r), g in s.groupby(["synonym", "role"]):
            if len(g) < 10:
                continue
            diff, lo, hi, pv, lost, won, n = paired(g, "syn", "main", rng)
            rows.append((word, r, n, g.main.mean(), g.syn.mean(), diff, lo, hi, pv))
        out = pd.DataFrame(rows, columns=["synonym", "replaces", "n", "main", "synonym acc", "diff",
                                          "lo", "hi", "p"]).sort_values(["replaces", "diff"])
        for col in ["main", "synonym acc", "diff", "lo", "hi"]:
            out[col] = (out[col] * 100).round(1)
        print("  per synonym (at least 10 descriptions):")
        print(out.round({"p": 4}).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
