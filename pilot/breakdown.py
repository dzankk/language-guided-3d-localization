"""Break the pilot results down by phenomenon. Run after analyze.py (reads scored.csv, commands.csv)."""
import re

import numpy as np
import pandas as pd

d = pd.read_csv("scored.csv", dtype={"id": str})
c = pd.read_csv("commands.csv", dtype={"id": str})
bs = dict(zip(c.id, c.bs))
groups = {
    "colour word with č/ć/š/ž": r"\b(žut|smeđ|ljubičast|crno-žut|žućkast)",
    "object name with č/ć/š/ž": r"(kliješt|čunj|šrafciger|četkic|kišobran|deterdžent|narandž|makaz|žičan)",
    "any č/ć/š/ž/đ": r"[čćšžđ]",
    "no diacritics at all": r"^[^čćšžđ]*$",
    "gore/dole/gornja/donja": r"\b(gore|dole|odozgo|odozdo|gornj|donj)",
    "lijevo/desno": r"\b(lijev|desn)",
}
p = d.pivot_table(index="id", columns="condition", values="correct")
p["distractor"] = p.index.map(dict(zip(c.id, c.has_distractor)))
print(f"{'group':28s} {'n':>3s}   en    bs  nodiac  ekav  cyrl")
rows = [("all", p)] + [(g, p[[bool(re.search(rx, str(bs[i]))) for i in p.index]]) for g, rx in groups.items()]
rows += [("look-alike object present", p[p.distractor == 1]), ("no look-alike", p[p.distractor == 0])]
for name, s in rows:
    print(f"{name:28s} {len(s):3d}  " + "  ".join(f"{s[k].mean():4.0%}" for k in ["en", "bs", "bs_nodiac", "bs_ekav", "bs_cyrl"]))

# The diacritics effect itself: Bosnian with vs without diacritics, same commands.
lost = p[(p.bs == 1) & (p.bs_nodiac == 0)].index
gained = p[(p.bs == 0) & (p.bs_nodiac == 1)].index
rng = np.random.default_rng(0)
diff = p.bs_nodiac - p.bs
boot = [diff.iloc[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
print(f"\nnodiac vs bs: {diff.mean():+.1%}  95% CI [{np.percentile(boot, 2.5):+.1%}, {np.percentile(boot, 97.5):+.1%}]")
print(f"right with diacritics, wrong without: {len(lost)}   the reverse: {len(gained)}")
print("\nCommands broken by removing diacritics:")
for i in lost:
    print(f"  {i}  {bs[i]}")
print("\nCommands English gets right but Bosnian (with diacritics) gets wrong:")
for i in p[(p.en == 1) & (p.bs == 0)].index:
    print(f"  {i}  {bs[i]}")
