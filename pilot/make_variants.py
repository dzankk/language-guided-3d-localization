"""Generate language variants of the Bosnian commands.

Input:  commands.csv  (columns: id, image, target, en, bs)
Output: commands_variants.csv (one row per command x condition)

Conditions:
  en            English command (written by you)
  bs            Bosnian command (written by you)
  bs_nodiac     Bosnian with diacritics removed (automatic)
  bs_cyrl       Bosnian in Cyrillic (automatic, deterministic)
  bs_ekav       Ekavian version (word list below; flagged rows: CHECK BY HAND)
"""
import csv
import re
import sys

NODIAC = str.maketrans({"č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "dj",
                        "Č": "C", "Ć": "C", "Š": "S", "Ž": "Z", "Đ": "Dj"})

# Latin -> Serbian Cyrillic. Digraphs first.
DIGRAPHS = {"dž": "џ", "Dž": "Џ", "DŽ": "Џ", "lj": "љ", "Lj": "Љ", "LJ": "Љ",
            "nj": "њ", "Nj": "Њ", "NJ": "Њ"}
SINGLE = dict(zip("abvgdđežzijklmnoprstćufhcčš",
                  "абвгдђежзијклмнопрстћуфхцчш"))
SINGLE.update({k.upper(): v.upper() for k, v in SINGLE.items()})

# Ijekavian -> ekavian for words likely in tabletop commands.
# Extend this list for your own commands; rows using the rule fallback are flagged.
EKAV_WORDS = {
    "lijevo": "levo", "lijevi": "levi", "lijeva": "leva", "lijevu": "levu",
    "lijeve": "leve", "lijevom": "levom", "lijevoj": "levoj",
    "bijela": "bela", "bijeli": "beli", "bijelu": "belu", "bijelo": "belo",
    "bijele": "bele", "mlijeko": "mleko", "mlijeka": "mleka",
    "pored": "pored", "ispred": "ispred", "iza": "iza",
    "sredini": "sredini", "mjesto": "mesto", "mjestu": "mestu",
    "vrijeme": "vreme", "lijepa": "lepa", "lijepi": "lepi",
    "bijeloj": "beloj", "bijelom": "belom", "donijeti": "doneti", "donijet": "donet",
    "htjela": "htela", "htio": "hteo", "htjeli": "hteli",
    "kliješta": "klešta", "kliještima": "kleštima", "ljepilo": "lepilo", "ljepila": "lepila",
    "ljepljiva": "lepljiva", "ljepljivu": "lepljivu", "ljepljive": "lepljive",
    "toplomjer": "toplomer", "toplomjera": "toplomera",
    "cijev": "cev", "nije": "nije", "prije": "pre", "dvije": "dve", "gdje": "gde", "uvijek": "uvek",
}


# words with "je" that are NOT jat (stay the same in ekavian); unknown "je" words get flagged
NOT_JAT = {"je", "gdje", "donje", "gornje", "srednje", "ispiranje", "sklapanje", "umivanje",
           "nije", "moje", "tvoje", "svoje", "koje", "njegov", "jest"}


def to_cyrillic(text: str) -> str:
    for lat, cyr in DIGRAPHS.items():
        text = text.replace(lat, cyr)
    return "".join(SINGLE.get(ch, ch) for ch in text)


def to_ekavian(text: str):
    """Return (ekavian_text, needs_check)."""
    needs_check = False
    out = []
    for token in re.findall(r"\w+|\W+", text):
        low = token.lower()
        if low in EKAV_WORDS:
            rep = EKAV_WORDS[low]
            out.append(rep.capitalize() if token[:1].isupper() else rep)
        elif "ije" in low or re.search(r"[bcdfghklmnprstvzčćšžđ]je", low) and low not in NOT_JAT:
            # Unknown word with "ije": could be jat (bijel-) or a case ending (kutije).
            # Keep it unchanged and flag the row for a manual check.
            out.append(token)
            needs_check = True
        else:
            out.append(token)
    return "".join(out), needs_check


def main(src="commands.csv", dst="commands_variants.csv"):
    with open(src, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing = [r["id"] for r in rows if not r.get("bs", "").strip()]
    if missing:
        print(f"Skipping {len(missing)} rows with no Bosnian yet (first: {missing[:3]}).")
    rows = [r for r in rows if r.get("bs", "").strip()]
    out_rows = []
    for r in rows:
        ekav, check = to_ekavian(r["bs"])
        variants = {
            "en": (r["en"], False),
            "bs": (r["bs"], False),
            "bs_nodiac": (r["bs"].translate(NODIAC), False),
            "bs_cyrl": (to_cyrillic(r["bs"]), False),
            "bs_ekav": (ekav, check),
        }
        for cond, (text, flag) in variants.items():
            out_rows.append({"id": r["id"], "image": r["image"],
                             "target": r["target"], "condition": cond,
                             "command": text, "needs_check": int(flag)})
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    n_check = sum(r["needs_check"] for r in out_rows)
    print(f"Wrote {len(out_rows)} rows to {dst}; {n_check} ekavian rows need a manual check.")


if __name__ == "__main__":
    main(*sys.argv[1:])
