"""Translate OCID-Ref referring expressions into Bosnian, Croatian and Serbian.

The lexicon is the Sheet "OCID-Ref prijevodni leksikon" downloaded as .xlsx
(sheets Predmeti, Osobine, Odnosi). OCID-Ref expressions are template-made:
    The <ATT...> <OBJ> <RELATION> [the <ATT...> <OBJ2>].
so every expression can be rebuilt word by word from the lexicon.

Output conditions per expression:
    en, bs, hr, sr (Latin, as typed in the lexicon), sr_cyrl,
    bs_nodiac, hr_nodiac (diacritics stripped as people type without them)

Usage:
    python build_bcms.py --lexicon leksikon.xlsx --expressions test_expressions.json --out test_bcms.jsonl
    python build_bcms.py --lexicon leksikon.xlsx --selftest patterns.csv
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter

import openpyxl

STANDARDS = ["bs", "hr", "sr"]
SOFT = ("č", "ć", "đ", "j", "š", "ž", "lj", "nj", "dž")
COLOURS_KIND = "boja"


# ---------- lexicon ----------
def load_lexicon(path):
    wb = openpyxl.load_workbook(path, data_only=True)

    def rows(name):
        ws = wb[name]
        it = ws.iter_rows(values_only=True)
        header = [str(h).strip() if h else "" for h in next(it)]
        header[0] = "EN"          # first column is always the English key, whatever its title says
        for r in it:
            if r and r[0]:
                yield dict(zip(header, r))

    nouns = {}
    for r in rows("Predmeti"):
        key = clean_key(r["EN"])
        entry = {}
        for s, (nom, gen, rod) in {
            "bs": ("BS nominativ", "BS genitiv", "BS rod"),
            "hr": ("HR nominativ", "HR genitiv", "HR rod"),
            "sr": ("SR nominativ (latinica)", "SR genitiv", "SR rod"),
        }.items():
            entry[s] = {"nom": r[nom].strip(), "gen": r[gen].strip(), "rod": r[rod].strip()}
        syn = r.get("BS sinonimi (nom, gen, rod; ...)") or ""
        entry["bs_syn"] = []
        for part in [p.strip() for p in str(syn).split(";") if p.strip()]:
            nom, gen, rod = [x.strip() for x in part.split(",")]
            entry["bs_syn"].append({"nom": nom, "gen": gen, "rod": rod})
        nouns[key] = entry
    # spellings that OCID-Ref uses for the same item
    for a, b in [("glue stick", "glue_stick"), ("power drill", "power_drill")]:
        nouns[a] = nouns[b]

    adjs = {}
    for r in rows("Osobine"):
        key = clean_key(r["EN"])
        adjs[key] = {
            "kind": (r["Vrsta"] or "").strip(),
            "bs": r["BS (m. rod, jd.)"].strip(),
            "hr": r["HR (m. rod, jd.)"].strip(),
            "sr": r["SR (m. rod, jd.)"].strip(),
        }

    rels = {}
    for r in rows("Odnosi"):
        key = r["EN"].strip().lower()
        rels[key] = {
            "binary": (r["Drugi predmet?"] or "").strip() == "da",
            "bs": (r["BS fraza"] or "").strip(),
            "hr": (r["HR fraza"] or "").strip(),
            "sr": (r["SR fraza"] or "").strip(),
        }
    return nouns, adjs, rels


def clean_key(s):
    """'orange (voće)' -> 'orange'; keep OCID-Ref spelling otherwise."""
    return re.sub(r"\s*\(.*?\)\s*$", "", str(s)).strip().lower()


# ---------- grammar ----------
def adj_form(m_nom, rod, case):
    """Inflect a definite adjective given in m. sg. nominative (plavi)."""
    if not m_nom.endswith("i"):          # bordo, bež, roze, lila ... do not change
        return m_nom
    stem = m_nom[:-1]
    soft = stem.endswith(SOFT)
    if case == "nom":
        return {"m": m_nom, "ž": stem + "a", "s": stem + ("e" if soft else "o")}[rod]
    if case == "gen":
        return {"m": stem + ("eg" if soft else "og"), "ž": stem + "e",
                "s": stem + ("eg" if soft else "og")}[rod]
    raise ValueError(case)


def compound_first(m_nom):
    """First colour of a pair: žuti -> žuto (žuto-bijela)."""
    return m_nom[:-1] + "o" if m_nom.endswith("i") else m_nom


def noun_phrase(att_keys, noun_key, std, case, nouns, adjs, override=None):
    n = override or nouns[noun_key][std]
    rod = n["rod"]
    words = []
    i = 0
    while i < len(att_keys):
        a = att_keys[i]
        if a == "dark":                               # dark red -> tamnocrveni
            nxt = adjs[att_keys[i + 1]][std]
            words.append(adj_form("tamno" + nxt, rod, case))
            i += 2
            continue
        cur = adjs[a]
        nxt = adjs.get(att_keys[i + 1]) if i + 1 < len(att_keys) else None
        if cur["kind"] == COLOURS_KIND and nxt and nxt["kind"] == COLOURS_KIND:
            words.append(compound_first(cur[std]) + "-" + adj_form(nxt[std], rod, case))
            i += 2
            continue
        words.append(adj_form(cur[std], rod, case))
        i += 1
    words.append(n[case])
    return " ".join(words)


# ---------- parsing the English template ----------
def build_parser(rels):
    keys = sorted((k for k in rels if not k.startswith("(")), key=len, reverse=True)
    alt = "|".join(re.escape(k) for k in keys)
    # unary relations end the sentence; binary ones are followed by "the <np>"
    return re.compile(rf"^the (?P<np1>.+?)(?: (?P<rel>{alt}))?(?: the (?P<np2>.+?))?\.?$")


def split_np(np, nouns, adjs):
    """Last word (or two-word noun) is the object, everything before it is attributes."""
    toks = np.split()
    if len(toks) >= 2 and " ".join(toks[-2:]) in nouns:
        noun, atts = " ".join(toks[-2:]), toks[:-2]
    else:
        noun, atts = toks[-1], toks[:-1]
    if noun not in nouns:
        raise KeyError(f"unknown object '{noun}'")
    for a in atts:
        if a not in adjs:
            raise KeyError(f"unknown attribute '{a}'")
    return atts, noun


def translate(sentence, nouns, adjs, rels, parser):
    s = " ".join(sentence.strip().lower().split())
    m = parser.match(s)
    if not m:
        raise ValueError("no template match")
    rel_key = m.group("rel")
    np1 = m.group("np1")
    np2 = m.group("np2")
    rel = rels[rel_key] if rel_key else None
    if rel and rel["binary"] != bool(np2):
        raise ValueError(f"relation '{rel_key}' and second object do not agree")
    atts1, obj1 = split_np(np1, nouns, adjs)
    size_adj = None
    if rel_key in ("in little size", "in big size"):
        size_adj = "little" if "little" in rel_key else "big"
        atts1 = [size_adj] + atts1
        rel = None
    if np2:
        atts2, obj2 = split_np(np2, nouns, adjs)

    out = {}
    for std in STANDARDS:
        parts = [noun_phrase(atts1, obj1, std, "nom", nouns, adjs)]
        if rel:
            parts.append(rel[std])
        if np2:
            parts.append(noun_phrase(atts2, obj2, std, "gen", nouns, adjs))
        text = " ".join(parts)
        out[std] = text[0].upper() + text[1:] + "."
    # secondary condition: each Bosnian synonym of each object, one at a time
    syn = []
    for slot, (atts, obj) in enumerate([(atts1, obj1)] + ([(atts2, obj2)] if np2 else [])):
        for alt in nouns[obj]["bs_syn"]:
            p1 = noun_phrase(atts1, obj1, "bs", "nom", nouns, adjs, alt if slot == 0 else None)
            parts = [p1] + ([rel["bs"]] if rel else [])
            if np2:
                parts.append(noun_phrase(atts2, obj2, "bs", "gen", nouns, adjs, alt if slot == 1 else None))
            t = " ".join(parts)
            syn.append({"object": obj, "synonym": alt["nom"], "text": t[0].upper() + t[1:] + "."})
    out["bs_syn"] = syn
    out["sr_cyrl"] = to_cyrillic(out["sr"])
    out["bs_nodiac"] = strip_diacritics(out["bs"])
    out["hr_nodiac"] = strip_diacritics(out["hr"])
    return out


# ---------- scripts ----------
DIAC = str.maketrans({"č": "c", "ć": "c", "š": "s", "ž": "z", "Č": "C", "Ć": "C",
                      "Š": "S", "Ž": "Z"})


def strip_diacritics(t):
    return t.replace("đ", "dj").replace("Đ", "Dj").translate(DIAC)


LAT2CYR = [("dž", "џ"), ("Dž", "Џ"), ("lj", "љ"), ("Lj", "Љ"), ("nj", "њ"), ("Nj", "Њ")]
SINGLE = dict(zip("abvgdđežzijklmnoprstćufhcčš", "абвгдђежзијклмнопрстћуфхцчш"))
SINGLE.update({k.upper(): v.upper() for k, v in list(SINGLE.items())})
# loanwords where the letter pair is not one sound
NO_DIGRAPH = {"injekcija"}


def to_cyrillic(t):
    out = []
    for word in re.split(r"(\W+)", t):
        if word.lower() in NO_DIGRAPH:
            out.append("".join(SINGLE.get(c, c) for c in word))
            continue
        for a, b in LAT2CYR:
            word = word.replace(a, b)
        out.append("".join(SINGLE.get(c, c) for c in word))
    return "".join(out)


# ---------- main ----------
def iter_expressions(path):
    data = json.load(open(path, encoding="utf-8"))
    items = data.items() if isinstance(data, dict) else enumerate(data)
    for k, v in items:
        yield k, v


TEXT_KEYS = ("sentence", "expression", "refexp", "text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--expressions")
    ap.add_argument("--out")
    ap.add_argument("--selftest", help="patterns.csv: translate every example and print them")
    args = ap.parse_args()

    nouns, adjs, rels = load_lexicon(args.lexicon)
    parser = build_parser(rels)

    if args.selftest:
        bad = 0
        for r in csv.DictReader(open(args.selftest, encoding="utf-8")):
            try:
                o = translate(r["example"], nouns, adjs, rels, parser)
                print(f"{r['example']}\n   bs: {o['bs']}\n   hr: {o['hr']}\n   sr: {o['sr_cyrl']}")
                for x in o["bs_syn"]:
                    print(f"   bs_syn: {x['text']}")
            except Exception as e:
                bad += 1
                print(f"FAIL {r['example']}: {e}")
        print(f"\n{bad} failures")
        return

    errors = Counter()
    n_ok = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for k, v in iter_expressions(args.expressions):
            tk = next(t for t in TEXT_KEYS if t in v)
            try:
                o = translate(v[tk], nouns, adjs, rels, parser)
            except Exception as e:
                errors[str(e)] += 1
                continue
            rec = {"id": k, **v, "en": v[tk], **o}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
    print(f"translated {n_ok}, failed {sum(errors.values())}")
    for e, c in errors.most_common(20):
        print(f"  {c:6d}  {e}")


if __name__ == "__main__":
    main()
