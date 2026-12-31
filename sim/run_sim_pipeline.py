"""End-to-end pipeline in simulation: text command -> Qwen2.5-VL box -> depth -> 3D position.

Run after sim_scene.py (on the GPU machine):
    python run_sim_pipeline.py --scenes scenes --model Qwen/Qwen2.5-VL-7B-Instruct
    python run_sim_pipeline.py --scenes scenes --oracle        # true boxes, no GPU: tests the plumbing
Output: sim_results.csv (one row per command x language condition) and a summary:
  grounding = predicted box centre lies on the right object (from the segmentation)
  3D success = estimated centre within 3 cm of the true centre (a typical grasp tolerance)

Commands are generated for objects that have a look-alike in the scene (same kind, other colour),
so the colour word is what tells them apart. Bosnian uses the accusative, as people say it.
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np
from PIL import Image

from sim_scene import locate_from_box

# Bosnian (ijekavian), accusative singular; all five object words are feminine.
BS_KIND = {"cup": "šolju", "bottle": "flašu", "box": "kutiju", "ball": "lopticu", "can": "limenku"}
BS_COLOUR = {"red": "crvenu", "blue": "plavu", "green": "zelenu", "yellow": "žutu", "white": "bijelu",
             "black": "crnu", "orange": "narandžastu", "purple": "ljubičastu"}
TEMPLATES = [("give me the {c} {k}", "daj mi {c} {k}"),
             ("could you pass me the {c} {k}", "možeš li mi dodati {c} {k}"),
             ("I need the {c} {k}", "treba mi {c} {k}"),           # 'treba mi' takes nominative, see fix below
             ("bring me the {c} {k}", "donesi mi {c} {k}")]
NOM = {"šolju": "šolja", "flašu": "flaša", "kutiju": "kutija", "lopticu": "loptica", "limenku": "limenka"}
NODIAC = str.maketrans({"č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "dj",
                        "Č": "C", "Ć": "C", "Š": "S", "Ž": "Z", "Đ": "Dj"})
DIGRAPHS = {"dž": "џ", "lj": "љ", "nj": "њ"}
SINGLE = dict(zip("abvgdđežzijklmnoprstćufhcčš", "абвгдђежзијклмнопрстћуфхцчш"))
EKAV = {"bijelu": "belu", "bijela": "bela"}

PROMPT = ('A person gives this command to a robot: "{command}". '
          "Locate the single object the command refers to and output its "
          'bounding box in JSON as {{"bbox_2d": [x1, y1, x2, y2]}}. Output only the JSON.')
HINT = ("The command is in Bosnian and may be written without diacritics "
        "(c may stand for č or ć, s for š, z for ž, dj for đ). ")
RESTORE = ("Restore the missing diacritics (č, ć, š, ž, đ) in this Bosnian sentence. "
           "Change nothing else and output only the corrected sentence.\n\n{text}")


def bs_command(tpl, colour, kind):
    c, k = BS_COLOUR[colour], BS_KIND[kind]
    if tpl.startswith("treba mi"):                     # 'treba mi' + nominative: 'treba mi crvena šolja'
        c, k = c[:-1] + "a", NOM[k]
    return tpl.format(c=c, k=k)


# Croatian (ijekavian, Latin): only the words that differ from Bosnian in this vocabulary.
HR_KIND = dict(BS_KIND, cup="šalicu", bottle="bocu")
HR_COLOUR = dict(BS_COLOUR, orange="narančastu")
HR_NOM = dict(NOM, šalicu="šalica", bocu="boca")


def hr_command(tpl, colour, kind):
    c, k = HR_COLOUR[colour], HR_KIND[kind]
    if tpl.startswith("treba mi"):
        c, k = c[:-1] + "a", HR_NOM[k]
    return tpl.format(c=c, k=k)


def cyrillic(text):
    for lat, c in DIGRAPHS.items():
        text = text.replace(lat, c)
    return "".join(SINGLE.get(ch, ch) for ch in text)


def variants_bih(en, bs, hr):
    """The three standard languages of Bosnia and Herzegovina, all ijekavian.
    bs: Bosnian, Latin. hr: Croatian, Latin, Croatian words (šalica, boca, narančasta).
    sr_cyrl: Serbian as written in BiH, Cyrillic; in this vocabulary its words equal the Bosnian ones,
    so bs vs sr_cyrl isolates the effect of the script. *_nodiac: diacritics removed."""
    return {"en": en, "bs": bs, "hr": hr, "sr_cyrl": cyrillic(bs),
            "bs_nodiac": bs.translate(NODIAC), "hr_nodiac": hr.translate(NODIAC)}


def variants(en, bs):
    cyr = bs
    for lat, c in DIGRAPHS.items():
        cyr = cyr.replace(lat, c)
    cyr = "".join(SINGLE.get(ch, ch) for ch in cyr)
    ekav = " ".join(EKAV.get(w, w) for w in bs.split())
    return {"en": en, "bs": bs, "bs_nodiac": bs.translate(NODIAC), "bs_cyrl": cyr, "bs_ekav": ekav}


def make_commands(meta, rng, design="v1"):
    objs = [o for o in meta["objects"] if o["box"]]
    out = []
    for o in objs:
        if not any(x["kind"] == o["kind"] and x["name"] != o["name"] for x in objs):
            continue  # only objects with a look-alike: the colour word must do the work
        en_t, bs_t = TEMPLATES[rng.integers(len(TEMPLATES))]
        en = en_t.format(c=o["colour"], k=o["kind"])
        bs = bs_command(bs_t, o["colour"], o["kind"])
        if design == "bih":
            out.append((o, variants_bih(en, bs, hr_command(bs_t, o["colour"], o["kind"]))))
        else:
            out.append((o, variants(en, bs)))
    return out


def parse_box(text):
    import re
    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
                  r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
    return [float(v) for v in m.groups()] if m else None


class Qwen:
    def __init__(self, name):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.bfloat16, device_map="auto")
        self.proc = AutoProcessor.from_pretrained(name)

    def restore(self, text):
        msgs = [{"role": "user", "content": [{"type": "text", "text": RESTORE.format(text=text)}]}]
        t = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[t], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            ids = self.model.generate(**inp, max_new_tokens=64, do_sample=False)
        out = self.proc.batch_decode(ids[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return out.strip().strip('"').splitlines()[0].strip() if out.strip() else text

    def box(self, image, command, hint=False):
        prompt = (HINT if hint else "") + PROMPT.format(command=command)
        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            ids = self.model.generate(**inp, max_new_tokens=64, do_sample=False)
        raw = self.proc.batch_decode(ids[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        b = parse_box(raw)
        if b:  # Qwen2.5-VL answers in pixels of its resized image
            _, gh, gw = inp["image_grid_thw"][0].tolist()
            sx, sy = image.width / (gw * 14), image.height / (gh * 14)
            b = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
        return b, raw.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="scenes")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--oracle", action="store_true", help="use true boxes instead of a model")
    ap.add_argument("--out", default="sim_results.csv")
    ap.add_argument("--tol_cm", type=float, default=3.0)
    ap.add_argument("--redi", default=None,
                    help="path to a REDI lexicon (e.g. ~/redi/wikitweetweb.hr.tm): adds the fix_redi condition")
    ap.add_argument("--design", choices=["v1", "bih"], default="v1",
                    help="v1: pilot conditions; bih: Bosnian, Croatian, Serbian (Cyrillic) x diacritics")
    ap.add_argument("--redi-hr", default=None, help="REDI Croatian lexicon (wikitweetweb.hr.tm)")
    ap.add_argument("--redi-sr", default=None, help="REDI Serbian lexicon (wikitweetweb.sr.tm)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the choice of command templates")
    ap.add_argument("--fixes", action="store_true",
                    help="add fix_hint and fix_restore conditions for the no-diacritics commands")
    args = ap.parse_args()

    name = "oracle" if args.oracle else args.model
    vlm = None if args.oracle else Qwen(args.model)
    redi = None
    if args.redi:
        from redi3 import Redi
        redi = Redi(args.redi)
    rng = np.random.default_rng(args.seed)
    lex = {}
    for code, path in [("hr", args.redi_hr), ("sr", args.redi_sr)]:
        if path:
            from redi3 import Redi
            lex[code] = Redi(path)
    fields = ["scene", "target", "condition", "command", "model", "raw", "x1", "y1", "x2", "y2",
              "hit_id", "grounded", "err_cm", "success", "seconds", "restored_exact"]
    done = set()
    if os.path.exists(args.out):
        old_rows = list(csv.DictReader(open(args.out, encoding="utf-8")))
        done = {(r["scene"], r["target"], r["condition"], r["model"]) for r in old_rows}
        # An older file may lack newer columns: rewrite it with the current header before appending.
        with open(args.out, newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), [])
        if header != fields:
            with open(args.out, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                wr.writeheader()
                wr.writerows(old_rows)
    f = open(args.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fields)
    if not done:
        w.writeheader()
    for d in sorted(glob.glob(os.path.join(args.scenes, "scene*"))):
        meta = json.load(open(os.path.join(d, "meta.json")))
        depth, seg = np.load(os.path.join(d, "depth.npy")), np.load(os.path.join(d, "seg.npy"))
        image = Image.open(os.path.join(d, "rgb.png")).convert("RGB")
        K, view, eye, top = meta["intrinsics"], meta["view_matrix"], meta["camera_eye"], meta["table_top_z"]
        for o, cmds in make_commands(meta, rng, args.design):
            plan = {}   # condition -> (restorer, reference condition)
            if args.design == "bih":
                for lang in ("bs", "hr"):
                    for code, r in lex.items():
                        cond = f"{lang}_redi_{code}"
                        cmds = dict(cmds, **{cond: cmds[f"{lang}_nodiac"]})
                        plan[cond] = (r, lang)
            if args.fixes:
                cmds = dict(cmds, fix_hint=cmds["bs_nodiac"], fix_restore=cmds["bs_nodiac"])
            if redi:
                cmds = dict(cmds, fix_redi=cmds["bs_nodiac"])
            for cond, cmd in cmds.items():
                key = (os.path.basename(d), o["name"], cond, name)
                if key in done:
                    continue
                t0 = time.time()
                extra = {}
                if cond in plan:
                    restorer, ref = plan[cond]
                    restored = restorer.restore(cmd)
                    extra["restored_exact"] = int(restored.strip().lower() == cmds[ref].lower())
                    cmd = restored
                elif cond in ("fix_restore", "fix_redi"):
                    if cond == "fix_redi":
                        restored = redi.restore(cmd)
                    else:
                        restored = cmds["bs"] if args.oracle else vlm.restore(cmd)
                    extra["restored_exact"] = int(restored.strip().lower() == cmds["bs"].lower())
                    cmd = restored
                box, raw = ((o["box"], "") if args.oracle
                            else vlm.box(image, cmd, hint=(cond == "fix_hint")))
                row = {"scene": key[0], "target": o["name"], "condition": cond, "command": cmd,
                       "model": name, "raw": raw, "seconds": round(time.time() - t0, 2), **extra}
                if box:
                    cx = int(np.clip((box[0] + box[2]) / 2, 0, seg.shape[1] - 1))
                    cy = int(np.clip((box[1] + box[3]) / 2, 0, seg.shape[0] - 1))
                    hit = int(seg[cy, cx])
                    est = locate_from_box(box, depth, K, view, eye, top)
                    err = float(np.linalg.norm(est - np.array(o["true_xyz"])) * 100) if est is not None else None
                    row.update(dict(zip(["x1", "y1", "x2", "y2"], [round(v, 1) for v in box])))
                    row.update(hit_id=hit, grounded=int(hit == o["id"]),
                               err_cm=round(err, 2) if err is not None else "",
                               success=int(err is not None and err < args.tol_cm and hit == o["id"]))
                else:
                    row.update(grounded=0, success=0)
                w.writerow(row)
                f.flush()
                print(f"{key[0]} {cond:10s} {row.get('grounded')} {row.get('err_cm', '')!s:>6} cm  {cmd}")
    f.close()
    summarize(args.out)


def summarize(path):
    import pandas as pd
    d = pd.read_csv(path)
    for model, m in d.groupby("model"):
        print(f"\nModel: {model}  ({len(m[m.condition == 'en'])} commands, {m.scene.nunique()} scenes)")
        print(f"{'condition':10s} {'grounding':>9s} {'3D success':>10s} {'median err (grounded)':>22s}")
        order = ["en", "bs", "hr", "sr_cyrl", "bs_nodiac", "hr_nodiac", "bs_redi_hr", "bs_redi_sr",
                 "hr_redi_hr", "hr_redi_sr", "bs_ekav", "bs_cyrl", "fix_hint", "fix_restore", "fix_redi"]
        for cond in [c for c in order if c in set(m.condition)]:
            c = m[m.condition == cond]
            if len(c):
                g = c[c.grounded == 1]
                print(f"{cond:11s} {c.grounded.mean():9.0%} {c.success.mean():10.0%} "
                      f"{g.err_cm.median() if len(g) else float('nan'):19.1f} cm")
        for fx in [c for c in set(m.condition) if "redi" in c or c == "fix_restore"]:
            r = m[m.condition == fx]
            if len(r) and "restored_exact" in r:
                print(f"{fx}: diacritics restored exactly in {r.restored_exact.mean():.0%} of commands")


if __name__ == "__main__":
    main()
