"""Language-guided grounding and 3D localisation on real OCID scenes, in BCMS and English.

Input: test_bcms.jsonl from build_bcms.py (OCID-Ref test expressions in en / bs / hr / sr),
       the OCID dataset (rgb, depth and label images).
For every sampled expression and condition, Qwen2.5-VL gets the RGB image and the text and
returns a box. We then score:
  acc50  box IoU >= 0.5 with the OCID-Ref box               (standard REC metric)
  hit    centre of the box lies on the right object's mask  (same as in the simulation)
  err3d  distance in cm between the 3D point taken from the box + depth
         and the 3D point of the true object mask            (robot-relevant)

Conditions (same design as the pre-registered simulation study):
  en, bs, hr, sr_cyrl, bs_nodiac, hr_nodiac,
  bs_redi_hr, hr_redi_hr, bs_redi_sr   (REDI diacritic restoration of the *_nodiac text)
  bs_syn                               (secondary: one row per Bosnian synonym)

Usage (on c8, GPU):
  python run_ocid.py --check                     # no GPU: mask ids, depth units, intrinsics
  python run_ocid.py --model Qwen/Qwen2.5-VL-7B-Instruct --n 2000 \
      --redi-hr ~/redi/wikitweetweb.hr.tm --redi-sr ~/redi/wikitweetweb.sr.tm --out ocid_results.csv
The run resumes: rows already in --out are skipped.
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys

import numpy as np
from PIL import Image

PROMPT = ('A person describes an object on the table to a robot: "{text}". '
          "Locate the single object the description refers to and output its "
          'bounding box in JSON as {{"bbox_2d": [x1, y1, x2, y2]}}. Output only the JSON.')

BASE = ["en", "bs", "hr", "sr_cyrl", "bs_nodiac", "hr_nodiac"]
FIELDS = ["id", "scene_path", "sub_dataset", "class", "condition", "synonym", "text",
          "pred_box", "iou", "acc50", "hit", "err3d_cm", "ok3d", "raw"]

# ASUS Xtion / PrimeSense defaults; run --check to confirm them against OCID's point clouds
DEFAULT_K = (570.3, 570.3, 319.5, 239.5)


# ---------- geometry ----------
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def backproject(us, vs, z, K):
    fx, fy, cx, cy = K
    return np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=1)


def point_from_mask(mask, depth_m, K):
    vs, us = np.nonzero(mask & (depth_m > 0))
    if len(us) < 10:
        return None
    return np.median(backproject(us, vs, depth_m[vs, us], K), axis=0)


def point_from_box(box, depth_m, K):
    """3D point of the object in a box: depth of the box centre region, then the box pixels
    at about that depth (the object, not the table behind it)."""
    h, w = depth_m.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, x2 = sorted((max(0, x1), min(w, x2)))
    y1, y2 = sorted((max(0, y1), min(h, y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    win = depth_m[y1:y2, x1:x2]
    ch, cw = win.shape
    core = win[int(ch * .3):int(ch * .7) + 1, int(cw * .3):int(cw * .7) + 1]
    core = core[core > 0]
    if core.size == 0:
        return None
    z0 = np.median(core)
    vs, us = np.nonzero((win > 0) & (np.abs(win - z0) < 0.03))
    if len(us) < 10:
        return None
    return np.median(backproject(us + x1, vs + y1, win[vs, us], K), axis=0)


# ---------- files ----------
def paths(root, scene_path):
    rgb = os.path.join(root, scene_path)
    return rgb, rgb.replace("/rgb/", "/depth/"), rgb.replace("/rgb/", "/label/")


def load_depth_m(path, unit):
    return np.asarray(Image.open(path), dtype=np.float32) * unit


def parse_box(text):
    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
                  r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
    return [float(v) for v in m.groups()] if m else None


# ---------- model ----------
class Qwen:
    def __init__(self, name):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.bfloat16, device_map="auto")
        self.proc = AutoProcessor.from_pretrained(name)

    def box(self, image, text):
        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": PROMPT.format(text=text)}]}]
        t = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[t], images=[image], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            ids = self.model.generate(**inp, max_new_tokens=64, do_sample=False)
        raw = self.proc.batch_decode(ids[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        b = parse_box(raw)
        if b:  # Qwen2.5-VL answers in pixels of its resized image
            _, gh, gw = inp["image_grid_thw"][0].tolist()
            sx, sy = image.width / (gw * 14), image.height / (gh * 14)
            b = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
        return b, raw.strip()


# ---------- checks (no GPU) ----------
def read_pcd_xyz(path):
    """Organized .pcd (ascii or binary) -> (H, W, 3) array of x, y, z."""
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            k, *v = line.split()
            header[k] = v
            if k == "DATA":
                break
        fields, sizes = header["FIELDS"], [int(s) for s in header["SIZE"]]
        types, counts = header["TYPE"], [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
        w, h = int(header["WIDTH"][0]), int(header["HEIGHT"][0])
        if header["DATA"][0] == "ascii":
            arr = np.loadtxt(f, dtype=np.float64)
        elif header["DATA"][0] == "binary":
            dt = np.dtype([(n, {"F": "f", "U": "u", "I": "i"}[t] + str(s)) if c == 1 else
                           (n, {"F": "f", "U": "u", "I": "i"}[t] + str(s), (c,))
                           for n, s, t, c in zip(fields, sizes, types, counts)])
            rec = np.frombuffer(f.read(w * h * dt.itemsize), dtype=dt)
            arr = np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float64)
            return arr.reshape(h, w, 3)
        else:
            raise ValueError("binary_compressed pcd is not supported")
    idx = [fields.index(c) for c in "xyz"]
    return arr[:, idx].reshape(h, w, 3)


def fit_intrinsics(xyz):
    h, w, _ = xyz.shape
    vs, us = np.mgrid[0:h, 0:w]
    ok = np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > 0)
    X, Y, Z, u, v = xyz[..., 0][ok], xyz[..., 1][ok], xyz[..., 2][ok], us[ok], vs[ok]
    A = np.stack([X / Z, np.ones_like(X)], axis=1)
    fx, cx = np.linalg.lstsq(A, u, rcond=None)[0]
    A = np.stack([Y / Z, np.ones_like(Y)], axis=1)
    fy, cy = np.linalg.lstsq(A, v, rcond=None)[0]
    return fx, fy, cx, cy, Z


def check(args, recs):
    rng = random.Random(0)
    sample = rng.sample(recs, min(200, len(recs)))
    ious, missing = [], 0
    for r in sample:
        _, _, lab = paths(args.ocid, r["scene_path"])
        if not os.path.exists(lab):
            missing += 1
            continue
        L = np.asarray(Image.open(lab))
        m = L == int(r["scene_instance_id"])
        if not m.any():
            ious.append(0.0)
            continue
        vs, us = np.nonzero(m)
        ious.append(iou([us.min(), vs.min(), us.max() + 1, vs.max() + 1], json.loads(r["bbox"])))
    ious = np.array(ious)
    print(f"[mask ids] label == scene_instance_id vs OCID-Ref box: mean IoU {ious.mean():.3f}, "
          f"IoU>0.7 for {np.mean(ious > 0.7):.1%} of {len(ious)} (missing labels: {missing})")

    r = sample[0]
    rgb, dep, _ = paths(args.ocid, r["scene_path"])
    D = np.asarray(Image.open(dep))
    print(f"[depth] {dep}\n        dtype {D.dtype}, shape {D.shape}, "
          f"median of non-zero values {np.median(D[D > 0]):.1f} (mm if ~500-1500)")

    seq = os.path.join(args.ocid, r["sequence_path"])
    pcds = sorted(glob.glob(os.path.join(seq, "pcd", "*.pcd")))
    if not pcds:
        print(f"[intrinsics] no pcd/ folder in {seq}; keeping defaults {DEFAULT_K}")
        return
    name = os.path.splitext(os.path.basename(rgb))[0]
    pcd = next((p for p in pcds if name in p), pcds[0])
    xyz = read_pcd_xyz(pcd)
    fx, fy, cx, cy, Z = fit_intrinsics(xyz)
    print(f"[intrinsics] fitted from {pcd}\n        fx {fx:.1f} fy {fy:.1f} cx {cx:.1f} cy {cy:.1f}; "
          f"pcd z median {np.median(Z):.3f} (metres if ~0.5-1.5)")
    if name in pcd:
        zp = xyz[..., 2]
        both = np.isfinite(zp) & (zp > 0) & (D > 0)
        ratio = np.median(zp[both] / D[both])
        print(f"        depth.png * {ratio:.6f} = pcd z  -> use --depth-unit {ratio:.6f}")
    print("Pass the fitted values with --K fx fy cx cy if they differ from the defaults.")


# ---------- main ----------
def build_conditions(r, redi):
    conds = [(c, "", r[c]) for c in BASE]
    for code, lex in redi.items():
        conds.append((f"bs_redi_{code}", "", lex.restore(r["bs_nodiac"])))
        if code == "hr":
            conds.append(("hr_redi_hr", "", lex.restore(r["hr_nodiac"])))
    for s in r.get("bs_syn", []):
        conds.append(("bs_syn", s["synonym"], s["text"]))
    return conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="test_bcms.jsonl")
    ap.add_argument("--ocid", default=os.path.expanduser("~/datasets/OCID"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--n", type=int, default=2000, help="expressions sampled (seed fixed)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default="ocid_results.csv")
    ap.add_argument("--redi-hr")
    ap.add_argument("--redi-sr")
    ap.add_argument("--K", type=float, nargs=4, default=DEFAULT_K, metavar=("FX", "FY", "CX", "CY"))
    ap.add_argument("--depth-unit", type=float, default=0.001, help="metres per depth.png unit")
    ap.add_argument("--tol-cm", type=float, default=3.0)
    ap.add_argument("--check", action="store_true", help="check data and camera, no model")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    if args.check:
        check(args, recs)
        return

    rng = random.Random(args.seed)
    sample = rng.sample(recs, min(args.n, len(recs)))
    sample.sort(key=lambda r: r["scene_path"])       # one image load per scene

    redi = {}
    if args.redi_hr or args.redi_sr:
        # redi3.py from the simulation code: next to this script, or in ~/pilot/sim
        sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.expanduser("~/pilot/sim")]
        from redi3 import Redi
        if args.redi_hr:
            redi["hr"] = Redi(args.redi_hr)
        if args.redi_sr:
            redi["sr"] = Redi(args.redi_sr)

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {(row["id"], row["condition"], row["synonym"]) for row in csv.DictReader(f)}
    new = not os.path.exists(args.out)
    f = open(args.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()

    model = Qwen(args.model)
    K = tuple(args.K)
    cur, img, D, L = None, None, None, None
    total = len(sample)
    for i, r in enumerate(sample, 1):
        if r["scene_path"] != cur:
            cur = r["scene_path"]
            rgb, dep, lab = paths(args.ocid, cur)
            img = Image.open(rgb).convert("RGB")
            D = load_depth_m(dep, args.depth_unit)
            L = np.asarray(Image.open(lab))
        gt = json.loads(r["bbox"])
        mask = L == int(r["scene_instance_id"])
        p_true = point_from_mask(mask, D, K)
        for cond, syn, text in build_conditions(r, redi):
            if (r["id"], cond, syn) in done:
                continue
            box, raw = model.box(img, text)
            row = {"id": r["id"], "scene_path": cur, "sub_dataset": r["sub_dataset"],
                   "class": r["class"], "condition": cond, "synonym": syn, "text": text,
                   "pred_box": json.dumps([round(v, 1) for v in box]) if box else "",
                   "raw": raw[:200]}
            if box:
                v = iou(box, gt)
                cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
                inside = 0 <= cy < mask.shape[0] and 0 <= cx < mask.shape[1] and mask[cy, cx]
                p = point_from_box(box, D, K)
                err = (float(np.linalg.norm(p - p_true)) * 100
                       if p is not None and p_true is not None else "")
                row.update(iou=round(v, 4), acc50=int(v >= 0.5), hit=int(bool(inside)),
                           err3d_cm=round(err, 2) if err != "" else "",
                           ok3d=int(err != "" and err <= args.tol_cm))
            else:
                row.update(iou=0, acc50=0, hit=0, err3d_cm="", ok3d=0)
            w.writerow(row)
        f.flush()
        if i % 50 == 0 or i == total:
            print(f"{i}/{total} expressions", flush=True)
    f.close()


if __name__ == "__main__":
    main()
