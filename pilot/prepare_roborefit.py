"""Pick a pilot sample from RoboRefIt testB and write the files the other scripts use.

Run on c8:
    python prepare_roborefit.py --data ~/RoboRefIt/data --n 100
Writes:
    photos/            the RGB images of the sampled commands (PNG)
    boxes.json         {image: {sample_id: [x1, y1, x2, y2]}}  (true boxes from RoboRefIt)
    commands.csv       id, image, target, en, bs (empty: you fill in the Bosnian), scene, category, has_distractor
    check_boxes.png    6 images with their true box drawn, to check the box format by eye

Sampling: at most 2 commands per image, and about half of the commands chosen from
images where another object of the same category is present (the command must then
say WHICH one, which is where language matters most).
"""
import argparse
import csv
import glob
import io
import json
import os
import random

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

COLS = ["sample_id", "image", "expression", "bbox", "image_id", "scene", "category"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/RoboRefIt/data"))
    ap.add_argument("--split", default="testB")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--per-image", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data, f"{args.split}-*.parquet")))
    if not files:
        raise SystemExit(f"No {args.split}-*.parquet files in {args.data}. Download them first.")
    rows = []
    for f in files:
        t = pq.read_table(f, columns=COLS)
        rows.extend(t.to_pylist())
    print(f"Read {len(rows)} commands from {len(files)} files.")

    # Distractor = another annotated object of the same category in the same image, different box.
    by_img = {}
    for r in rows:
        by_img.setdefault(r["image_id"], []).append(r)
    for r in rows:
        r["has_distractor"] = int(any(o["category"] == r["category"] and list(o["bbox"]) != list(r["bbox"])
                                      for o in by_img[r["image_id"]]))

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    hard = [r for r in rows if r["has_distractor"]]
    easy = [r for r in rows if not r["has_distractor"]]
    picked, per_img, seen_text = [], {}, set()
    for pool, quota in [(hard, args.n // 2), (easy, args.n)]:
        for r in pool:
            if len(picked) >= args.n or sum(p["has_distractor"] == r["has_distractor"] for p in picked) >= quota:
                break
            key = (r["image_id"], r["expression"].strip().lower())
            if per_img.get(r["image_id"], 0) >= args.per_image or key in seen_text:
                continue
            picked.append(r)
            per_img[r["image_id"]] = per_img.get(r["image_id"], 0) + 1
            seen_text.add(key)
    picked.sort(key=lambda r: r["sample_id"])

    os.makedirs("photos", exist_ok=True)
    boxes = {}
    out = []
    for r in picked:
        name = r["image_id"].replace("/", "_").replace("\\", "_") + ".png"
        path = os.path.join("photos", name)
        if not os.path.exists(path):
            Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(path)
        boxes.setdefault(name, {})[r["sample_id"]] = [int(v) for v in r["bbox"]]
        out.append({"id": r["sample_id"], "image": name, "target": r["sample_id"],
                    "en": r["expression"].strip(), "bs": "", "scene": r["scene"],
                    "category": r["category"], "has_distractor": r["has_distractor"]})

    json.dump(boxes, open("boxes.json", "w", encoding="utf-8"), indent=1)
    with open("commands.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    # Visual check of the box format on 6 samples.
    tiles = []
    for r in out[:6]:
        im = Image.open(os.path.join("photos", r["image"])).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle(boxes[r["image"]][r["target"]], outline=(255, 0, 0), width=3)
        d.text((5, 5), r["en"][:60], fill=(255, 255, 0))
        tiles.append(im.resize((480, 360)))
    sheet = Image.new("RGB", (960, 1080))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % 2) * 480, (i // 2) * 360))
    sheet.save("check_boxes.png")

    n_hard = sum(r["has_distractor"] for r in out)
    print(f"Picked {len(out)} commands on {len(boxes)} images ({n_hard} with a same-category distractor).")
    print("Next: open check_boxes.png (red box must sit on the object), then fill the 'bs' column in commands.csv.")


if __name__ == "__main__":
    main()
