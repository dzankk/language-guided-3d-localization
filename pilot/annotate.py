"""Draw one box per object in each photo (run on your laptop, needs a screen).

Usage:  python annotate.py photos/
For each image you type an object name (e.g. red_cup), draw a box with the mouse,
press ENTER/SPACE to confirm. Leave the name empty to go to the next image.
Saves boxes to boxes.json: {image: {object_name: [x1, y1, x2, y2]}} in original pixels.
"""
import json
import os
import sys

import cv2


def main(folder="photos", out="boxes.json"):
    boxes = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
    images = sorted(f for f in os.listdir(folder)
                    if f.lower().endswith((".jpg", ".jpeg", ".png")))
    for name in images:
        img = cv2.imread(os.path.join(folder, name))
        scale = min(1.0, 1200 / max(img.shape[:2]))  # fit large phone photos on screen
        view = cv2.resize(img, None, fx=scale, fy=scale)
        boxes.setdefault(name, {})
        print(f"\n{name}: already has {list(boxes[name])}")
        while True:
            obj = input("  object name (empty = next image): ").strip()
            if not obj:
                break
            x, y, w, h = cv2.selectROI(name, view, showCrosshair=True)
            cv2.destroyWindow(name)
            if w == 0 or h == 0:
                print("  no box drawn, skipped")
                continue
            boxes[name][obj] = [round(x / scale), round(y / scale),
                                round((x + w) / scale), round((y + h) / scale)]
            json.dump(boxes, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
