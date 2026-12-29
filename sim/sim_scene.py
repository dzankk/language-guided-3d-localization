"""Tabletop scenes in PyBullet: RGB, depth and segmentation from a fixed camera,
plus 3D localization of an object from its mask or from a 2D box.

Run (no screen needed):
    python sim_scene.py --scenes 5 --out scenes
Writes, per scene: rgb.png, depth.npy (metres), seg.npy (object ids), meta.json
(objects with true 3D positions and 2D boxes, camera intrinsics and pose),
and prints the 3D error of two localization methods:
  surface    : median of the visible mask pixels (sees only the front surface)
  mask -> 3D : oracle mask + surface-to-centre correction (pipeline P0, the upper bound)
  box  -> 3D : true 2D box only + the same correction (what a detector or VLM gives you)
"""
import argparse
import json
import math
import os

import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image

W, H = 640, 480
FOV_V = 42.0           # vertical field of view of the RealSense D435i colour camera (deg)
NEAR, FAR = 0.05, 3.0

COLOURS = {"red": [0.85, 0.1, 0.1, 1], "blue": [0.1, 0.25, 0.85, 1], "green": [0.1, 0.65, 0.2, 1],
           "yellow": [0.95, 0.85, 0.1, 1], "white": [0.95, 0.95, 0.95, 1], "black": [0.08, 0.08, 0.08, 1],
           "orange": [0.95, 0.5, 0.05, 1], "purple": [0.5, 0.15, 0.7, 1]}
# name -> (shape, size in metres). Sizes roughly match real objects.
SHAPES = {"cup": ("cylinder", (0.04, 0.10)),          # radius, height
          "bottle": ("cylinder", (0.03, 0.20)),
          "box": ("box", (0.05, 0.04, 0.03)),           # half extents
          "ball": ("sphere", (0.035,)),
          "can": ("cylinder", (0.033, 0.12))}


def add_object(shape, size, rgba, pos):
    if shape == "cylinder":
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=size[0], height=size[1])
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=size[0], length=size[1], rgbaColor=rgba)
        z = size[1] / 2
    elif shape == "box":
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=size)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=size, rgbaColor=rgba)
        z = size[2]
    else:
        col = p.createCollisionShape(p.GEOM_SPHERE, radius=size[0])
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=size[0], rgbaColor=rgba)
        z = size[0]
    yaw = np.random.uniform(0, math.pi)
    return p.createMultiBody(0.2, col, vis, [pos[0], pos[1], pos[2] + z + 0.002],
                             p.getQuaternionFromEuler([0, 0, yaw]))


def build_scene(rng, n_objects):
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")
    table = p.loadURDF("table/table.urdf", [0, 0, 0], useFixedBase=True)
    top = p.getAABB(table)[1][2]

    # Pick objects; force at least one look-alike pair (same shape, different colour).
    names = list(SHAPES)
    pair = rng.choice(names)
    chosen = [pair, pair] + list(rng.choice(names, n_objects - 2))
    objects, placed = [], []
    for kind in chosen:
        for _ in range(100):  # rejection sampling so objects do not overlap
            xy = rng.uniform([-0.30, -0.22], [0.30, 0.22])
            if all(np.linalg.norm(xy - q) > 0.12 for q in placed):
                break
        placed.append(xy)
        used = {o["colour"] for o in objects if o["kind"] == kind}
        colour = rng.choice([c for c in COLOURS if c not in used])
        shape, size = SHAPES[kind]
        bid = add_object(shape, size, COLOURS[colour], [xy[0], xy[1], top])
        objects.append({"id": bid, "kind": kind, "colour": colour, "name": f"{colour}_{kind}"})
    for _ in range(240):  # let everything settle
        p.stepSimulation()
    for o in objects:
        pos, _ = p.getBasePositionAndOrientation(o["id"])
        o["true_xyz"] = [round(v, 4) for v in pos]
    return objects, top


def camera():
    """Fixed camera in front of the table, looking down at about 45 degrees."""
    eye, target = [0.0, -0.75, 1.40], [0.0, 0.0, 0.62]
    view = p.computeViewMatrix(eye, target, [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(FOV_V, W / H, NEAR, FAR)
    fy = (H / 2) / math.tan(math.radians(FOV_V) / 2)
    K = {"fx": fy, "fy": fy, "cx": W / 2, "cy": H / 2}  # square pixels: fx = fy
    return view, proj, K, eye, target


def render(view, proj):
    _, _, rgb, buf, seg = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER)
    rgb = np.reshape(rgb, (H, W, 4))[:, :, :3].astype(np.uint8)
    buf = np.reshape(buf, (H, W))
    depth = FAR * NEAR / (FAR - (FAR - NEAR) * buf)  # OpenGL depth buffer -> metres along the optical axis
    seg = np.reshape(seg, (H, W)).astype(np.int32)
    return rgb, depth, seg


def pixels_to_world(us, vs, zs, K, view):
    """Back-project pixels with depth into world coordinates."""
    x = (us - K["cx"]) * zs / K["fx"]
    y = (vs - K["cy"]) * zs / K["fy"]
    # OpenCV camera frame (x right, y down, z forward) -> OpenGL camera frame (x right, y up, z backward)
    cam = np.stack([x, -y, -zs, np.ones_like(zs)])
    V = np.array(view).reshape(4, 4).T  # PyBullet returns column-major
    return (np.linalg.inv(V) @ cam)[:3].T


def surface_to_centre(pts, eye, table_z):
    """The camera sees only the front surface. Estimate the object's centre with two simple priors:
    it stands on the table (centre height = half its top), and its footprint is about as deep as it is
    wide (push the visible front back along the horizontal viewing direction by half the width)."""
    d = pts[:, :2].mean(0) - np.array(eye[:2])
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    along, across = pts[:, :2] @ d, pts[:, :2] @ n
    width = np.percentile(across, 97) - np.percentile(across, 3)
    front = np.percentile(along, 3)
    xy = (front + width / 2) * d + np.median(across) * n
    z = (np.percentile(pts[:, 2], 98) + table_z) / 2
    return np.array([xy[0], xy[1], z])


def locate_from_mask(mask, depth, K, view, eye=None, table_z=None):
    vs, us = np.nonzero(mask)
    pts = pixels_to_world(us.astype(float), vs.astype(float), depth[vs, us], K, view)
    if eye is None:
        return np.median(pts, axis=0)          # visible surface only
    return surface_to_centre(pts, eye, table_z)


def locate_from_box(box, depth, K, view, eye, table_z):
    """3D centre from a 2D box only (what a detector or VLM gives): back-project every pixel in the
    box, drop the table (points less than 1 cm above it), keep the nearest cluster, then apply the
    same surface-to-centre priors as the mask method."""
    x1, x2 = sorted([int(round(box[0])), int(round(box[2]))])
    y1, y2 = sorted([int(round(box[1])), int(round(box[3]))])
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W - 1), min(y2, H - 1)
    if x2 <= x1 or y2 <= y1:
        return None
    vs, us = np.mgrid[y1:y2 + 1, x1:x2 + 1]
    zs = depth[y1:y2 + 1, x1:x2 + 1]
    pts = pixels_to_world(us.ravel().astype(float), vs.ravel().astype(float), zs.ravel(), K, view)
    pts = pts[pts[:, 2] > table_z + 0.01]
    if len(pts) < 20:
        return None
    # nearest cluster: points within 6 cm (horizontally) of the most camera-facing dense part
    dist = np.linalg.norm(pts[:, :2] - np.array(eye[:2]), axis=1)
    near = pts[dist <= np.percentile(dist, 20)]
    seed = near[np.argmin(np.linalg.norm(near[:, :2] - np.median(near[:, :2], 0), axis=1)), :2]
    cluster = pts[np.linalg.norm(pts[:, :2] - seed, axis=1) < 0.06]
    if len(cluster) < 20:          # box spans several objects far apart: fall back to the nearest points
        cluster = near
    return surface_to_centre(cluster, eye, table_z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=5)
    ap.add_argument("--objects", type=int, default=5)
    ap.add_argument("--out", default="scenes")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    p.connect(p.DIRECT)
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    errors = {"surface": [], "mask": [], "box": []}
    for s in range(args.scenes):
        objects, top = build_scene(rng, args.objects)
        view, proj, K, eye, target = camera()
        rgb, depth, seg = render(view, proj)
        d = os.path.join(args.out, f"scene{s:03d}")
        os.makedirs(d, exist_ok=True)
        Image.fromarray(rgb).save(os.path.join(d, "rgb.png"))
        np.save(os.path.join(d, "depth.npy"), depth.astype(np.float32))
        np.save(os.path.join(d, "seg.npy"), seg)
        for o in objects:
            mask = seg == o["id"]
            o["visible_px"] = int(mask.sum())
            if o["visible_px"] < 30:
                o["box"] = None
                continue
            vs, us = np.nonzero(mask)
            o["box"] = [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())]
            true = np.array(o["true_xyz"])
            for method, est in [("surface", locate_from_mask(mask, depth, K, view)),
                                ("mask", locate_from_mask(mask, depth, K, view, eye, top)),
                                ("box", locate_from_box(o["box"], depth, K, view, eye, top))]:
                if est is None:
                    continue
                err = float(np.linalg.norm(est - true))
                o[f"{method}_xyz"] = [round(float(v), 4) for v in est]
                o[f"{method}_err_cm"] = round(err * 100, 2)
                errors[method].append(err * 100)
        meta = {"table_top_z": top, "intrinsics": K, "image_size": [W, H], "fov_v_deg": FOV_V,
                "camera_eye": eye, "camera_target": target, "view_matrix": list(view), "objects": objects}
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
        print(f"scene{s:03d}: " + ", ".join(
            f"{o['name']} {o.get('mask_err_cm', '-')}/{o.get('box_err_cm', '-')} cm" for o in objects))
    for m, e in errors.items():
        e = np.array(e)
        print(f"{m:4s} -> 3D error: median {np.median(e):.1f} cm, 90th pct {np.percentile(e, 90):.1f} cm, "
              f"within 2 cm {np.mean(e < 2):.0%}, within 5 cm {np.mean(e < 5):.0%}  (n={len(e)})")
    p.disconnect()


if __name__ == "__main__":
    main()
