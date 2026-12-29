# Simulation starter: tabletop scene -> 3D object position

```
pip install pybullet numpy pillow
python sim_scene.py --scenes 30 --out scenes
```
No screen needed (PyBullet DIRECT mode). About 3 s for 30 scenes.

Each scene folder has `rgb.png` (640x480, what the robot camera sees), `depth.npy` (metres),
`seg.npy` (which object each pixel belongs to) and `meta.json` (objects, true 3D centres,
true 2D boxes, camera intrinsics and pose). Every scene has at least one look-alike pair
(same shape, different colour), so commands must say which one.

The script prints the 3D error of three methods:
| method | input | meaning |
| --- | --- | --- |
| surface | true mask | median of visible pixels; sees only the front surface (~4 cm off) |
| mask | true mask | + surface-to-centre correction = P0, the upper bound |
| box | true 2D box only | what a detector or VLM gives you; same correction |

Next: replace the true box with Qwen2.5-VL's box for a command such as "the red cup"
(EN and BS), and measure the 3D error end to end.

## End-to-end pipeline (command -> box -> 3D)
```
python sim_scene.py --scenes 100 --out scenes
python run_sim_pipeline.py --oracle                                  # true boxes: plumbing check, ~1 s
python run_sim_pipeline.py --model Qwen/Qwen2.5-VL-7B-Instruct       # the real run, GPU
python run_sim_pipeline.py --model Qwen/Qwen2.5-VL-3B-Instruct
```
Commands are made for objects with a look-alike in the scene, in EN and BS (accusative,
'treba mi' + nominative), plus no-diacritics, Cyrillic and ekavian versions.
grounding = box centre on the right object; 3D success = right object and centre within 3 cm.
