# Language-guided object recognition and 3D localization for robotic manipulation (EN + BCMS)

Seminar project, Robotics Fundamentals, Faculty of Electrical Engineering, University of Sarajevo (2026/27).

A robot gets a text command ("give me the red cup" / "daj mi crvenu šolju"), a vision-language model
finds the object in the camera image, and depth turns the 2D box into a 3D position the robot can grasp.
The project measures how well this works in English and in Bosnian, including the ways people actually
write Bosnian: without diacritics, in Cyrillic, and in the ekavian variant.

## Repository
| Folder | What it does |
| --- | --- |
| `pilot/` | Grounding on real RGB-D robot scenes ([RoboRefIt](https://huggingface.co/datasets/luyh20/RoboRefIt), testB): 100 commands x 5 spelling conditions, Qwen2.5-VL 7B and 3B |
| `sim/` | PyBullet tabletop scenes with a RealSense-like camera; command -> box -> depth -> 3D position; two fixes for missing diacritics |
| `results/` | Raw outputs of the runs (CSV) |

## First results (December 2026, exploratory)
- Real images (Qwen2.5-VL-7B / 3B): removing diacritics costs about 10 points relative to Bosnian with
  diacritics in both models; commands without any diacritics are unaffected (control).
- Simulation (7B, 349 commands, 100 scenes): Bosnian -4.6 points vs English, no diacritics -6.6 and
  Cyrillic -6.0 vs Bosnian; the loss sits on words whose spelling depends on diacritics.
- When the right object is found, the 3D centre is within 0.3 cm (median).

These are pilot results; the confirmatory study uses new scenes, more varied commands and more models.

## Reproduce
```
cd pilot && pip install -r requirements.txt
hf download luyh20/RoboRefIt --repo-type dataset --include "data/testB-*" --local-dir ~/RoboRefIt
python prepare_roborefit.py --data ~/RoboRefIt/data --n 100
python make_variants.py && python run_pilot.py --model Qwen/Qwen2.5-VL-7B-Instruct && python analyze.py

cd ../sim && pip install -r requirements.txt
python sim_scene.py --scenes 100 --out scenes
python run_sim_pipeline.py --model Qwen/Qwen2.5-VL-7B-Instruct --fixes && python sim_analyze.py
```
Tested with transformers 5.27.1, PyTorch on an NVIDIA L40S (48 GB).

## Data and licences
RoboRefIt (Lu et al., 2023, VL-Grasp) is CC BY 4.0 and is not redistributed here.
Bosnian commands: machine-drafted, post-edited by a native speaker.

## Author
Džana Kopić
