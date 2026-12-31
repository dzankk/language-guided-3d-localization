# Simulation

PyBullet table scenes with five objects (cups, bottles, boxes, balls and cans in eight colours) and a
camera set up like the RealSense D435i in our lab (640x480, 42° vertical field of view). Every scene has
at least two objects of the same kind in different colours, so the colour word in the command is what
tells them apart.

For each command Qwen2.5-VL returns a box, the depth inside the box gives the 3D point, and the script
compares it with the true centre of the object. A command counts as grounded if the box centre is on the
right object, and as localized if the 3D centre is within 3 cm.

## Files

- `sim_scene.py` makes the scenes: `rgb.png`, `depth.npy` (metres), `seg.npy` and `meta.json` with the
  true boxes, 3D centres and camera.
- `run_sim_pipeline.py` writes the commands in every condition, runs the model and scores it.
- `sim_analyze.py` does the paired bootstrap statistics, with Holm correction for the five planned
  comparisons, and breaks the results down by colour and object kind.
- `redi3.py` is a Python 3 port of REDI's lexicon (Ljubešić et al., 2016, Apache-2.0) for restoring
  diacritics.

## The two runs

The first run (seed 0) was exploratory. It compared English and Bosnian with Bosnian without diacritics,
in Cyrillic and in ekavian, and tried three ways of fixing missing diacritics: a hint in the prompt,
letting Qwen restore them itself, and REDI. Only REDI worked well (88 % of sentences restored exactly;
Qwen got 23 % and sometimes invented forms).

The second run (seed 1, new scenes) is the confirmation study, planned in advance. It treats the three
standard languages of Bosnia and Herzegovina equally: Bosnian, Croatian (with its own words such as
šalica, boca, narančasta) and Serbian in Cyrillic, each with and without diacritics, plus REDI
restoration.

```
python sim_scene.py --scenes 100 --out scenes_s1 --seed 1
python run_sim_pipeline.py --model Qwen/Qwen2.5-VL-7B-Instruct --design bih --seed 1 --scenes scenes_s1 \
    --out sim_results_s1.csv --redi-hr ~/redi/wikitweetweb.hr.tm --redi-sr ~/redi/wikitweetweb.sr.tm
python sim_analyze.py sim_results_s1.csv
```
`--oracle` uses the true boxes instead of a model, which checks the 3D part without a GPU.
With true boxes the 3D centre is off by 0.3 cm (median).

REDI's lexicons come from `git clone https://github.com/clarinsi/redi.git ~/redi`.
