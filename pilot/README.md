# Pilot: does Qwen2.5-VL ground BCMS commands as well as English ones?

One-day pilot before the full Topic 5 study. It answers one question:
**is there any accuracy gap between English, Bosnian and its variants (no diacritics,
ekavian, Cyrillic) when a VLM has to find the object a command refers to?**

## What you need
- Your GPU machine (L40S) for `run_pilot.py`
- Your laptop (with a screen) for `annotate.py`
- About 20 phone photos

```
pip install -r requirements.txt
```

## RoboRefIt route (recommended: no photos, no annotation)

Uses real RGB-D tabletop images from RoboRefIt testB (CC BY 4.0, cite Lu et al. 2023, VL-Grasp).

```
hf download luyh20/RoboRefIt --repo-type dataset --include "data/testB-*" --local-dir ~/RoboRefIt
python prepare_roborefit.py --data ~/RoboRefIt/data --n 100
```
Open `check_boxes.png`: the red box must sit on the named object.
Then fill the empty `bs` column of `commands.csv` with your own natural Bosnian
(do not translate word for word; say it the way you would ask a person).
Then continue with steps 4-6 below (`make_variants.py`, `run_pilot.py`, `analyze.py`).

## Steps (own photos route)

### 1. Take ~20 photos (30 min)
- Tabletop scenes with 4-7 everyday objects each, matte where possible.
- Include look-alike pairs (two cups, two bottles) so spatial words matter.
- Vary arrangement and lighting a little. Put them in `photos/` (e.g. `scene01.jpg`).

### 2. Draw the true boxes (30-45 min, laptop)
```
python annotate.py photos/
```
Type a short object name (`red_cup`, `left_bottle`), draw its box, press ENTER.
Name every object a command might refer to. Boxes are saved to `boxes.json`.

### 3. Write the commands (45-60 min)
Replace the 3 example rows in `commands.csv` with your own ~30 commands:
`id, image, target, en, bs` (target = the object name from step 2).
- Write the **Bosnian first**, the way you would really say it; then the English meaning.
- Mix: simple (`plava boca`), spatial (`šolja lijevo od kutije`, `iza`, `ispred`),
  comparative (`manja čaša`), everyday words (`flaša`, `šoljica`).
- Decide once what "lijevo" means (as seen from the camera) and keep it.

### 4. Generate the variants (1 min)
```
python make_variants.py
```
Creates `commands_variants.csv` with 5 conditions per command:
`en, bs, bs_nodiac, bs_cyrl, bs_ekav`.
**Check every row with `needs_check = 1`**: the script leaves unknown "ije" words
unchanged (e.g. `kutije` is a case ending, not jat). Fix the ekavian text by hand,
and add new words to `EKAV_WORDS` in `make_variants.py`.

### 5. Run the model (GPU)
```
python run_pilot.py --model Qwen/Qwen2.5-VL-7B-Instruct
python run_pilot.py --model Qwen/Qwen2.5-VL-3B-Instruct   # optional second size
```
About 150 calls per model. The script prints the time per call and can be
stopped and restarted: finished rows are skipped.
Note: Qwen2.5-VL gives boxes in pixels of its resized image; the script rescales
them to the original photo.

### 6. Analyse (1 min)
```
python analyze.py
```
Prints accuracy per condition with 95% intervals (resampling whole photos) and
paired differences against English. Then open `scored.csv` and read the failures.

## Decision gate

| Result | Meaning | Next step |
| --- | --- | --- |
| A condition is clearly worse than English (interval excludes 0) | The effect exists | Full study, with that phenomenon as a main question |
| No overall gap, but failures cluster in one type (Cyrillic, `iza`, missing diacritics) | The effect exists in places | Full study focused on those phenomena |
| No gap anywhere | BCMS is handled well | Reframe as a robustness result ("safe to deploy?") |

With ~30 commands, only large gaps (around 30 points) separate clearly.
Small differences need the full benchmark (~240 commands).

## Files
| File | Purpose |
| --- | --- |
| `annotate.py` | Draw true object boxes on your photos |
| `commands.csv` | Your commands (replace the examples) |
| `make_variants.py` | Make no-diacritics, Cyrillic and ekavian versions |
| `run_pilot.py` | Run Qwen2.5-VL and save raw output + boxes |
| `analyze.py` | Accuracy, intervals, paired differences |
