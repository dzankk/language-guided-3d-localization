# Language-guided object recognition and 3D localization in Bosnian, Croatian and Serbian

Seminar project for Robotics Fundamentals at the Faculty of Electrical Engineering, University of Sarajevo (2026/27).

A robot gets a description of an object, for example "the red cup on the left" or "crvena šolja lijevo".
A vision-language model (Qwen2.5-VL) finds the object in the camera image, and the depth image turns the
2D box into a 3D position that a gripper could go to.

I want to know how well this works for people in Bosnia and Herzegovina. That means the three standard
languages used here (Bosnian, Croatian and Serbian, all ijekavian), Serbian in Cyrillic as well as Latin,
and text typed without diacritics (č, ć, š, ž, đ), which is how many people write on phones.
I also test whether restoring the diacritics automatically with REDI (Ljubešić et al., 2016) closes the gap.

## What is in the repository

- `pilot/`: a first test on real RGB-D images from RoboRefIt (100 commands, Qwen2.5-VL 7B and 3B).
- `sim/`: PyBullet table scenes with a camera like the RealSense D435i, the full path from text to box
  to 3D position, and the confirmation study.
- `ocid/`: the main benchmark, made by translating the OCID-Ref test set into Bosnian, Croatian and
  Serbian, and the scripts that run and score it on the real OCID images.
- `results/`: the raw outputs of every run (CSV).

## Results so far

Pilot on real images (RoboRefIt). In both model sizes, removing the diacritics cost about 10 points
compared with Bosnian written correctly (7B: 75 to 65 %, 3B: 58 to 48 %). Commands that have no letters
with diacritics did not change, which suggests the loss really comes from the missing letters.

Confirmation study in simulation (new scenes, seed 1, 350 commands, Qwen2.5-VL 7B). I wrote the
hypotheses and the analysis down before running it. All five were supported (paired bootstrap,
Holm-corrected, p < 0.001 for each):

| Comparison | Difference in grounding accuracy |
| --- | --- |
| Bosnian without diacritics vs. Bosnian | -6.3 points |
| Croatian without diacritics vs. Croatian | -7.7 points |
| Bosnian without diacritics, restored with REDI | +6.3 points (back to the level with diacritics) |
| Croatian without diacritics, restored with REDI | +7.7 points (back to the level with diacritics) |
| Serbian in Cyrillic vs. Bosnian (same words) | -9.4 points |

Two things to keep in mind. The REDI result depends on the diacritic result, so they are not independent
findings. And in the real-image pilot the Cyrillic condition did not drop, so the Cyrillic gap still has
to be confirmed on real images. That is what the OCID benchmark is for.

## Running it

The simulation confirmation study:
```
cd sim && pip install -r requirements.txt
git clone https://github.com/clarinsi/redi.git ~/redi
python sim_scene.py --scenes 100 --out scenes_s1 --seed 1
python run_sim_pipeline.py --model Qwen/Qwen2.5-VL-7B-Instruct --design bih --seed 1 --scenes scenes_s1 \
    --out sim_results_s1.csv --redi-hr ~/redi/wikitweetweb.hr.tm --redi-sr ~/redi/wikitweetweb.sr.tm
python sim_analyze.py sim_results_s1.csv
```
The pilot and the OCID benchmark have their own READMEs. Everything was run with transformers 5.27.1
on one NVIDIA L40S.

## Data and licences

- RoboRefIt (Lu et al., 2023) is CC BY 4.0.
- OCID (Suchi et al., 2019) is CC BY 4.0.
- OCID-Ref (Wang et al., 2021) is MIT.

None of the images are copied into this repository; the scripts read them from where you downloaded them.
REDI is Apache-2.0; `sim/redi3.py` is my Python 3 port of its lexicon part.

I checked the Bosnian translations as a native speaker. Croatian and Serbian are still being checked by
native speakers of those standards.

## Author

Džana Kopić
