# Pilot on RoboRefIt

The first test, done before the main study, to see whether there is any gap at all between English and
Bosnian when Qwen2.5-VL has to find the object a command refers to.

It uses 100 real RGB-D tabletop images from the RoboRefIt test set (testB). For each image I wrote a
Bosnian command, and the scripts make the other versions: without diacritics, in Cyrillic, and in
ekavian. Ekavian is not a standard of Bosnia and Herzegovina, so it was dropped from the later studies.

## Steps

```
pip install -r requirements.txt
hf download luyh20/RoboRefIt --repo-type dataset --include "data/testB-*" --local-dir ~/RoboRefIt
python prepare_roborefit.py --data ~/RoboRefIt/data --n 100   # picks 100 images, writes check_boxes.png
python make_variants.py                                        # en, bs, bs_nodiac, bs_cyrl, bs_ekav
python run_pilot.py --model Qwen/Qwen2.5-VL-7B-Instruct
python run_pilot.py --model Qwen/Qwen2.5-VL-3B-Instruct
python analyze.py                                              # accuracy per condition, paired differences
python breakdown.py                                            # which words and command types fail
```

`run_pilot.py` can be stopped and started again; it skips rows it has already done.
Qwen2.5-VL returns boxes in pixels of its resized image, and the script scales them back to the original.

`commands.csv` holds the 100 commands. The Bosnian text was machine-drafted and then corrected by me.
`annotate.py` is a small tool for drawing boxes on your own photos; I did not need it because RoboRefIt
already has boxes.

## Result

| Condition | 7B | 3B |
| --- | --- | --- |
| English | 81 % | 72 % |
| Bosnian | 75 % | 58 % |
| Bosnian without diacritics | 65 % | 48 % |
| Cyrillic | 75 % | 56 % |

Removing the diacritics cost 10 points in both sizes. Commands that contain no letters with diacritics
stayed the same (82 %), which points at the letters themselves. With 100 commands these are first
estimates; the confirmation study in `../sim` tests them properly.
