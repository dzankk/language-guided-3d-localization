# OCID-Ref in Bosnian, Croatian and Serbian

The main benchmark. OCID-Ref (Wang et al., 2021) describes objects in cluttered real table scenes from
OCID (Suchi et al., 2019), for example "The yellow sponge on the front right of the kleenex." The
descriptions are made from templates, so the whole test set (27,513 descriptions) uses only about 135
different words. That made it possible to translate all of it from a word list instead of sentence by
sentence:

> The yellow coarse sponge in fratt of and at the bottom of the green white marker.
> bs: Žuta hrapava spužva ispred i ispod zeleno-bijelog flomastera.
> hr: Žuta hrapava spužva ispred i ispod zeleno-bijelog flomastera.
> sr: Жути храпави сунђер испред и испод зелено-бијелог фломастера.

(Serbian uses "sunđer", which is masculine, so the adjective changes too. "fratt" is a typo in the
original data; it is not carried into the translations.)

## Files

- `leksikon.xlsx` is the word list: every object with its nominative, genitive and gender in each
  standard, every attribute (colour, material, shape, size), every spatial phrase, and Bosnian synonyms.
  Where a word was not obvious I checked how it is used in Bosnian, Croatian and Serbian shops and ads.
- `build_bcms.py` builds every description in en, bs, hr, sr (Latin and Cyrillic) and bs/hr without
  diacritics, with the right case and gender. It also makes a version with each Bosnian synonym.
- `run_ocid.py` runs Qwen2.5-VL on the OCID images and scores each answer three ways: box IoU of at
  least 0.5 with the OCID-Ref box, the box centre on the right object's mask, and the 3D error in cm from
  the depth image.

## Steps

```
python build_bcms.py --lexicon leksikon.xlsx --expressions OCID-Ref/test_expressions.json --out test_bcms.jsonl
python run_ocid.py --check        # mask ids, depth units and camera intrinsics, no GPU
python run_ocid.py --n 2000 --out ocid_results.csv \
    --redi-hr ~/redi/wikitweetweb.hr.tm --redi-sr ~/redi/wikitweetweb.sr.tm
```
`--check` on our copy of OCID: the label images match the OCID-Ref boxes (mean IoU 0.97), depth is in
millimetres, and the camera intrinsics fitted from OCID's point clouds are fx 570.3, fy 570.4,
cx 319.5, cy 239.5.

The 2,000 descriptions are a fixed random sample (seed 2027). The run can be stopped and continued.

## Data

OCID images and OCID-Ref annotations are not included here. Download OCID from
https://researchdata.tuwien.at/records/pcbjd-4wa12 (CC BY 4.0) and OCID-Ref from its authors (MIT).
