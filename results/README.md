# Results

| File | What it is |
| --- | --- |
| `pilot_predictions.csv` | Pilot on RoboRefIt testB: raw model outputs (100 commands x 5 spelling conditions, Qwen2.5-VL 7B and 3B) |
| `pilot_scored.csv` | The same, scored (centre-in-box and IoU) |
| `sim_results.csv` | Exploratory simulation run (seed 0): EN, BS and spelling variants, plus hint, VLM and REDI fixes |
| `sim_results_s1.csv` | Pre-registered confirmation study (seed 1): Bosnian, Croatian, Serbian (Cyrillic), with and without diacritics, REDI restoration |
| `environment.txt` | Package versions on the GPU server (pip freeze) |

Note: the ekavian condition in the pilot was produced with an incomplete word list and is being re-run.
