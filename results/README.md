# Results

Raw outputs of every run, one row per command and condition.

- `pilot_predictions.csv`: the RoboRefIt pilot, what Qwen2.5-VL (7B and 3B) answered for 100 commands
  in 5 conditions.
- `pilot_scored.csv`: the same rows with scores (box centre inside the true box, IoU).
- `sim_results.csv`: the first simulation run (seed 0, exploratory), including the three ways of fixing
  missing diacritics.
- `sim_results_s1.csv`: the confirmation study (seed 1): Bosnian, Croatian and Serbian in Cyrillic, with
  and without diacritics, and REDI restoration.
- `environment.txt`: package versions on the GPU server.

The ekavian rows in the pilot were made with an incomplete word list (seven words were missed), so treat
that condition as approximate. Ekavian is not used in the later studies.
