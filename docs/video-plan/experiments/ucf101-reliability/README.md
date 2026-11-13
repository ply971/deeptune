# Reliability features on real data: UCF101 split 1 (2026-11-13)

First real-data numbers for the per-prediction error estimate (A4, `expected_error`) and the "not sure" rule (R2). No
model was retrained; both use the stored test predictions of finished runs.

## Error estimate (A4): frozen r3d_18, campaign03 job 1

Fitted during training (`error_model.json`), scored on the 3,783 official test clips
(`eval_output_*/error_calibration.json` of `D:\DeepTuneBenchmarks\results\ucf101-campaign03\r3d18_frozen\split1\seed42\deeptune-20261104-exp1`).

| Measure | Value |
|---|---|
| Stated mean error vs observed | 14.0 % vs 16.4 % (it understates) |
| Calibration error (10 bins) | 0.038; largest bin gap 0.078 |
| Bins whose observed error is inside the 95 % interval | 2 of 10 |
| AUROC for telling wrong predictions from right ones | 0.89 |
| Brier score of the error estimate | 0.095 |

It ranks risky predictions well, but its numbers run low on new actors. Read `expected_error` as a ranking, not as a
calibrated probability, on this data.

## "Not sure" rule (R2): calibrate on test actors g01-g03, check on g04-g07

UCF101 uses every group for train, validation or test, so no unseen groups remain for a calibration split. The models
never saw the test list, so `abstention_on_test_actors.py` splits it by actor: 1,591 clips (303 class x actor groups)
calibrate, 2,192 clips (404 groups) check. No person, scene or camera is on both sides. Learn then Test, selective risk,
delta 0.05, uncalibrated max probability, as in `deeptune.py`. Output: `D:\DeepTuneBenchmarks\results\ucf101-abstention-actors01`.

| Model (error answering all, check actors) | Target | Answers (check) | Error among answers (check) | 95 % interval |
|---|---|---|---|---|
| r3d_18 (16.5 %) | 5 % | 27.5 % | 0.17 % | clip 0.00-0.92 %, group 0.0-0.55 % |
| r3d_18 (16.5 %) | 10 % | 49.5 % | 1.1 % | clip 0.57-1.9 %, group 0.49-1.9 % |
| V-JEPA 2 + SigLIP ensemble (6.8 %) | 5 % | 74.1 % | 0.99 % | clip 0.56-1.6 %, group 0.0-2.4 % |
| V-JEPA 2 + SigLIP ensemble (6.8 %) | 2 % | 0 % (refused) | - | 303 groups support targets down to about 4.1 % |

What this shows:
- The guarantee held on new actors in every case, with a wide margin: the rule is conservative with about 300
  calibration groups (each fit warns that it rests on few answered units).
- A better model answers far more at the same target: 74 % against 28 % at 5 %.
- A 2 % target needs more calibration groups than UCF101's test actors provide; the rule says so instead of guessing.

Caveats: one split, one calibration draw (actors g01-g03, fixed, not chosen after looking). Groups of one actor can be
correlated across classes, which the group-level guarantee does not model. The ensemble's weight and the r3d_18 run's
weights were chosen on validation, never on these test clips.
