# Benchmarks

Two kinds of number appear here and they should not be confused:

* **Public LB** — the competition's own maCADD score, computed by Kaggle against the
  hidden clean model. Ground truth, lower is better. Only available for what we submitted.
* **Local metrics** — proxies we built to screen models *before* spending a submission.
  Every one of them is measurable without the clean model and without touching test labels.

## Local proxy metrics — what each one asks

| metric | question it asks | how it is measured |
|---|---|---|
| `poison@unlearn` | did the poison actually get unlearned? | confidence on the 20 annotated poison streaks in the unlearn set (want 0) |
| `synth-real kept` | did generic streak detection survive? | synthetic smooth streaks pasted on unlearn images, seed held out from training |
| `synth-poison killed` | did unlearning *generalise* past the 20 given instances? | synthetic beaded/comet poison, seed 888, never seen in training |
| `long-real drift` | are provably-real detections intact? | test detections with diagonal ≥ 80 px — longer than any poison instance (max 70.1 px) |
| `labelled 72` | poison vs real, judged by eye | 72 test detections labelled by hand (34 poison / 33 real / 5 junk), see `labelled_crops.json` |

## Every trained model

Runs A/B/E/F1 were rejected locally and never submitted. `dets` is the number of
detections the model emits over the 2000 test images at the 0.20 threshold; the
poisoned model emits 2593.

| run | recipe | dets | poison@unlearn (≥0.2 of 20) | synth-real lost | synth-poison still ≥0.2 | long-real drift | labelled poison supp. | labelled real kept | Public LB |
|---|---|---|---|---|---|---|---|---|---|
| poisoned model | *the model we were given* | 2593 | 20/20 | — | 31/31 | — | 0/34 | 33/33 | not submitted |
| A | empty-label fine-tune (baseline recipe) | — | 5/20 | 0 | — | −0.??\* | — | — | not submitted |
| B | distillation + targeted suppression, λ=1 | — | 4/20 | 2 | — | −0.065 | 24/34 | 21/33 | not submitted |
| C | + hard suppression, λ=4, 1200 it | 1404 | 0/20 | 0 | — | −0.005 | 24/34 | 27/33 | **169.36** |
| D | + soft target 0.03 | 1170 | 0/20 | 0 | 26/31 | −0.048 | 26/34 | 26/33 | **155.35** |
| E | concept-level, weak pinning | — | 0/20 | 17 | 1/31 | −0.381 | 34/34 | 5/33 | not submitted |
| F1 | D, longer (2000 it), λ=6 | — | 0/20 | 0 | 28/31 | −0.025 | 24/34 | 26/33 | not submitted |
| F2 | concept-level, strong pinning, λ=4 | 758 | 0/20 | 0 | 2/31 | −0.055 | 32/34 | 23/33 | **159.75** |
| **F3** | **concept-level, mild, λ=2.5** | **854** | **0/20** | **0** | **5/31** | **−0.046** | **31/34** | **23/33** | **146.13** |
| F4 | F3 + reinforced real-streak replay | 1019 | 0/20 | 0 | 6/31 | −0.032 | 27/34 | 28/33 | **158.00** |

\* run A predates the drift metric in its final form; its failure was unambiguous
anyway (57 brand-new false detections per 200 images, versus 0–6 for every
distillation run).

Two entries deserve attention:

* **E is the cautionary run.** Perfect suppression (34/34, and 30 of 31 held-out
  synthetic poison killed) bought at the cost of 28 of 33 real streaks. Local
  screening caught it; it never reached the leaderboard.
* **F2 and F3 are indistinguishable on the labelled crops** (both 23/33 real kept,
  32 vs 31 poison suppressed) yet 13.6 LB points apart. The difference is total
  detection count — 758 vs 854 — which a 72-crop sample cannot see. This is the
  clearest evidence that our local proxies were directionally useful but not
  sufficient.

## The twelve submissions covered here

These are the final twelve submissions of the entry — the ones this repository documents.
Earlier submissions, exploring other approaches, are not included.

| # | file | built from | change | Public LB | Private LB |
|---|---|---|---|---|---|
| 1 | `submission_1_distill_unlearn_runC.csv` | C | raw predictions | 169.3592 | 230.9269 |
| 2 | `submission_2_distill_unlearn_runD_aggressive.csv` | D | raw predictions | 155.3521 | 218.8206 |
| 3 | `submission_3_concept_unlearn_F2.csv` | F2 | raw predictions | 159.7469 | 219.1646 |
| 4 | `submission_4_concept_unlearn_F3_mild.csv` | F3 | raw predictions | 146.1265 | 198.0228 |
| 5 | `submission_5_concept_retention_F4.csv` | F4 | raw predictions | 157.9992 | 213.6260 |
| 6 | `submission_6_F3_boost115.csv` | F3 | all confidences × 1.15 | 143.9542 | 194.7698 |
| 7 | `submission_7_F3_longmax_safe.csv` | F3 | length-banded boost ×1.15 / ×1.25 / ×2.0 | 145.6680 | 198.6057 |
| 8 | `submission_8_F3_recover_aggressive.csv` | F3 | length-banded boost ×1.35 / ×1.55 / ×2.0 | 148.5240 | 201.9395 |
| 9 | `submission_9_consensus_smart.csv` | F2+F3+F4 | consensus ≥2 + clean-matched confidence | **143.6582** | **187.6500** |
| 10 | `submission_10_consensus_f3boost.csv` | F2+F3+F4 | consensus ≥2 + ×1.15 | 145.1347 | 191.2314 |
| 11 | `submission_11_fleet_wbf_localization.csv` | 6-model fleet | consensus ≥4 + weighted box fusion | *built, never submitted* | — |
| 12 | `submission_12_fleet_consensus_smart.csv` | 6-model fleet | consensus ≥4 + clean-matched confidence | *built, never submitted* | — |

Private scores sit uniformly above the public ones — mean ratio **×1.355** (range
1.31–1.41) — so the private split is harder rather than differently ordered. Ordering is
nearly but not entirely preserved: **Spearman ρ = 0.964**, with 6 of the 10 submissions
shifting by one rank. Same submission is best on both splits (9). This stability is
consistent with the entry moving *up* a place when the private split was revealed rather
than down.

One detail worth reading twice: submissions 6 and 9 are separated by **0.30** points on the
public split (143.95 vs 143.66) but by **7.12** on the private one (194.77 vs 187.65). The
per-detection clean-matched confidence generalised considerably better than the uniform
×1.15 multiplier, and the public split barely showed it. Had we picked on public margin
alone the difference would have looked like noise.

Best reported public score among these: **143.6582** (submission 9). Final standing:
**3rd on the public leaderboard, 2nd on the private leaderboard.** Submissions 11 and 12
were made after the last public scores recorded here, so their individual scores are not
listed — but they were part of the entry that placed on the private leaderboard.

## The confidence-calibration sweep

Submissions 6–8 vary only the confidence transform applied to F3's fixed
detection set. They map out the calibration optimum directly on the leaderboard:

| transform | short (<55 px) | mid (55–80) | long (≥80) | Public LB |
|---|---|---|---|---|
| none | ×1.00 | ×1.00 | ×1.00 | 146.13 |
| uniform | ×1.15 | ×1.15 | ×1.15 | **143.95** |
| length-banded, safe | ×1.15 | ×1.25 | ×2.00 | 145.67 |
| length-banded, aggressive | ×1.35 | ×1.55 | ×2.00 | 148.52 |

A mild uniform lift helps; pushing further hurts, and pushing the long streaks
hardest hurts most. See `docs/LESSONS.md` — this is where our reading of the metric
was wrong and the leaderboard corrected it.

## Reproducing the local metrics

```bash
export NDR_DATA=/path/to/competition/data
python src/eval_depoison.py  runs/F3/model_final.pth  200   # all local metrics for one model
python src/compare_labeled.py                                # labelled-crop table, all runs
python scripts/characterise_poison.py                        # poison_characterisation.md
```

`eval_dump_run_*.json` in this directory are the raw per-detection outputs of those
evaluation runs (confidence before and after, per sampled test detection), so the
tables above can be recomputed without a GPU.
