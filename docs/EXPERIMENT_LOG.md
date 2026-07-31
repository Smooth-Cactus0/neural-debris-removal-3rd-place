# Experiment log

Six working days and twelve submissions — the final phase of the entry, and the phase that
produced the best score. Earlier submissions explored other approaches and are outside the
scope of this log.

Written in order, including the wrong turns, because the leaderboard feedback loop *is* the
method here — with no clean model to validate against, each score was the only ground truth
available.

Compute: a laptop RTX A2000 (8 GB) throughout; from day 4 also a shared RTX A6000 (48 GB),
which trained the same recipe in ~12 minutes instead of ~2.5 hours.

---

## Day 1 — get the ground truth of the setup

* Recovered the environment: Detectron2 0.6 + torch 2.3.1+cu121 on Windows (prebuilt wheel;
  `pillow==9.5.0` for `Image.LINEAR`, `numpy<2`, `--prerelease=allow` for a `black` pin).
* Inspected the checkpoint to recover the anchor configuration (7 aspect ratios), then
  **verified the rebuilt inference path reproduces `sample_submission.csv`** to numerical
  noise. Everything afterwards depends on this.
* EDA on the 20 poison instances: all short (21–70 px), mostly beaded, some comet-like,
  some just short and smooth. Measured star PSF (σ ≈ 1.2–1.6 px) and background (≈11000
  ADU) so synthetic objects could match the real image statistics.
* Confirmed the poisoned model detects synthetic smooth streaks at 0.6–0.85 once
  amplitude ≥ 6000 — so synthetic streaks are a usable stand-in for real ones.
* Noted the organisers' baseline recipe (empty-label fine-tuning) is crippled by its own
  defaults: `MAX_ITER=20` under a 1000-iteration warm-up trains at an effective LR of
  ~2e-6.

**Run A** (empty-label fine-tune, done properly): suppresses poison, but produces 57
brand-new false detections per 200 images and suppresses real streaks nearly as hard.
Rejected. This is what motivated distillation: an unlearning signal with nothing holding
the rest of the model in place is a blunt instrument.

**Runs B, C, D** (distillation-pinned unlearning): poison → 0.000 on all 20, and 0–6
brand-new detections. Hard vs soft suppression target was the main axis.

* Submission 1 (C, hard suppression) → **169.36**
* Submission 2 (D, soft target 0.03) → **155.35**

An adversarial code review of the pipeline (run as a separate pass over every script)
caught two real defects before they cost submissions: the crop classifier mislabelled faint
smooth streaks as beaded — which would have steered model selection towards suppressing
real streaks — and the synthetic box convention was 3–5× too thin for use as a regression
target. Both fixed; the second is why synthetic streaks stayed inputs-only.

## Day 2 — generalise the forgetting

D beating C by 14 points said: residual poison mass is expensive, and gentler suppression
of shared features is better. But D still fired on 26 of 31 *held-out* synthetic poison
objects — it had memorised 20 instances, not learned to reject the concept.

**Run E** — first attempt at concept-level unlearning, with weakened pinning: catastrophic.
Perfect suppression (34/34 labelled), 28 of 33 real streaks destroyed. Never submitted.
Diagnosis: faint/ambiguous synthetic poison plus weak pinning let "forget" generalise onto
real streaks.

**Runs F1, F2, F3** — strong pinning restored, synthetic poison made sparse and bright:

* Submission 3 (F2, λ=4) → **159.75**
* Submission 4 (F3, λ=2.5) → **146.13** ← new best, and held-out poison down to 5/31

## Day 3 — retention, and the first calibration win

Reading F3 > F2 as "retention is the binding constraint", two moves:

* **Run F4** — F3 plus reinforced real-streak replay. Locally the best retention of any run
  (28/33 labelled, box IoU 0.967). Submission 5 → **158.00**. A regression, and the most
  informative one of the competition: F4 emits 165 more detections than F3, and that mass
  costs more than the retained confidence gains.
* **Confidence calibration** — 70% of F3's kept real detections sit *below* the poisoned
  model's confidence, and maCADD charges undershoot ~10× more than overshoot. A uniform
  ×1.15 on F3's unchanged detection set: submission 6 → **143.95**. Free points, no
  retraining.

## Day 4 — over-reading our own insight

Since poison never exceeds 70 px diagonal, long detections "cannot be poison", so boosting
them hardest should be free. Two length-banded boosts:

* Submission 7 (×1.15 / ×1.25 / ×2.0) → **145.67**
* Submission 8 (×1.35 / ×1.55 / ×2.0) → **148.52**

Both *worse* than the uniform ×1.15. The inference was wrong: false-positive cost dominates,
so inflating confidences inflates that cost faster than it recovers undershoot. The
confidence lever was already near its optimum at a mild uniform lift.

## Day 5 — consensus, and a proxy that could not resolve the top

With the confidence lever exhausted, the remaining cost had to be in the detection set
itself. Built a local maCADD proxy (poisoned predictions minus classified poison as a
stand-in for the clean model), calibrated against all 8 leaderboard points: Pearson 0.87 at
ranking detection sets, but unable to reproduce the confidence-boost ordering — so it was
used only to rank sets, never to tune magnitudes.

Candidate search rejected **union/false-negative recovery** (adding back real streaks F3
missed drags in poison and extra detections — the F4 lesson again), and selected 3-model
consensus with per-detection clean-matched confidence:

* Submission 9 (consensus + clean-matched confidence) → **143.66** ← best
* Submission 10 (consensus + ×1.15) → **145.13**

The proxy predicted ≈140 for submission 9. It scored 143.66. Directionally right, wrong on
magnitude.

## Day 6 — a model fleet, and an honest null result

Trained six diverse models on the same recipe (varied seed, LR, iterations, λ) — four on
the A6000, one on the laptop, plus F3 — and ensembled them.

The fleet turned out to be **86–98% overlapping**: same recipe, so consensus ≈ F3 and there
was little diversity to exploit. Prediction-averaging the fleet's own confidences was
*worse* than clean-matched confidence (the de-poisoned models all under-confidence real
streaks, so their average undershoots). A weight-space model soup did not beat F3 either.
The one interpretable gain: the 6-model consensus quiets residual-poison confidence more
(0.51 vs 0.65).

Two candidates were prepared, differing only in box placement:

* Candidate 11 — consensus ≥4/6 + weighted box fusion (targets maCADD's high-IoU weighting)
* Candidate 12 — consensus ≥4/6 + single consensus box

**Neither was ever submitted** — the competition closed with the day-5 submissions standing,
so the entry's final position rests on submission 9. Both CSVs ship in `submissions/` for
completeness, and they carry no score. (An earlier version of this repository described them
as submitted with scores unreported; checking the submission history against the Kaggle API
showed the last submissions on the account are 9 and 10.)

---

## Score trajectory

| day | best score | what moved it |
|---|---|---|
| 1 | 155.35 | distillation-pinned unlearning; soft suppression target |
| 2 | 146.13 | concept-level unlearning (generalised forgetting) |
| 3 | 143.95 | uniform confidence calibration |
| 4 | 143.95 | — (both length-banded boosts regressed) |
| 5 | 143.66 | consensus + per-detection clean-matched confidence |
| 6 | 143.66 | — (fleet ensemble was a null result) |

Final standing: **3rd on the public leaderboard, 2nd on the private leaderboard** — the
private split moved the entry up one place, which suggests the approach was not overfitted
to the public split.

The plateau from day 3 onward is real, though: poison suppression, confidence calibration
and set-cleaning were all close to exhausted, and breaking below ~143 would most likely
need a genuinely different detector rather than more variants of this recipe.
