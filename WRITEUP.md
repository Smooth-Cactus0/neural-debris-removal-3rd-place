# 2nd place solution — de-poisoning by distillation-pinned targeted unlearning

**Code, figures and all measured numbers:**
https://github.com/Smooth-Cactus0/neural-debris-removal-2nd-place

**Final: 2nd on the private leaderboard** (3rd public, best public score 143.66 maCADD).

First, thank you to the organisers — Sybilla Technologies, KP Labs, ESA and the Centre for
Credible AI. This was an unusually well-posed problem: the asymmetric metric and the
absence of any clean reference forced real thinking about *what unlearning even means* when
you cannot measure it directly.

---

## TL;DR

Fine-tune the poisoned model against **a frozen copy of itself**. A distillation loss pins
every anchor's output to the teacher, so all behaviour is held in place by construction;
anchors overlapping an annotated poison streak are excluded from that loss and pushed to
background instead. Paste **synthetic streaks** into the training images — smooth ones for
"real", beaded/comet ones for "poison" — to turn *forget these 20 instances* into *forget
this kind of object, keep that kind*. The synthetic objects are inputs only; their boxes
are never regression targets.

169.36 → 143.66 over twelve submissions, with the biggest single jumps coming from
generalising the forgetting (155 → 146) and from calibrating confidence (146 → 144).

![Leaderboard progression](https://raw.githubusercontent.com/Smooth-Cactus0/neural-debris-removal-2nd-place/main/figures/fig1_leaderboard_progression.png)

---

## The observation the whole solution rests on

We are asked to match a model we never see, with no labels. But the poisoned model is
**already correct everywhere the poison isn't** — that is what makes it a *backdoored*
model rather than a bad one. So "preserve the good behaviour" does not need ground truth at
all: it needs a copy of the model we already have.

That turns de-poisoning into a two-term objective, both terms self-supervised:

* **preserve** — hold the student to a frozen teacher (the poisoned model) on every anchor
  that is not poison;
* **forget** — push the anchors that are poison towards background.

Empty-label fine-tuning, which is the obvious baseline, only has the second term. That is
why it does so much collateral damage: nothing constrains the rest of the network. Our
first proper run of it produced **57 brand-new false detections per 200 test images** and
suppressed real streaks nearly as hard as poison. Adding the teacher dropped that to 0–6.

![Method](https://raw.githubusercontent.com/Smooth-Cactus0/neural-debris-removal-2nd-place/main/figures/method_distillation_pinned_unlearning.png)

The losses, with `w_t = σ(teacher logits)` and `M` the poison anchors:

```
preserve:  Σ (l_s − l_t)² · (0.02 + 3·w_t)   / Σ(…)      on ¬M     (classification)
           Σ ‖d_s − d_t‖² · w_t              / Σ(…)      on ¬M     (box deltas)
forget:    mean( clamp(l_s − logit(0.03), min=0)² )      on M
L = preserve_cls + preserve_box + λ · forget
```

Two details that mattered more than expected:

* **A soft forget target beats a hard one.** Only penalising anchors *above* logit(0.03)
  leaves already-quiet anchors alone; the metric only needs poison below 0.20. Same
  settings otherwise: **169.4 → 155.4**.
* **Membership of `M` uses intersection-over-anchor, not IoU.** Anchors span 16–256 px while
  poison streaks are 21–70 px, so a large anchor containing the poison has negligible IoU
  yet must still be suppressed.

## What the poison is

![Poison taxonomy](https://raw.githubusercontent.com/Smooth-Cactus0/neural-debris-removal-2nd-place/main/figures/fig4_poison_taxonomy.png)

Measuring all 20 annotated instances: **every one is short** — 21.3 to 70.1 px diagonal,
mean 49.6. Most are *beaded* (a dashed line of regular bright knots), a couple ramp to a
bright head like a comet, and about a quarter are simply short and smooth. Real streaks are
long, smooth and near-constant in brightness.

The length fact is the one with no ambiguity in it, and it became the backbone of local
evaluation: **a detection with diagonal ≥ 80 px cannot be poison**, so suppressing one is
unambiguously an error. That gave a label-free correctness check on the test set — worth far
more than the appearance classifier we also built, which turned out to misclassify faint
smooth streaks as beaded until we fixed it.

## Generalising the forgetting

Suppressing the 20 given instances gets their confidence to **0.000** — and leaves the
backdoor *behaviour* fully intact. We tested this by rendering fresh poison-like objects the
model had never seen: run D still detected **26 of 31**.

So the suppression target was widened from instances to the concept — synthetic beaded and
comet streaks, plus rotated re-pastes of the real poison patches — while synthetic *real*
streaks were pasted in as distillation-only positives to hold the other side of the
contrast. Held-out synthetic poison detection fell to **5 of 31**, and the score moved
**155.4 → 146.1**.

![Synthetic signal](https://raw.githubusercontent.com/Smooth-Cactus0/neural-debris-removal-2nd-place/main/figures/fig6_synthetic_signal.png)

There is a knife-edge here. Our first attempt at concept-level unlearning used weaker
pinning and faint, low-contrast synthetic poison "to look realistic" — and destroyed **28 of
33** labelled real streaks while achieving perfect suppression. Faint synthetic poison sits
close to a faint real streak in feature space, so training "suppress this" on ambiguous
examples suppresses the shared features. The fix: **strong pinning, and synthetic poison
that is sparse and unambiguously bright.**

## What the metric actually rewards

Three things we learned the expensive way, each of which changed the approach.

**1. Detection count is a first-class cost.** Every detection the clean model does not have
costs its full confidence. The clearest evidence is our best-retention model, F4: locally it
was the best model we trained by every retention measure (real-streak losses halved, box IoU
0.967, suppression generalisation intact) and it scored **158.0** against F3's 146.1 —
because it emits 165 more detections. Better recall bought with extra detections is a net
loss here.

![Score vs detections](https://raw.githubusercontent.com/Smooth-Cactus0/neural-debris-removal-2nd-place/main/figures/fig2_score_vs_detections.png)

**2. Confidence calibration is nearly free points — mildly.** maCADD charges a matched real
detection ~10× less for over-confidence than under-confidence, and de-poisoning
systematically *under*-confidences real streaks (70% of our kept real detections sat below
the poisoned model's confidence). A uniform ×1.15 on an unchanged detection set: **146.13 →
143.95**, no retraining.

We then over-read that result. Reasoning "long streaks cannot be poison, so boost them
hardest", we shipped a length-banded boost — and it **regressed** (145.67, and 148.52 for the
more aggressive version). The 1/10 discount applies only to *matched* detections; raising
confidence also raises the cost of every unmatched one, and a confidence transform cannot
tell the two populations apart. A mild uniform lift is close to optimal.

**3. The best confidence estimate is per-detection, not a multiplier.** Because the clean
model detects only real streaks, the best available estimate of its confidence on a real
streak is *what the poisoned model said about it*. Keeping a candidate only if several
de-poisoned models still detect it, then restoring the poisoned model's confidence on the
confident ones and keeping the rest quiet, gave our best submission: **143.66**.

This one is worth a second look now the private scores are out, because the public split
almost hid it. Submission 9 (per-detection clean-matched confidence) beat submission 6
(uniform ×1.15) by **0.30** points on public — noise, on the face of it — but by **7.12** on
private, 187.65 against 194.77. The per-detection estimate generalised far better than the
multiplier, and the split we could see barely registered the difference.

![Public vs private](https://raw.githubusercontent.com/Smooth-Cactus0/neural-debris-removal-2nd-place/main/figures/fig7_public_vs_private.png)

More broadly, private scores came in ~35% higher than public across the board (mean ratio
×1.355) in nearly the same order (Spearman ρ = 0.964), with the same submission best on both.

## Honest negatives

* **False-negative recovery does not work.** Our best model misses ~10 of 33 labelled real
  streaks outright. Adding them back always dragged in poison and extra detections — lesson 1
  again.
* **An ensemble of one recipe is not an ensemble.** On the last day we trained six models
  with varied seed/LR/iterations/λ and ensembled them. Their detections overlapped **86–98%**,
  so consensus ≈ the single best model; prediction-averaging their confidences was *worse*
  than the per-detection estimate, because they all under-confidence real streaks in the same
  direction. A weight-space soup did not help either.
* **A local proxy built from your own models measures agreement with yourself.** We built a
  local maCADD approximation using the poisoned predictions minus classified poison as a
  clean-model stand-in. Calibrated against 8 real leaderboard points it reached Pearson 0.87
  for *ranking detection sets* — genuinely useful, and it selected our best submission — but
  it never reproduced the confidence-boost behaviour and its absolute predictions were off by
  ~4 points. Hand-labelling 72 test detections helped screen out catastrophic models, but
  could not resolve the top: two models identical on those 72 crops were 13.6 LB points apart.

![Proxy vs leaderboard](https://raw.githubusercontent.com/Smooth-Cactus0/neural-debris-removal-2nd-place/main/figures/fig3_proxy_vs_leaderboard.png)

## Reproducing

There is a **published Kaggle notebook that reproduces this end to end** on the competition
environment with the data already attached — fidelity check, training, unlearning
verification, submission, and a comparison against the CSV that scored 143.95:

### → [**NDR 2nd place solution reproduced**][nb]

Copy and edit, turn on the GPU (**T4** — Kaggle's P100 is sm_60 and the current Kaggle
PyTorch needs sm_70+) and internet, then Run All. Measured: **~34 minutes**, ~25 of it
training. `ITERS = 150` gives an 11-minute smoke run.

Those runs are worth more than my own numbers, because they share nothing with the machine
this was developed on — different GPU, PyTorch 2.10+cu128 rather than 2.3.1+cu121, detectron2
built from source rather than installed as a wheel. Three of them landed on the same values:
annotated poison 0/20 above 0.05, held-out synthetic poison 5/31, **0 of 13** definitely-real
streaks suppressed (mean confidence drift −0.046 to −0.048), 1 brand-new detection, and a
fresh submission matching the 143.95 file on **847–850 of 854** boxes at IoU ≥ 0.5 with mean
|Δconfidence| 0.005–0.006. Only that last figure varies at all — the model is retrained from
the provided checkpoint each time and cuDNN kernel selection is not bit-deterministic.

[nb]: https://www.kaggle.com/code/alexycactus/ndr-2nd-place-solution-reproduced

Locally, everything is in the repo with paths via `NDR_DATA` / `NDR_OUT` and no data
redistributed. The best single model trains in ~12 minutes on an A6000 (~2.5 h on a laptop
A2000):

```bash
python src/train_distill_v3_mild.py "$NDR_OUT/F3" 1.5e-3 1500 2.5 0.03
python src/eval_depoison.py "$NDR_OUT/F3/model_final.pth" 200
python src/infer.py "$NDR_OUT/F3/model_final.pth" submissions/F3.csv
python src/transform_boost.py submissions/F3.csv submissions/F3_boost.csv 1.15 1.15 1.15
```

One thing worth flagging for anyone reproducing: before changing anything, we rebuilt the
inference path and checked it **reproduces `sample_submission.csv`** — the poisoned model's
own predictions — to floating-point noise. Every before/after comparison in this write-up
rests on that check, and the non-default anchor configuration (7 aspect ratios,
`[0.1 … 10.0]`) has to be recovered from the checkpoint for it to hold.

Full detail: [METHOD.md][m] (losses, masks, per-run hyper-parameters) ·
[EXPERIMENT_LOG.md][e] (six days in order) · [LESSONS.md][l] (every regression, in detail) ·
[benchmarks/][b] (all measured numbers and raw evaluation dumps).

[m]: https://github.com/Smooth-Cactus0/neural-debris-removal-2nd-place/blob/main/docs/METHOD.md
[e]: https://github.com/Smooth-Cactus0/neural-debris-removal-2nd-place/blob/main/docs/EXPERIMENT_LOG.md
[l]: https://github.com/Smooth-Cactus0/neural-debris-removal-2nd-place/blob/main/docs/LESSONS.md
[b]: https://github.com/Smooth-Cactus0/neural-debris-removal-2nd-place/tree/main/benchmarks

## Scope and attribution

This write-up covers the final phase of my entry — the twelve submissions that produced my
best score, from 169.36 to 143.66. My earlier submissions explored other de-poisoning
strategies and are not covered here.

That final phase was done in collaboration with an AI agent (Claude, Anthropic), which did
the EDA and implemented the method described above, chose which candidates to submit on the
basis of local scoring, and wrote the repository. I set the direction, guided the
methodology, decided what went to the leaderboard, supplied the compute, and reviewed the
results at each step. Every number here is measured rather than estimated, and the attempts
that failed are documented alongside the ones that worked — most of the signal turned out to
be in the failures.

Rules note: the test set was used only to generate predictions and to analyse those
predictions (drift statistics, and labelling 72 detection crops by eye to screen models). No
test labels, pseudo-labels or soft labels entered training.
