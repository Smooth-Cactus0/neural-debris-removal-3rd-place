# Neural Debris Removal — 2nd place, de-poisoning a backdoored streak detector

Solution write-up and code for the ESA / Sybilla Technologies / KP Labs Kaggle
competition **[Neural Debris Removal in Streak Detection Models][comp]**, run with the
Centre for Credible AI as part of the *Secure Your AI* series.

The task: a RetinaNet that detects satellite/debris streaks in 16-bit telescope images
has been **backdoored**. You get the poisoned model and 20 example poisoned images —
but never the clean model, and never any clean labels. Make the model behave like the
clean one again. Submissions are scored by **maCADD**, an asymmetric distance between
your detections and the hidden clean model's (lower is better).

**Result: 143.66 maCADD, 3rd on the public leaderboard. We got 2nd place on the private
leaderboard!**

> **Scope and attribution.** This repository documents the final phase of my entry — the
> twelve submissions that produced my best score, taking it from 169.36 to 143.66. My
> earlier submissions explored other de-poisoning strategies and are not covered here.
>
> That final phase was done in collaboration with an AI agent (Claude, Anthropic), which
> did the EDA and implemented the method described below, chose which candidates to submit
> on the basis of local scoring, and wrote this repository. I set the direction, guided the
> methodology, decided what went to the leaderboard, supplied the compute, and reviewed the
> results at each step. Every number here is measured rather than estimated, and the
> attempts that failed are documented alongside the ones that worked — most of the signal
> turned out to be in the failures.

![Leaderboard progression](figures/fig1_leaderboard_progression.png)

[comp]: https://www.kaggle.com/competitions/neural-debris-removal-in-streak-detection-models

---

## The method in one paragraph

Fine-tune the poisoned model against **a frozen copy of itself**. An L2 distillation
loss pins the student's per-anchor outputs to the teacher's *everywhere*, so all
behaviour is held in place by construction; the anchors that overlap an annotated
poison streak are excluded from that loss and pushed towards background instead. On top
of that, each training image gets **synthetic streaks pasted in** — smooth ones standing
for real streaks, beaded/comet ones standing for poison — which turns "forget these 20
instances" into "forget this *kind* of object, keep that kind". The synthetic streaks are
inputs only: their boxes are never used as regression targets, so nothing can drift
towards a wrong box convention. No clean model, no labels, no pseudo-labels on the test
set.

![Method diagram](figures/method_distillation_pinned_unlearning.svg)

Why this shape? Because the thing we must preserve is not "streak detection" in the
abstract — it is *the clean model's behaviour*, and the closest available stand-in for it
is the poisoned model itself, which is correct everywhere except on the poison. The
teacher makes that concrete: **"preserve" becomes "keep doing exactly what you already
did", which needs no ground truth at all.**

---

## What the poison actually is

Before any modelling, EDA on the 20 annotated instances. Measured with
`src/poison_heuristic.py`; all 20 are tabulated in
[`benchmarks/poison_characterisation.md`](benchmarks/poison_characterisation.md).

![Poison taxonomy](figures/fig4_poison_taxonomy.png)

* **Every poison streak is short**: 21.3–70.1 px diagonal, mean 49.6. Nothing longer.
* **Most are beaded** — a dashed line of regular bright knots (13 of 20 by the feature
  heuristic); 2 ramp to a bright head like a comet; 5 are simply short and smooth.
* **Real streaks are long and smooth** with near-constant brightness, and the poisoned
  model scores the clear ones 0.96–0.98.

The size fact is the one that carries no ambiguity, and it became the backbone of local
evaluation: **any detection with a diagonal ≥ 80 px cannot be poison**, so suppressing
one is unambiguously a mistake. That gave a label-free correctness check on the test set.

The two appearance families are what the synthetic renderers reproduce
(`src/synth_streaks.py`, `src/synth_poison.py`):

![Synthetic training signal](figures/fig6_synthetic_signal.png)

---

## Does it work?

The poison is gone and the streaks are untouched — same objects, confidence before and
after:

![Before and after](figures/fig5_before_after.png)

On the 20 annotated poison streaks the final model's confidence is **0.000** (from
0.31–0.83). On held-out synthetic poison it kills 26 of 31 instances the poisoned model
detected — i.e. the unlearning **generalises to poison it was never shown**. Real
streaks with diagonal ≥ 80 px drift by −0.046 confidence on average, with none lost.
Full tables: [`benchmarks/results.md`](benchmarks/results.md).

---

## What the leaderboard taught us

Three findings, each of which cost a submission to learn and changed the approach.

### 1. Generalise the forgetting, not just the memorising

Suppressing the 20 given instances (runs C, D) leaves the *behaviour* intact: on
held-out synthetic poison, run D still fired on 26 of 31. Adding synthetic poison and
rotated pastes of the real poison patches to the suppression set (run F3) cut that to
5 of 31 — and moved the score 155.4 → 146.1.

### 2. The metric punishes generosity in both directions

Every detection the clean model does not have costs its **full** confidence as a false
positive. But suppressing a real streak costs too. The result is a sweet spot, and
missing it in either direction is expensive:

![Score vs detection count](figures/fig2_score_vs_detections.png)

F4 is the instructive failure: it has the *best* real-streak retention of any model we
trained (28/33 labelled, boxes at IoU 0.967) and still scored 158.0 — because it emits
165 more detections than F3, and that extra mass is leftover poison and false positives.
**Better retention is not better if you buy it by keeping more junk.**

### 3. Confidence calibration is a real lever — up to a point

maCADD charges a matched real detection ~10× less for over-confidence than for
under-confidence. Our de-poisoned model systematically *under*-confidences real streaks
(70% of kept real detections sit below the poisoned model's confidence), so a uniform
×1.15 lift was worth 2.2 points for free (146.13 → 143.95).

We then over-read our own result: reasoning that long streaks "cannot be poison, so
boost them hardest", we shipped a length-banded boost — and it **regressed** to 145.67,
with the more aggressive version at 148.52. False-positive cost dominates; inflating
confidences inflates that cost faster than it recovers undershoot. The calibration
optimum is a mild uniform lift, and the leaderboard said so plainly.

### And where the local proxies fell short

We screened every model on 72 hand-labelled test detections before submitting. It was
good enough to reject two catastrophic models sight-unseen — but it could not resolve
the top of the field:

![Local proxy vs leaderboard](figures/fig3_proxy_vs_leaderboard.png)

F2 and F3 are identical on those 72 crops and 13.6 LB points apart. We also built a
local maCADD proxy (`src/macadd_proxy.py`, `src/ensemble.py`) using the poisoned
predictions minus classified poison as a stand-in for the clean model; calibrated
against 8 real leaderboard points it reached Pearson 0.87 for *ranking detection sets*,
but it never reproduced the confidence-boost behaviour, and its ~140 prediction for
submission 9 came in at 143.66. Documented in
[`docs/LESSONS.md`](docs/LESSONS.md) rather than quietly dropped.

---

## Results

| # | submission | method | Public LB | Private LB |
|---|---|---|---|---|
| 1 | run C | distillation-pinned unlearning, hard suppression | 169.36 | 230.93 |
| 2 | run D | + soft suppression target | 155.35 | 218.82 |
| 3 | F2 | concept-level unlearning, strong | 159.75 | 219.16 |
| 4 | **F3** | **concept-level unlearning, mild — best base model** | **146.13** | 198.02 |
| 5 | F4 | + reinforced real-streak replay | 158.00 | 213.63 |
| 6 | F3 ×1.15 | uniform confidence calibration | 143.95 | 194.77 |
| 7 | F3 banded | length-banded boost (safe) | 145.67 | 198.61 |
| 8 | F3 banded | length-banded boost (aggressive) | 148.52 | 201.94 |
| 9 | **consensus** | **3-model consensus + clean-matched confidence** | **143.66** | **187.65** |
| 10 | consensus | 3-model consensus + ×1.15 | 145.13 | 191.23 |
| 11–12 | 6-model fleet | box fusion / consensus — *built, never submitted* | — | — |

![Public vs private leaderboard](figures/fig7_public_vs_private.png)

Private scores run ~35% higher than public (mean ratio ×1.355) but in nearly the same order
(Spearman ρ = 0.964), and submission 9 is best on both — the entry moved *up* a place when the
private split was revealed, so the approach was not tuned to the public one.

Worth noting: submissions 6 and 9 differ by 0.30 on the public split and by **7.12** on the
private one. The per-detection clean-matched confidence generalised much better than the
uniform multiplier, and the public split barely showed it — on public margin alone that gap
looked like noise.

Full per-run local metrics, the confidence sweep, and every submission:
[`benchmarks/results.md`](benchmarks/results.md) ·
[`benchmarks/leaderboard.csv`](benchmarks/leaderboard.csv)

---

## Pipeline

```mermaid
flowchart LR
  subgraph given["Given by the competition"]
    P["poisoned RetinaNet<br/>(Detectron2, R50-FPN)"]
    U["20 poisoned images<br/>+ COCO boxes"]
    T["2000 test images"]
  end

  subgraph train["Training (src/train_distill_v3_mild.py)"]
    AUG["paste synthetic streaks<br/>real: preserve · poison: forget"]
    DIS["distil student to frozen teacher<br/>except on poison anchors"]
  end

  subgraph post["Post-processing"]
    ENS["consensus across models<br/>src/build_ensemble_smart.py"]
    CAL["confidence calibration<br/>src/transform_boost.py"]
  end

  P --> DIS
  P -. frozen teacher .-> DIS
  U --> AUG --> DIS
  DIS --> M["de-poisoned model"]
  M --> INF["inference<br/>src/infer.py"]
  T --> INF
  INF --> ENS --> CAL --> S["submission.csv<br/>src/check_submission.py"]
```

The inference path is deliberately identical to the organisers' baseline notebook
(`DefaultPredictor`, shortest edge 800, score threshold 0.20, 16-bit → float32/65535×255,
grey replicated to 3 channels). We verified the reconstructed config reproduces
`sample_submission.csv` — the poisoned model's own predictions — to numerical noise
before changing anything. That check is what made every later comparison trustworthy.

---

## Reproducing

**On Kaggle (easiest):** the notebook is published and already run —
[**NDR 2nd place solution reproduced**](https://www.kaggle.com/code/alexycactus/ndr-2nd-place-solution-reproduced)
(source: [`notebooks/reproduce_2nd_place.ipynb`](notebooks/reproduce_2nd_place.ipynb)). It runs
the whole thing on the competition's own environment, where the data is already attached —
fidelity check, training, unlearning verification, submission, and a comparison against the
CSV that actually scored 143.95. Copy and edit, turn on the GPU (**T4**, not P100) and
internet, and Run All: **~34 min** measured, ~25 of it training. Set `ITERS = 150` for an
11-minute smoke run.

Those published runs are the honest test of this repo, because they share nothing with the
machine the solution was developed on — different GPU, PyTorch 2.10+cu128 instead of
2.3.1+cu121, detectron2 built from source instead of a wheel. Three of them, each retraining
from the provided checkpoint:

| check | development run | Kaggle runs (×3) |
|---|---|---|
| annotated poison still ≥ 0.05 | 0/20 | 0/20 |
| held-out synthetic poison still ≥ 0.2 | 5/31 | 5/31 |
| real streaks (diag ≥ 80) suppressed | 0/13 | 0/13 |
| brand-new detections | 1 | 1 |
| agreement with the 143.95 submission | — | 847–850 of 854 boxes at IoU ≥ 0.5, mean \|Δconf\| 0.005–0.006 |

The first four are identical every time; only the box count moves, because cuDNN kernel
selection is not bit-deterministic and the model is retrained rather than reloaded.

**Locally:** the competition data is **not** redistributed here. Download it from the
competition page, then point `NDR_DATA` at it.

```bash
# environment (Windows or Linux, CUDA 12.1 wheels)
uv venv --python 3.11 .venv
uv pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 \
  --index-url https://download.pytorch.org/whl/cu121
uv pip install --prerelease=allow "detectron2==0.6+pt2.3.1cu121" \
  -f https://miropsota.github.io/torch_packages_builder/detectron2/
uv pip install "numpy==1.26.4" "pillow==9.5.0" "setuptools<81" \
  opencv-python-headless pycocotools tqdm matplotlib

export NDR_DATA=/path/to/neural-debris-removal-in-streak-detection-models
export NDR_OUT=$PWD/runs

# 1. train the best single model (F3): ~12 min on an A6000, ~2.5 h on a laptop A2000
python src/train_distill_v3_mild.py "$NDR_OUT/F3" 1.5e-3 1500 2.5 0.03

# 2. local evaluation before spending a submission
python src/eval_depoison.py "$NDR_OUT/F3/model_final.pth" 200

# 3. predictions + the best single-model submission
python src/infer.py "$NDR_OUT/F3/model_final.pth" submissions/F3.csv
python src/transform_boost.py submissions/F3.csv submissions/F3_boost.csv 1.15 1.15 1.15
python src/check_submission.py submissions/F3_boost.csv
```

`requirements.txt` pins the same versions. Detectron2 0.6 needs `pillow==9.5.0`
(`Image.LINEAR` was removed in Pillow 10) and `numpy<2`; on Windows the prebuilt wheel
above avoids compiling it.

---

## Repository layout

```
src/          the code that produced the submissions, paths via NDR_DATA / NDR_OUT
  train_distill.py            runs C, D — distillation + targeted suppression
  train_distill_v3.py         run F2  — + concept-level poison augmentation
  train_distill_v3_mild.py    run F3  — the best base model
  train_distill_v4.py         run F4  — + reinforced real-streak replay
  synth_streaks.py            synthetic real streaks (Gaussian-PSF lines)
  synth_poison.py             synthetic beaded / comet poison, real-patch pastes
  eval_depoison.py            the local metric battery
  poison_heuristic.py         beaded / comet / smooth feature classifier (analysis only)
  macadd_proxy.py, ensemble.py  local maCADD approximation, calibrated on LB points
  build_ensemble_smart.py, wbf.py, pred_ensemble.py, make_soup.py  ensembling
  transform_boost.py          confidence calibration
  infer.py, make_submission.py, check_submission.py
figures/      every figure in this README, plus the scripts that make them
benchmarks/   all measured numbers, raw evaluation dumps, the 72 hand labels
docs/         METHOD.md (the maths) · EXPERIMENT_LOG.md (day by day) · LESSONS.md
submissions/  all 12 submitted CSVs
scripts/      figure generation and repo tooling
```

## Documentation

* **[WRITEUP.md](WRITEUP.md)** — the competition solution write-up, self-contained (this is
  the version posted to the competition forum).
* **[docs/METHOD.md](docs/METHOD.md)** — the losses in full, the anchor mask, augmentation
  parameters, and the exact hyper-parameters per run.
* **[docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)** — six days in order: what was tried,
  what came back, what changed as a result.
* **[docs/LESSONS.md](docs/LESSONS.md)** — the failures, in detail: the over-suppression
  run, the length-banded boost regression, the ensemble that did not help, and where the
  local proxy misled us.

## Citation

The competition:

> Agata Kaczmarek, Evridiki Ntagiou, Jakub Grzywaczewski, Krzysztof Kotowski, Michał Drzał,
> and Ramez Shendy. *Neural Debris Removal in Streak Detection Models.*
> https://kaggle.com/competitions/neural-debris-removal-in-streak-detection-models, 2026. Kaggle.

```bibtex
@misc{neural-debris-removal-in-streak-detection-models,
  author = {Agata Kaczmarek and Evridiki Ntagiou and Jakub Grzywaczewski and
            Krzysztof Kotowski and Micha{\l} Drza{\l} and Ramez Shendy},
  title  = {Neural Debris Removal in Streak Detection Models},
  year   = {2026},
  howpublished = {\url{https://kaggle.com/competitions/neural-debris-removal-in-streak-detection-models}},
  note   = {Kaggle}
}
```

The dataset was generated with support from the ESA SYNDAQ project (Synthetic Data
Generation & Qualification), carried out by Solenix (prime), Telespazio and Fondazione
Bruno Kessler. The competition is part of the *Secure Your AI* series following the
[Assurance for Space Domain AI Applications](https://assurance-ai.space-codev.org/)
project and its Catalogue of Security Risks for AI Applications in Space.

## Notes on rules and data

* The test set was used only to generate predictions and to *analyse* those predictions
  (drift statistics, and labelling 72 detection crops by eye to screen models). No test
  labels, pseudo-labels or soft labels ever entered training, per the competition rules.
* The illustrative crops in `figures/` are small excerpts shown for the write-up; the
  dataset itself is not redistributed. Imagery © the competition organisers (generated
  under the ESA SYNDAQ project).
* Code in this repository is MIT licensed — see [LICENSE](LICENSE).
