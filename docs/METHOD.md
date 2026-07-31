# Method

## 0. Reconstructing the environment the poisoned model lives in

The checkpoint is a Detectron2 RetinaNet with a non-default anchor configuration. Nothing
downstream is meaningful until inference is byte-comparable to the organisers' baseline,
so that came first (`src/ndr_common.py`):

| setting | value |
|---|---|
| base config | `COCO-Detection/retinanet_R_50_FPN_3x.yaml` |
| `MODEL.RETINANET.NUM_CLASSES` | 1 |
| `ANCHOR_GENERATOR.SIZES` | `[[16], [32], [64], [128], [256]]` |
| `ANCHOR_GENERATOR.ASPECT_RATIOS` | `[[0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]]` — 7 per level, for near-linear objects |
| `SCORE_THRESH_TEST` | 0.20 |
| inference | `DefaultPredictor`, shortest edge 800 |
| image loading | `cv2.IMREAD_UNCHANGED` → `float32 / 65535 × 255` → clip → grey replicated to 3 channels |

**Validation:** running this on the test set reproduces the provided
`sample_submission.csv` (which *is* the poisoned model's own output) to ~1e-3 in
confidence and ~0.02 px in box coordinates — i.e. floating-point noise. Every later
"before → after" comparison rests on that.

The checkpoint inspection that recovered the head shapes (`cls_score` 7×256×3×3 ⇒
7 anchors × 1 class; `bbox_pred` 28 ⇒ 7 × 4) is what pinned the anchor configuration.

## 1. Distillation-pinned targeted unlearning

Two copies of the poisoned model: a **frozen teacher** and a **trainable student**. For a
batch of unlearn images, both produce per-anchor classification logits and box deltas,
which are flattened across FPN levels to `[N, ΣHWA]` and `[N, ΣHWA, 4]`.

Let `l_s`, `l_t` be student/teacher logits, `d_s`, `d_t` the box deltas,
`w_t = σ(l_t)` the teacher's confidence, and `M` the set of anchors that overlap a poison
box (below). Writing `K = ¬M` for everything else:

**Preserve (on `K`)** — hold the student to the teacher, weighted so confident anchors
dominate but background is not free to drift:

```
w_cls      = (0.02 + 3·w_t) ⊙ K
distill_cls = Σ (l_s − l_t)² · w_cls  /  Σ w_cls

w_box      = w_t ⊙ K
distill_box = Σ ‖d_s − d_t‖² · w_box  /  Σ w_box
```

**Forget (on `M`)** — push towards background, either hard or to a soft floor:

```
hard:  suppress = BCE_with_logits(l_s[M], 0)
soft:  suppress = mean( clamp(l_s[M] − logit(τ), min=0)² )      τ = 0.03
```

The soft form only penalises anchors *above* the target, so anchors already quiet are left
alone — the metric only needs poison below the 0.20 threshold, and a gentler push distorts
shared features less. It was worth 14 LB points (169.4 → 155.4) at otherwise equal settings.

**Total:** `L = distill_cls + distill_box + λ_sup · suppress`

### The anchor mask

An anchor is in `M` if, against the poison box dilated by 50%:

* its intersection-over-**anchor**-area exceeds 0.15, **or**
* its centre falls inside the dilated box

`IoA` rather than `IoU` because the anchor set spans 16–256 px while poison streaks are
21–70 px: a large anchor containing the poison has negligible IoU but must still be
suppressed. Centre-inside catches the rest.

### Why a teacher at all

The clean model is hidden and no labels exist, so "preserve the good behaviour" has no
supervision available — except that the poisoned model *is already correct everywhere the
poison isn't*. Distilling from it converts preservation into a self-supervised objective.
It also means the box-regression branch is pinned to outputs the model already produces,
so the submitted boxes keep the dataset's box convention exactly (kept long-streak boxes
match the poisoned model at IoU 0.93–0.97 across runs).

## 2. Concept-level augmentation

Suppressing only the 20 given instances leaves the *capability* intact: after run D,
26 of 31 held-out synthetic poison objects were still detected. So the suppression set is
widened with rendered poison, and the preservation set with rendered real streaks
(`src/synth_streaks.py`, `src/synth_poison.py`). All are pasted into the 16-bit image
before normalisation, at PSF/brightness parameters measured from the images themselves
(background ≈ 11000 ADU, star PSF σ ≈ 1.2–1.6 px).

Per training image, for the best model (F3, `train_distill_v3_mild.py`):

| element | probability | count | parameters |
|---|---|---|---|
| synthetic real streaks → **preserve** | 0.9 | 2–5 | length log-U(25, 160) px, amplitude log-U(3500, 30000), σ ~ U(0.9, 1.8) |
| synthetic poison → **forget** | 0.5 | 1–2 | length U(20, 75) px; beaded: amp log-U(10⁴, 4.5·10⁴), spacing U(3.5, 8), dot σ U(0.8, 1.4); comet: head amp log-U(10⁴, 4·10⁴), σ U(1.0, 1.7) |
| rotated/flipped pastes of the 20 real poison patches → **forget** | 0.4 | 1–2 | the measured signal, background-subtracted, re-pasted elsewhere |

Placement uses rejection sampling so nothing overlaps the real poison box or another
pasted object.

**The synthetic real streaks are never labelled.** They enter as pixels only; the teacher
detects them and the distillation loss pins the student to that response. This sidesteps a
trap found by a code review before it cost anything: the renderer's own boxes were 3–5×
thinner than the dataset's box convention, so using them as regression targets would have
taught the student to emit too-thin boxes and lost matches at high IoU thresholds — where
maCADD weights hardest. Synthetic *poison* boxes are used, but only to build the anchor
mask, never as regression targets.

### The failure mode this creates

Push the forgetting too hard, or weaken the pinning, and the model generalises "forget"
onto real streaks. Run E did exactly that — weak pinning (`1·w_t` instead of `0.02+3·w_t`)
plus faint, ambiguous synthetic poison — and destroyed 28 of 33 labelled real streaks
while achieving perfect suppression. The fix was: **strong pinning, and synthetic poison
that is sparse and unambiguously bright.** With those, suppression generalises (5/31) at a
retention cost of −0.046 confidence on provably-real detections.

## 3. Training schedule

Identical across runs except where noted: batch 4, SGD momentum 0.9, 20-iteration linear
warm-up, no LR decay, horizontal flip p=0.5, and multi-scale resize drawn from
`[640, 704, 768, 800, 800, 800, 896, 1024]` — biased to 800 because that is the inference
scale. Peak memory ≈ 5 GB.

| run | script | lr | iters | λ_sup | suppression | notes |
|---|---|---|---|---|---|---|
| B | `train_distill.py` | 1e-3 | 600 | 1.0 | hard | first distillation test |
| C | `train_distill.py` | 1.5e-3 | 1200 | 4.0 | hard | submission 1 |
| D | `train_distill.py` | 1.5e-3 | 1200 | 4.0 | soft τ=0.03 | submission 2 |
| E | `train_distill_v3.py` | — | — | — | soft | weak pinning + faint synthetic poison; **rejected locally** |
| F1 | `train_distill.py` | 1.5e-3 | 2000 | 6.0 | soft τ=0.03 | longer/stronger, no gain |
| F2 | `train_distill_v3.py` | 1.5e-3 | 1500 | 4.0 | soft τ=0.03 | submission 3 |
| **F3** | `train_distill_v3_mild.py` | 1.5e-3 | 1500 | 2.5 | soft τ=0.03 | **best base model**, submission 4 |
| F4 | `train_distill_v4.py` | 1.5e-3 | 1800 | 2.5 | soft τ=0.03 | reinforced real-streak replay |
| m1–m5 | `train_distill_v3_mild.py` | 1.2–1.8e-3 | 1300–1800 | 2.2–3.0 | τ=0.02–0.05 | seeds 7/22/99/55/314, for the ensemble |

Run E's exact command was not recorded; its configuration is described qualitatively above
rather than reconstructed.

## 4. Post-processing

### Consensus across models (`src/build_ensemble_smart.py`)

The poisoned model's detection list is the candidate set. A candidate survives if at least
`K` of the voter models still detect it (matching box at IoU ≥ 0.5, confidence ≥ 0.20).
Poison appears in fewer de-poisoned models than real streaks do, so majority agreement
filters residual poison while recovering real streaks that any single model dropped.

### Clean-matched confidence

For a surviving candidate, with `v` = median confidence among the voters that kept it and
`p` = the poisoned model's confidence on it:

```
conf = p                        if v ≥ 0.35      # a confident real streak: the clean
                                                 # model's confidence is best approximated
                                                 # by the poisoned model's
     = min(v · 1.15, p)         otherwise        # likely residue: keep it quiet
```

Because the clean model detects *only* real streaks, every matched pair in maCADD is a
real object, and the best available estimate of the clean confidence on a real streak is
what the poisoned model said. This per-detection estimate beat every uniform multiplier we
tried (143.66 vs 143.95).

### Confidence calibration (`src/transform_boost.py`)

Length-banded multipliers (`short < 55 px`, `mid 55–80`, `long ≥ 80`), capped at 1.0. The
sweep and its negative result are in [LESSONS.md](LESSONS.md).

### Weighted box fusion (`src/wbf.py`)

Cluster detections across the fleet at IoU ≥ 0.5; emit one box per cluster as the
confidence-weighted mean of its members' coordinates. Motivation: maCADD averages over IoU
thresholds 0.2…0.9 weighted *by the threshold*, so localisation accuracy is worth real
points. Prepared as candidate 11 but never submitted, so it carries no leaderboard score.

## 5. Local evaluation

`src/eval_depoison.py` reports, for a checkpoint:

1. confidence on the 20 annotated poison streaks (want 0);
2. retention on synthetic real streaks (seed disjoint from training);
3. suppression of held-out synthetic poison (seed 888) — the generalisation test;
4. drift against the poisoned model over a 200-image test sample, split by a
   feature classifier and, crucially, by the classifier-free `diagonal ≥ 80 px` rule;
5. box IoU against the poisoned model on kept long streaks;
6. count of brand-new detections not present in the poisoned output.

Plus `src/compare_labeled.py` over 72 test detections labelled by eye — 21 ambiguous ones
were adjudicated by three independent passes and settled by majority. The labels ship in
`benchmarks/labelled_crops.json`; the crops themselves are not redistributed.
