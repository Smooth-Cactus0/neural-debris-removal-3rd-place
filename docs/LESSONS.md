# Lessons — mostly from the things that did not work

Five of the ten scored submissions covered here came back worse than the one before them.
Each of those is a measurement of the metric's shape, so they are documented in as much
detail as the wins.

---

## 1. Unlearning without an anchor destroys the model

**What we did.** The obvious baseline: fine-tune on the 20 poisoned images with empty
annotations, so the model learns "nothing here".

**What happened.** Poison confidence fell — and so did everything else. 57 brand-new false
detections per 200 test images, real streaks suppressed almost as hard as poison
(run A; on the labelled crops the same recipe family lost 12 of 33 real streaks).

**Why.** "Train on empty labels" applies a negative gradient at the poison *and* provides
no signal whatsoever for everything the model should keep doing. Every weight is free to
move.

**The fix that shaped the whole solution.** Give preservation an explicit objective: a
frozen copy of the poisoned model as a distillation teacher. It costs nothing to obtain and
it is correct everywhere except on the poison. Brand-new detections dropped from 57 to 0–6.

---

## 2. Suppressing instances ≠ removing a behaviour

**What we did.** Runs C and D suppress the anchors overlapping the 20 annotated poison
boxes. On the given data this looks like complete success: confidence on all 20 goes to
**0.000**.

**What happened.** Rendering fresh poison-like objects the model had never seen, run D still
detected **26 of 31**. The backdoor behaviour was intact; only the 20 memorised locations
were quiet.

**The fix.** Widen the suppression target from instances to the *concept*: synthetic beaded
and comet streaks, plus rotated re-pastes of the real poison patches. Held-out synthetic
poison detection fell to 5/31 and the score moved 155.4 → 146.1.

**Transferable point.** If you can only measure unlearning on the examples you were given
to unlearn, you cannot tell memorisation from removal. Build a held-out probe — here, a
generator for the poison class — even a crude one.

---

## 3. Over-suppression is worse than under-suppression (run E)

**What we did.** First concept-level attempt, with the distillation weight weakened
(`1·σ(teacher)` instead of `0.02 + 3·σ(teacher)`) and faint, low-contrast synthetic poison
so it would "look realistic".

**What happened.** The best suppression of any run — 34/34 labelled poison, 30 of 31
held-out synthetic poison — and **28 of 33 real streaks destroyed**. Synthetic real-streak
retention collapsed from 0.751 to 0.376 mean confidence.

**Why.** Faint synthetic poison is, in feature terms, close to a faint real streak. Training
"suppress this" on ambiguous examples teaches suppression of the shared features, and weak
pinning removes the counterweight.

**The fix.** Strong pinning, and synthetic poison that is *sparse and unambiguously bright* —
far from the real-streak manifold. Never submitted; local screening caught it, which is the
one time the local metrics unambiguously earned their keep.

---

## 4. Better retention is not better if you keep more junk (run F4)

**What we did.** Reading F3 > F2 as "retention is the binding constraint", we reinforced
real-streak replay: more synthetic streaks per image, wider brightness range, higher
frequency.

**What happened.** Locally, the best model we trained by every retention measure — real
streaks lost halved (10 → 5 of 33), box IoU the best of any run (0.967), suppression
generalisation intact (6/31). On the leaderboard: **158.00**, a 12-point regression from
F3's 146.13.

**Why.** F4 emits 1019 detections against F3's 854. Every detection the clean model does not
have costs its full confidence as a false positive. The 165 extra detections — residual
poison and marginal false positives — cost more than the recovered real-streak confidence
gained.

**Transferable point.** Under this metric, *any* proxy that rewards recall without charging
for the extra detections will mislead you. Ours did.

---

## 5. Reasoning from a correct premise to a wrong conclusion (the length-banded boost)

**The premise, which is true.** maCADD charges a matched real detection ~10× less for
over-confidence than under-confidence; 70% of our kept real detections sat below the
poisoned model's confidence; and no poison instance exceeds 70 px diagonal, so a detection
with diagonal ≥ 80 px cannot be poison.

**The conclusion, which is false.** "Therefore boost the long streaks as hard as possible —
it is free."

**What happened.**

| transform | short | mid | long | LB |
|---|---|---|---|---|
| none | ×1.00 | ×1.00 | ×1.00 | 146.13 |
| uniform | ×1.15 | ×1.15 | ×1.15 | **143.95** |
| banded, safe | ×1.15 | ×1.25 | ×2.00 | 145.67 |
| banded, aggressive | ×1.35 | ×1.55 | ×2.00 | 148.52 |

Both banded variants regressed, the aggressive one badly.

**Why.** The 1/10 discount applies to *matched* detections. Raising confidence also raises
the cost of every unmatched one, and there are enough of those that the false-positive term
dominates. A confidence transform cannot separate the two populations, so a mild uniform
lift is close to optimal and anything sharper is a bet against the FP mass.

**Transferable point.** A per-detection reasoning step ("this one is safe to boost") is not
valid when the transform is applied to a population you cannot label.

---

## 6. A local proxy built from your own models measures agreement with yourself

We built a maCADD proxy, since the metric is fully specified — the missing piece being the
clean model. Substituting "poisoned predictions minus detections a classifier calls poison"
gave Pearson 0.66 against 6 leaderboard points and **got the boost direction backwards**.
Substituting "poisoned detections that at least 2 of our 3 strongest models keep" reached
Pearson **0.87** across 8 points for ranking detection sets — but still could not reproduce
the confidence-calibration ordering, because it assumes clean confidence ≈ poisoned
confidence, which makes overshoot look cheap.

Used for what it was good for (ranking sets, not tuning magnitudes) it selected the
best submission we made. Trusted beyond that, it predicted ≈140 for submission 9, which
scored 143.66.

**Transferable point.** A proxy assembled from your own models rewards agreement with your
own models. It can rank candidates that differ structurally; it cannot referee fine
distinctions near your own optimum, and its absolute numbers mean nothing.

Also worth stating: the 72 hand-labelled crops were too few to resolve the top of the field.
F2 and F3 are *identical* on them (23/33 real kept; 32 vs 31 poison suppressed) and 13.6 LB
points apart. The difference — total detection count — is invisible at that sample size.

---

## 7. An ensemble of one recipe is not an ensemble

**What we did.** Last day, needing a structural lever: six models, varied seed / LR /
iterations / λ, then consensus, prediction averaging, and a weight-space soup.

**What happened.** A null result. The models' detections overlapped **86–98%** — same
recipe, same data, same failure modes — so consensus ≈ F3. Prediction-averaging their
confidences was *worse* than the clean-matched estimate, because every de-poisoned model
under-confidences real streaks in the same direction, so averaging compounds the bias rather
than cancelling it. The soup did not beat F3 either. The only real gain was quieter
residual-poison confidence (0.51 vs 0.65).

**Transferable point.** Ensembling buys variance reduction only to the extent the members
make *different* errors. Hyper-parameter jitter around one recipe does not produce that;
a different architecture or training regime would have been needed.

---

## What we would do differently with more time

1. **Attack the false-negative side properly.** F3 misses ~10 of 33 labelled real streaks
   outright. Recovering them by *adding detections* fails (lesson 4), so it has to come from
   a model that never lost them — better retention at equal detection count, not more
   detections.
2. **Genuine model diversity.** A second detector with different inductive biases, trained
   to agree with the poisoned model off-poison, would give an ensemble something to work
   with (lesson 7).
3. **A better clean-model proxy.** Everything downstream was limited by not being able to
   measure the objective locally. The most valuable single artefact would have been a
   trustworthy proxy — plausibly from a clean model trained on synthetic data only, whose
   errors would at least be independent of ours.
4. **Spend submissions on cheaper questions earlier.** The two most valuable submissions
   (uniform boost, then consensus) were near-free post-processing experiments on an existing
   detection set. Two of the most expensive (F4, and the aggressive banded boost) tested
   hypotheses that a sharper reading of the metric would have flagged as risky.
