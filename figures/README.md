# Figures

Every figure in the write-up, and how to regenerate it.

| file | what it shows | made by |
|---|---|---|
| `fig1_leaderboard_progression.png/.svg` | all scored submissions, coloured by method family, with the best-so-far staircase | `scripts/make_charts.py` |
| `fig2_score_vs_detections.png/.svg` | leaderboard score against detection count, per base model — the cost of being too generous or too aggressive | `scripts/make_charts.py` |
| `fig3_proxy_vs_leaderboard.png/.svg` | the local 72-crop proxy per run, against the leaderboard — including where it could not resolve the top | `scripts/make_charts.py` |
| `fig7_public_vs_private.png/.svg` | public against private leaderboard score per submission, with the mean ratio line — the split agreed on what worked | `scripts/make_charts.py` |
| `fig4_poison_taxonomy.png` | what the poison looks like vs real streaks, all panels at one scale | `scripts/make_image_figures.py` |
| `fig5_before_after.png` | confidence per detection, poisoned model → de-poisoned model | `scripts/make_image_figures.py` |
| `fig6_synthetic_signal.png` | the synthetic streaks and synthetic poison used for training | `scripts/make_image_figures.py` |
| `method_distillation_pinned_unlearning.svg` | the method, one training step (hand-built SVG) | written directly |
| `method_distillation_pinned_unlearning.png` | raster fallback of the above, for slides | headless render of the SVG |

```bash
# charts need only the numbers, which are inlined in the script
python scripts/make_charts.py

# image panels need the competition data and the staged evaluation dumps
export NDR_DATA=/path/to/neural-debris-removal-in-streak-detection-models
python scripts/make_image_figures.py
```

Chart colours come from the reference palette in the `dataviz` skill, validated for
colour-vision deficiency and contrast against the light chart surface (categorical slots
1–3: all-pairs CVD ΔE 9.2, normal-vision ΔE 24.0). Every mark carries a direct label, so
identity is never colour-alone.

The image panels contain small illustrative crops of the competition imagery, shown to
document the solution; the dataset is not redistributed here.
