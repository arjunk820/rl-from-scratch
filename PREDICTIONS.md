# Predictions

I write each prediction before I run the experiment.

## 1. Which baseline trains most steadily? (2026-12-23)

I compared three versions of REINFORCE that differ only in what each return is compared to:

- `none` uses the raw return.
- `normalize` compares it to the average of that game.
- `value` compares it to a learned guess for that state.

**Prediction.** From steadiest to shakiest: `value`, `normalize`, `none`. My reasoning before the runs:

> Value can adjust the guesses to be more accurate which helps the policy pick better over time, normalize discourages actions associated to bad returns but penalizes good returns which are relatively bad and none doesn't do either.

**Measures.** I chose two before the runs. The first is how many of 5 seeds average at least 475 over the last 100 games. The second is the biggest drop in the 20-game average.

**Result.** I was wrong about `value` being the steadiest. It dropped as far as `normalize`, and no seed reached 475 with any version. `none` had the smallest drop, but it also had the lowest scores, so it had less height to fall from.

| Average of 5 seeds | `none` | `normalize` | `value` |
| --- | --- | --- | --- |
| Last 100 games | 214 | 319 | 312 |
| Biggest drop | 266 | 310 | 311 |

![Learning curves for each baseline over 5 seeds](results/baseline-comparison.png)
