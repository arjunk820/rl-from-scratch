# Predictions

Each prediction is written before the experiment runs.

## 1. Which baseline trains most steadily? (2026-12-23)

- **Design choice tested:** what each return is compared to: nothing (none), the game's average (normalize), or a learned guess (value).
- **Prediction, steadiest to shakiest:** value, normalize, none.
- **Why:** "Value can adjust the guesses to be more accurate which helps the policy pick better over time, normalize discourages actions associated to bad returns but penalizes good returns which are relatively bad and none doesn't do either."
- **Judged by:** how many of 5 seeds average 475+ over the last 100 games, then the biggest drop in the 20-game average.
- **Result:** no seed reached 475 with any version. The average biggest drop was 266 for none, 310 for normalize and 311 for value. None had the smallest drop, but it also scored lowest: its last 100 games averaged 214, against 319 for normalize and 312 for value.

![Learning curves for each baseline over 5 seeds](results/baseline-comparison.png)
