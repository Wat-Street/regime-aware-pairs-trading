# W-Transformer Regime Gate Demo Guide

Original demo guide by Gaurang Jindal, November 9, 2026.

## What the demo shows

The W-Transformer scores whether a spread is likely to mean-revert after a
potential entry. It returns a regime score between 0 and 1. The strategy's
ARMA/GARCH model supplies the volatility-scaled z-score used for direction and
the volatility estimate used for position sizing. This demo trains the regime
gate and reports its decision for the latest window in the saved data.

## Run the demo

Run the [demo script](../scripts/demo_regime_gate.py) from the repository root.
The `ml` extra installs PyTorch.

```bash
uv run --extra ml python scripts/demo_regime_gate.py
```

The repository includes `data/demo_spread.pkl` for GLD/SLV. To regenerate it,
run the command below, then rerun the demo. It downloads historical GLD and SLV
prices, fits ARMA/GARCH on the spread, and overwrites `data/demo_spread.pkl`.

```bash
uv run python scripts/demo_regime_gate.py --save-data
```

Look for `GLD_SLV` on the `Pair` line to confirm the demo used the real data.
If the saved file is missing, the demo uses synthetic data for `AAA_BBB`.

## How it works

1. Load the saved spread and ARMA/GARCH results.
2. Align the spread, rolling z-score, ARMA residuals, GARCH
   conditional volatility, and the volatility-scaled z-score.
3. Apply a Haar wavelet transform to each feature. For the reference data,
   five features yield 30 components across smooth and detail bands. The
   causal transform uses only current and earlier feature values.
4. Build and standardize rolling windows of 40 trading days.
5. Label days where the absolute rolling z-score is at least 1.5. A label is
   favorable if the z-score crosses the reversion target toward zero (0.5 for
   a positive entry and -0.5 for a negative entry) within five trading days and
   the absolute z-score stays below 3.0 throughout those five days. Exclude days
   without an entry and trailing days without a known outcome.
6. Train a classifier for 20 epochs with binary cross-entropy. One Transformer
   encoder per component feeds a fusion layer and a sigmoid classification head.
7. Score the latest window. A score of 0.5 or higher opens the W-Transformer gate.

## Read the output

| Step | Reference run with GLD/SLV |
| --- | --- |
| Load | 1,006 observations from 2020-01-02 to 2023-12-29 |
| Wavelet dataset | 5 features, 30 components, 947 windows with shape `(947, 40, 30)` |
| Labels | 93 favorable, 171 unfavorable, 683 excluded, 35.2% positive among labeled windows |
| Model | 30 components, `d_model=16`, 151,871 parameters |
| Training | About 32 seconds on Apple Silicon, train loss 0.22, validation loss 0.80 |
| Latest window | Score 0.893, gate open, rolling z-score 1.68 |

Scores, losses, and timing vary between runs. The example shows the gate's
assessment of a historical window. The strategy separately requires
cointegration and an entry signal based on the volatility-scaled z-score.
GLD/SLV failed the cointegration test over this period, so the strategy would
reject it even with the gate open. The displayed 1.68 is the rolling z-score
used for labeling.

## Limitations and next steps

The reference run has 264 labeled windows and about 152,000 model parameters.
The gap between training and validation loss suggests overfitting. The demo
fits the spread regression and ARMA/GARCH on the full history and standardizes
the windows before splitting off validation. Treat validation loss as a demo
diagnostic. A walk-forward evaluation should fit those steps on training data
within each split.

Next steps include comparing a shared encoder with the per-component encoders,
adding early stopping, and training on more pairs and history. Evaluate the gate
in a walk-forward backtest with the strategy's entry and exit rules, then compare
Sharpe ratios with and without the gate.
