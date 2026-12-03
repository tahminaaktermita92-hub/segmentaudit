# segmentaudit

Subgroup fairness and segment stability checks for credit-risk and insurance underwriting models.

A model can look good on the whole book and still fail in one state, one underwriting tier, one quarter or one demographic group. Overall accuracy hides this. `segmentaudit` takes a table of scored decisions and outcomes and reports, slice by slice, where the model ranks worse, is miscalibrated, misses more bad outcomes, drifts over time, or produces materially different approval rates.

It is meant as the routine check behind model-risk and governance programs, such as the testing that the NAIC Model Bulletin on the Use of Artificial Intelligence Systems by Insurers expects insurers to be able to show, and fair-lending monitoring for credit models.

## Install

```
pip install .
```

Requires Python 3.9+, NumPy and pandas.

## Quick start

```
segmentaudit demo --out audit_report.md
```

The demo audits a synthetic underwriting book with three planted problems and finds them:

```
10 finding(s) - wrote audit_report.md
  [adverse_impact_ratio] age_band=18-29: favourable rate 53.4% vs reference 74.1% (z = -23.83)
  [calibration_ratio] age_band=18-29: observed/expected bad outcomes = 0.68
  [auc_gap] state=TX: AUC 0.587 vs overall 0.756
  [recall_gap] state=TX: recall 0.296 vs overall 0.604
  [psi] quarter=2026Q4: score distribution has drifted from the baseline period 2026Q1
  ...
```

On your own data (one row per application or policy):

```
segmentaudit run book.csv --score score --label loss --favourable approved --groups age_band --segments state,tier --periods quarter --out report.md
```

Add `--fail-on-findings` to make the command exit with status 1, so it can gate a model release in CI. Use `--out report.json` for machine-readable output.

## Use from Python

```python
from segmentaudit import audit, Thresholds

result = audit(
    df, score="score", label="loss", favourable="approved",
    groups=["age_band"], segments=["state", "tier"], periods=["quarter"],
    thresholds=Thresholds(min_air=0.80, max_psi=0.25, min_n=100),
)
result.passed            # False
result.findings          # list of Finding(dimension, slice, check, value, limit, detail)
result.tables["state"]   # pandas DataFrame, one row per state
print(result.to_markdown())
```

## What is checked

| Check | Applies to | Flagged when (defaults) |
|---|---|---|
| Adverse impact ratio | `groups` | favourable-outcome rate under 80% of the reference group's, and the gap is statistically distinguishable (two-proportion \|z\| > 1.96) |
| AUC gap | all slices | slice AUC more than 0.05 below overall |
| Recall gap | all slices | share of bad outcomes caught is more than 0.10 below overall |
| Calibration ratio | all slices | observed / predicted bad outcomes outside 0.80–1.25 |
| Expected calibration error | all slices | above 0.05 |
| Population Stability Index | `periods` | above 0.25 against the baseline period |

Each table also reports KS, bad rate, slice size and, for groups, the standardized mean difference in scores. Slices smaller than `min_n` are shown but never flagged. Every threshold can be changed.

All metrics are implemented in a short NumPy module (`metrics.py`) so they can be read and checked by hand; the AUC is tested against scikit-learn.

## Limits

- A finding is a prompt to investigate. It is not a legal conclusion about discrimination, and passing is not proof of fairness. The four-fifths rule is a screening convention.
- Risk tiers and similar segments differ by design; a recall or calibration gap there may be expected. Read findings with the business context.
- Calibration checks assume the score is a probability. Use `--not-probability` otherwise.
- The bundled data is synthetic. No results here describe real policyholders or borrowers.

## Tests

```
python -m unittest discover -s tests
```

## License

MIT
