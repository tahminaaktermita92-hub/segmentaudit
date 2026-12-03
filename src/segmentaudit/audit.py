"""Subgroup fairness and segment stability audit for scored credit / underwriting decisions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import metrics as m


@dataclass
class Thresholds:
    """Flagging thresholds. Defaults follow widely used conventions; change them to match your policy."""

    min_air: float = 0.80  # four-fifths rule on favourable-outcome rates
    max_abs_z: float = 1.96  # two-proportion z for the favourable-rate gap
    max_auc_gap: float = 0.05  # AUC of a slice below overall AUC by more than this
    max_ece: float = 0.05  # expected calibration error inside a slice
    calibration_band: tuple = (0.80, 1.25)  # observed / expected events
    max_psi: float = 0.25  # score-distribution drift of a period against the baseline period
    max_recall_gap: float = 0.10  # recall of a slice below overall by more than this
    min_n: int = 100  # slices smaller than this are reported but not flagged


@dataclass
class Finding:
    dimension: str
    slice: str
    check: str
    value: float
    limit: str
    detail: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class AuditResult:
    overall: Dict[str, float]
    tables: Dict[str, pd.DataFrame]
    findings: List[Finding]
    thresholds: Thresholds
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.findings

    def to_json(self) -> str:
        return json.dumps(
            {
                "meta": self.meta,
                "passed": self.passed,
                "overall": self.overall,
                "thresholds": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.thresholds.__dict__.items()},
                "findings": [f.to_dict() for f in self.findings],
                "tables": {k: json.loads(t.to_json(orient="records")) for k, t in self.tables.items()},
            },
            indent=2,
        )

    def to_markdown(self) -> str:
        out = ["# Model audit report", ""]
        for k, v in self.meta.items():
            out.append(f"- **{k}:** {v}")
        out += ["", f"**Result:** {'PASS - no findings' if self.passed else f'{len(self.findings)} finding(s)'}", ""]
        out += ["## Overall", "", _md(pd.DataFrame([self.overall])), ""]
        if self.findings:
            out += ["## Findings", "", _md(pd.DataFrame([f.to_dict() for f in self.findings])), ""]
        for name, table in self.tables.items():
            out += [f"## By {name}", "", _md(table), ""]
        t = self.thresholds
        out += [
            "## How to read this",
            "",
            f"- **air** - adverse impact ratio: favourable-outcome rate of the slice divided by the reference slice. "
            f"Flagged below {t.min_air} when the gap is also statistically distinguishable (|z| > {t.max_abs_z}).",
            f"- **auc / ks** - ability to rank bad outcomes inside the slice. Flagged when AUC is more than "
            f"{t.max_auc_gap} below the overall AUC.",
            f"- **recall** - share of actual bad outcomes the decision caught. Flagged when more than "
            f"{t.max_recall_gap} below overall.",
            f"- **obs_exp** - observed bad outcomes / predicted. Flagged outside {t.calibration_band}. "
            f"**ece** flagged above {t.max_ece}.",
            f"- **psi** - Population Stability Index of the slice's scores. For period columns it is measured "
            f"against the baseline period and flagged above {t.max_psi}; for other columns it is measured against "
            f"the rest of the population and shown for information only.",
            f"- Slices with fewer than {t.min_n} rows are shown but never flagged.",
            "",
        ]
        return "\n".join(out)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _slice_stats(df, score, label, favourable, probability) -> Dict[str, float]:
    y = df[label].to_numpy()
    s = df[score].to_numpy(float)
    fav = df[favourable].to_numpy().astype(int)
    row = {
        "n": int(len(df)),
        "bad_rate": float(y.mean()) if len(df) else float("nan"),
        "favourable_rate": float(fav.mean()) if len(df) else float("nan"),
        "auc": m.auc(y, s),
        "ks": m.ks(y, s),
        "recall": m.recall(y, 1 - fav),
    }
    if probability:
        row["obs_exp"] = m.calibration_ratio(y, s)
        row["ece"] = m.expected_calibration_error(y, s)
    return row


def audit(
    df: pd.DataFrame,
    score: str,
    label: str,
    favourable: str,
    groups: Sequence[str] = (),
    segments: Sequence[str] = (),
    periods: Sequence[str] = (),
    reference: Optional[Dict[str, object]] = None,
    score_is_probability: bool = True,
    thresholds: Optional[Thresholds] = None,
) -> AuditResult:
    """Audit a scored population.

    Parameters
    ----------
    df: one row per application / policy.
    score: column with the model score; higher = riskier.
    label: 0/1 column, 1 = bad outcome (default, loss).
    favourable: 0/1 column, 1 = favourable decision (approved, preferred tier).
    groups: demographic columns checked for disparate outcomes (adverse impact ratio).
    segments: business columns checked for stability (state, product, underwriting tier).
    periods: time columns (quarter, vintage) checked for score drift with the Population
        Stability Index against the baseline period (the first value in sort order, or the
        value named in ``reference``).
    reference: optional {column: value} naming the reference slice per group or period column;
        for groups it defaults to the slice with the highest favourable rate among slices with n >= min_n.
    score_is_probability: set False for scores that are not probabilities (skips calibration checks).
    """
    t = thresholds or Thresholds()
    reference = dict(reference or {})
    for c in [score, label, favourable, *groups, *segments, *periods]:
        if c not in df.columns:
            raise KeyError(f"column not found: {c}")
    work = df.dropna(subset=[score, label, favourable])
    if not set(np.unique(work[label])) <= {0, 1} or not set(np.unique(work[favourable])) <= {0, 1}:
        raise ValueError("label and favourable columns must be 0/1")

    overall = _slice_stats(work, score, label, favourable, score_is_probability)
    findings: List[Finding] = []
    tables: Dict[str, pd.DataFrame] = {}

    for col in [*groups, *segments, *periods]:
        is_group = col in groups
        is_period = col in periods
        baseline = None
        if is_period:
            base_value = reference.get(col, sorted(work[col].dropna().unique())[0])
            baseline = work.loc[work[col] == base_value, score]
            if baseline.empty:
                raise ValueError(f"reference value {base_value!r} not found in column {col!r}")
        rows = []
        for value, part in work.groupby(col, dropna=False, sort=True):
            r = {col: value, **_slice_stats(part, score, label, favourable, score_is_probability)}
            if is_period:
                r["psi"] = m.psi(baseline, part[score])
            else:  # informational: distance from the rest of the population
                rest = work.loc[~work.index.isin(part.index), score]
                r["psi"] = m.psi(rest, part[score]) if len(rest) else float("nan")
            rows.append(r)
        table = pd.DataFrame(rows)

        if is_group:
            eligible = table[table["n"] >= t.min_n]
            pool = eligible if len(eligible) else table
            ref_value = reference.get(col, pool.loc[pool["favourable_rate"].idxmax(), col])
            ref_row = table[table[col] == ref_value]
            if ref_row.empty:
                raise ValueError(f"reference value {ref_value!r} not found in column {col!r}")
            ref_row = ref_row.iloc[0]
            ref_scores = work.loc[work[col] == ref_value, score]
            table["air"] = [m.adverse_impact_ratio(fr, ref_row["favourable_rate"]) for fr in table["favourable_rate"]]
            table["z"] = [
                m.two_proportion_z(
                    round(r_["favourable_rate"] * r_["n"]), r_["n"], round(ref_row["favourable_rate"] * ref_row["n"]), ref_row["n"]
                )
                for _, r_ in table.iterrows()
            ]
            table["score_smd"] = [
                m.standardized_mean_difference(work.loc[work[col] == v, score], ref_scores) for v in table[col]
            ]
            table.insert(1, "reference", [v == ref_value for v in table[col]])

        for _, r in table.iterrows():
            if r["n"] < t.min_n:
                continue
            name = f"{col}={r[col]}"

            def add(check, value, limit, detail):
                findings.append(Finding(col, str(r[col]), check, float(value), limit, detail))

            if is_group and not r["reference"] and r["air"] < t.min_air and abs(r["z"]) > t.max_abs_z:
                add("adverse_impact_ratio", r["air"], f">= {t.min_air}",
                    f"{name}: favourable rate {r['favourable_rate']:.1%} vs reference {ref_row['favourable_rate']:.1%} (z = {r['z']:.2f})")
            if not np.isnan(r["auc"]) and overall["auc"] - r["auc"] > t.max_auc_gap:
                add("auc_gap", r["auc"], f">= overall - {t.max_auc_gap}",
                    f"{name}: AUC {r['auc']:.3f} vs overall {overall['auc']:.3f}")
            if not np.isnan(r["recall"]) and overall["recall"] - r["recall"] > t.max_recall_gap:
                add("recall_gap", r["recall"], f">= overall - {t.max_recall_gap}",
                    f"{name}: recall {r['recall']:.3f} vs overall {overall['recall']:.3f}")
            if score_is_probability:
                lo, hi = t.calibration_band
                if not np.isnan(r["obs_exp"]) and not lo <= r["obs_exp"] <= hi:
                    add("calibration_ratio", r["obs_exp"], f"within [{lo}, {hi}]",
                        f"{name}: observed/expected bad outcomes = {r['obs_exp']:.2f}")
                if r["ece"] > t.max_ece:
                    add("ece", r["ece"], f"<= {t.max_ece}", f"{name}: expected calibration error {r['ece']:.3f}")
            if is_period and not np.isnan(r["psi"]) and r["psi"] > t.max_psi:
                add("psi", r["psi"], f"<= {t.max_psi}", f"{name}: score distribution has drifted from the baseline period {base_value}")
        tables[col] = table

    meta = {"rows": int(len(work)), "score": score, "label": label, "favourable": favourable,
            "groups": ", ".join(groups) or "-", "segments": ", ".join(segments) or "-",
            "periods": ", ".join(periods) or "-"}
    return AuditResult(overall=overall, tables=tables, findings=findings, thresholds=t, meta=meta)
