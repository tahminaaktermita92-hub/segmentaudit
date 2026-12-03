"""Command line: ``segmentaudit demo`` and ``segmentaudit run``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .audit import Thresholds, audit
from .data import make_policies


def _cols(s):
    return [c.strip() for c in s.split(",") if c.strip()] if s else []


def _write(result, out: str) -> None:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.to_json() if path.suffix.lower() == ".json" else result.to_markdown(), encoding="utf-8")
    print(f"{'PASS' if result.passed else str(len(result.findings)) + ' finding(s)'} - wrote {path}")
    for f in result.findings:
        print(f"  [{f.check}] {f.detail}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="segmentaudit", description="Fairness and stability audit for scored decisions")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="audit a synthetic underwriting book")
    d.add_argument("--rows", type=int, default=20000)
    d.add_argument("--out", default="audit_report.md")

    r = sub.add_parser("run", help="audit your CSV")
    r.add_argument("csv")
    r.add_argument("--score", required=True, help="score column, higher = riskier")
    r.add_argument("--label", required=True, help="0/1 column, 1 = bad outcome")
    r.add_argument("--favourable", required=True, help="0/1 column, 1 = favourable decision")
    r.add_argument("--groups", default="", help="comma-separated demographic columns")
    r.add_argument("--segments", default="", help="comma-separated business segment columns")
    r.add_argument("--periods", default="", help="comma-separated time columns checked for score drift (PSI)")
    r.add_argument("--not-probability", action="store_true", help="score is not a probability; skip calibration")
    r.add_argument("--min-n", type=int, default=100)
    r.add_argument("--min-air", type=float, default=0.80)
    r.add_argument("--max-psi", type=float, default=0.25)
    r.add_argument("--out", default="audit_report.md", help=".md or .json")
    r.add_argument("--fail-on-findings", action="store_true", help="exit 1 when there are findings (for CI)")

    a = ap.parse_args(argv)
    if a.cmd == "demo":
        result = audit(make_policies(a.rows), "score", "loss", "approved", groups=["age_band"], segments=["state", "tier"],
                       periods=["quarter"])
        _write(result, a.out)
        return 0
    result = audit(
        pd.read_csv(a.csv), a.score, a.label, a.favourable, groups=_cols(a.groups), segments=_cols(a.segments),
        periods=_cols(a.periods),
        score_is_probability=not a.not_probability,
        thresholds=Thresholds(min_n=a.min_n, min_air=a.min_air, max_psi=a.max_psi),
    )
    _write(result, a.out)
    return 1 if (a.fail_on_findings and not result.passed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
