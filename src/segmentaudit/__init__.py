"""segmentaudit: subgroup fairness and segment stability checks for credit and underwriting models."""

from . import metrics
from .audit import AuditResult, Finding, Thresholds, audit
from .data import make_policies

__all__ = ["audit", "AuditResult", "Finding", "Thresholds", "metrics", "make_policies"]
__version__ = "0.1.0"
