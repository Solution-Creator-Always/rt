#!/usr/bin/env python3
"""Miner inference script for the RedTeam FlowPrint OS-classification challenge.

Contract::

    detect_os(features: dict, model: dict) -> str

Called once per replayed test row (with ``device_os`` removed) together with
the JSON model produced by ``train.py``. Returns one of the six OS labels.

This is the second miner commit file and is intentionally dependency-free
(standard library only). It may only consume learned weights through the
``model`` argument — no embedded / fallback weights, no hard-coded tables.
"""

import bisect
import math
from typing import Any

RARE_VALUE = "__rare__"

# Class-prior weight. Pure likelihood scoring (weight 0) over-predicts rare
# classes: their few training samples concentrate into high count/class_total
# fractions, so they win argmax on ambiguous rows (e.g. 733/7622 iOS rows were
# labelled Mac OS at weight 0). Adding log P(class) counteracts this. The macro
# F1 metric weights every class equally regardless of support, so up-weighting
# the prior beyond the textbook 1.0 is the correct bias for this objective.
# tools/cv_continuous.py (5-fold CV on the JA4-enriched current-challenge schema,
# 14 continuous features) chose 3.0: clear peak at 0.966 macro F1 with a
# recall-collapse cliff at 3.5+ (Chromium/Mac F1 drop sharply). 2.0 was optimal
# for the categorical-only model; the added continuous features rebalance toward
# a stronger prior. Tunable.
PRIOR_WEIGHT = 3.0


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _bucket_ttl(value):
    ttl = _to_float(value)
    if ttl <= 0:
        return "unknown"
    if ttl <= 64:
        return "64"
    if ttl <= 128:
        return "128"
    return "255"


def _normalize(value):
    if value is None:
        return "missing"
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return "missing"
    try:
        number = float(text)
    except ValueError:
        return text
    if number == int(number):
        return str(int(number))
    return text


def extract_value(row, feature):
    if feature == "ip_ttl_bucket":
        return _bucket_ttl(row.get("ip_ttl"))
    return _normalize(row.get(feature))


def _parse_number(value):
    """Return float(value) or None for missing/non-numeric cells."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _bucket_label(value, edges):
    """Map a raw continuous value to its trained-quantile bucket ('bK'/'missing').

    Mirrors train._bucket_value exactly so a test row lands in the same bin the
    training data did. ``edges`` are the interior cut points stored in the model.
    """
    num = _parse_number(value)
    if num is None:
        return "missing"
    return "b" + str(bisect.bisect_right(edges, num))


def detect_os(features: dict[str, Any], model: dict[str, Any]) -> str:
    """Return the most likely device OS for a single flow.

    Scores every class with an additive naive-Bayes log-likelihood over the
    model's curated features (Laplace-smoothed), then returns the argmax.
    Falls back to the model's majority class on an empty/malformed model.
    """
    classes = model.get("classes") or []
    classes_total = model.get("class_total") or {}
    counts = model.get("counts") or {}
    vocab = model.get("vocab") or {}
    bin_edges = model.get("bin_edges") or {}
    feature_names = model.get("features") or list(counts)
    default_class = model.get("default_class") or ""

    if not classes or not counts:
        return default_class

    n_classes = len(classes)
    total_rows = sum(classes_total.get(c, 0) for c in classes)
    scores = {}
    for os_name in classes:
        total = classes_total.get(os_name, 0)
        # Laplace-smoothed class prior P(class), up-weighted for the macro-F1
        # objective (see PRIOR_WEIGHT). Skipping this is the root cause of the
        # rare-class over-prediction seen at PRIOR_WEIGHT = 0.
        score = PRIOR_WEIGHT * math.log((total + 1) / (total_rows + n_classes))
        for feature in feature_names:
            # Continuous features (model v5) are scored by their learned quantile
            # bucket; categorical features by their normalized raw value.
            if feature in bin_edges:
                value = _bucket_label(features.get(feature), bin_edges[feature])
            else:
                value = extract_value(features, feature)
            table = counts.get(feature, {})
            class_counts = table.get(value) or table.get(RARE_VALUE) or {}
            seen = class_counts.get(os_name, 0)
            # Laplace-smoothed class-conditional likelihood P(value|class). The
            # denominator uses the feature's own vocabulary size V (model v4) so
            # high-cardinality features are smoothed more than near-constant ones;
            # falls back to n_classes for legacy v3 models without a vocab map.
            denom = total + vocab.get(feature, n_classes)
            score += math.log((seen + 1) / denom) if denom > 0 else 0.0
        scores[os_name] = score
    return max(scores, key=scores.get)


__all__ = ["detect_os"]
