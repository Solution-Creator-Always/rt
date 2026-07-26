#!/usr/bin/env python3
"""Miner training script for the RedTeam FlowPrint OS-classification challenge.

Contract (see AGENT.md in the flowprint-challenge repo)::

    python train.py <training_csv> <model_json>

Reads the generated OS training CSV (label column = ``device_os``), learns a
compact naive-Bayes count table over a *curated* set of passive OS-fingerprint
features, and writes the model as JSON to ``<model_json>``.

This is one of the two miner commit files (``train.py`` + ``submissions.py``)
and must stay dependency-free (standard library only) so it runs inside the
isolated FlowPrint detector container. All learned weights are produced here,
from the supplied training CSV, during the current scoring run — never embedded.
"""

import bisect
import csv
import json
import sys

# --- Challenge label set ---------------------------------------------------
CLASSES = ["Android", "iOS", "Windows", "Linux", "Chromium OS", "Mac OS"]
LABEL_COLUMN = "device_os"

# --- Model hyperparameters -------------------------------------------------
MIN_VALUE_COUNT = 20  # values seen fewer times than this collapse into "__rare__"
RARE_VALUE = "__rare__"

# Curated, generalizing OS-fingerprint features. We deliberately EXCLUDE:
#   - per-row identifiers (request_id, client_ip, ip_src, ...) — unique per row,
#     never match unseen test rows, only bloat the model.
#   - near-unique *_sequence string arrays — same problem, much larger.
# ttl is bucketed into ip_ttl_bucket (classic OS signature: Linux/macOS/iOS ~=64,
# Windows ~=128).
SYNTHETIC_FEATURES = ("ip_ttl_bucket",)
CANDIDATE_FEATURES = (
    "ip_ttl",
    "mtu",
    "mss",
    "tcp_mss_syn",
    "tcp_window_size_syn",
    "tcp_options_ordered_syn",
    "tcp_options_ordered_syn_extended",
    "tcp_options_syn",
    "tcp_window_scaling_syn",
    "tcp_sack_permitted_syn",
    "tcp_timestamp_syn",
    "tcp_header_length_syn",
    "ip_df_syn",
    "ip_tos_syn",
    "tlsFP_ja4_hash",
    "tlsFP_ja4_text",
)

# Continuous flow-stat features, discretized at train time into N_BINS learned
# quantile buckets (edges stored in the model; submissions.py replays the same
# bucketing). These carry strong, generalizing per-class signal the SYN/
# categorical features miss:
#   - fwd_sum_pkt_len / fwd_mean_pkt_len: forward-byte totals separate all six
#     OSes (Mac highest). fwd_std_offset is the strongest Mac-vs-rest lever.
#   - ip_id_syn flags iOS (which sets IP ID = 0).
#   - bwd_mean_pkt_len / bwd_max_pkt_len / bwd_max_iat: BACKWARD (server->client)
#     packet-length + inter-arrival stats, added 2026-07-22 via forward-selection
#     CV (tools/cv_additive.py + tools/cv_combos.py). They lift the macro-F1
#     bottleneck Chromium 0.886->0.916 and Mac 0.914->0.935 with no class hurt.
# REJECTED by combination CV (despite looking good in a single-feature AUC scan):
# bwd_std_pkt_len quietly hurts Mac, and bwd_min_window_size crashes Mac F1 0.07+
# when stacked. Never select features from single-feature scans alone.
# 5-fold CV on the JA4-enriched schema (current challenge format): macro F1
# 0.966 +/- 0.012 at bins=64, PRIOR_WEIGHT=3.0. These stats exist in both the
# v1 (no-JA4) and v2/JA4 schemas, so the model is robust to either.
N_BINS = 64
CONTINUOUS_FEATURES = (
    "fwd_sum_pkt_len",
    "fwd_mean_pkt_len",
    "fwd_std_window_size",
    "fwd_std_offset",
    "bwd_std_offset",
    "fwd_mean_window_size",
    "bwd_mean_window_size",
    "ip_id_syn",
    "fwd_mean_ttl",
    "bwd_std_iat",
    "fwd_std_pkt_len",
    "bwd_mean_pkt_len",
    "bwd_max_pkt_len",
    "bwd_max_iat",
)


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _bucket_ttl(value):
    """Map a raw TTL into a stable OS-significant bucket."""
    ttl = _to_float(value)
    if ttl <= 0:
        return "unknown"
    if ttl <= 64:
        return "64"
    if ttl <= 128:
        return "128"
    return "255"


def _normalize(value):
    """Stable categorical key for a raw cell value.

    Handles None / empty / NaN, collapses integer-valued floats ("64.0" ->
    "64"), and otherwise keeps the trimmed string.
    """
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


def _quantile_edges(sorted_nums, n_bins):
    """Interior quantile cut points (n_bins-1 edges) via linear interpolation.

    Computed on the full training column (all classes) so the bins reflect the
    global value distribution, not one dominant class. Empty if too few samples.
    """
    if len(sorted_nums) < n_bins:
        return []
    edges = []
    last = len(sorted_nums) - 1
    for i in range(1, n_bins):
        pos = i * last / n_bins
        lo = int(pos)
        hi = min(lo + 1, last)
        frac = pos - lo
        edges.append(sorted_nums[lo] + (sorted_nums[hi] - sorted_nums[lo]) * frac)
    return edges


def _bucket_value(value, edges):
    """Map a raw continuous value to a stable bucket label ('bK' or 'missing').

    Must match submissions._bucket_label exactly so train/test bucketing agrees.
    """
    num = _parse_number(value)
    if num is None:
        return "missing"
    return "b" + str(bisect.bisect_right(edges, num))


def _resolve_features(fieldnames):
    """Pick the curated features that actually exist in this CSV."""
    available = set(fieldnames or [])
    chosen = [f for f in CANDIDATE_FEATURES if f in available]
    if "ip_ttl" in available:
        chosen.extend(SYNTHETIC_FEATURES)
    return chosen


def _prune_table(table):
    """Collapse rare values into a single __rare__ bucket per feature."""
    pruned = {}
    rare = dict.fromkeys(CLASSES, 0)
    for value, class_counts in table.items():
        if sum(class_counts.values()) >= MIN_VALUE_COUNT:
            pruned[value] = class_counts
        else:
            for cls in CLASSES:
                rare[cls] += class_counts.get(cls, 0)
    if sum(rare.values()) > 0:
        pruned[RARE_VALUE] = rare
    return pruned


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: python train.py <training_csv> <model_json>")
    train_csv = sys.argv[1]
    model_json = sys.argv[2]

    with open(train_csv, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        available = set(reader.fieldnames or [])
        categorical = _resolve_features(available)
        continuous = [f for f in CONTINUOUS_FEATURES if f in available]
        feature_names = categorical + continuous
        count = {feature: {} for feature in feature_names}
        # Parsed numeric values (or None) collected for edge computation; bucketed
        # into count[] once per-feature quantile edges are known after the pass.
        cont_values = {feature: [] for feature in continuous}
        class_totals = dict.fromkeys(CLASSES, 0)

        for row in reader:
            label = str(row.get(LABEL_COLUMN, "")).strip()
            if label not in class_totals:
                continue
            class_totals[label] += 1
            for feature in categorical:
                value = extract_value(row, feature)
                table = count[feature]
                if value not in table:
                    table[value] = dict.fromkeys(CLASSES, 0)
                table[value][label] += 1
            for feature in continuous:
                cont_values[feature].append((row.get(feature), label))

    # Discretize each continuous feature: edges from the global training column,
    # then bucket every (raw, label) pair into the same count-table shape used
    # for categorical features, so detect_os scores them uniformly.
    bin_edges = {}
    for feature in continuous:
        nums = sorted(
            n for n in (_parse_number(raw) for raw, _ in cont_values[feature])
            if n is not None
        )
        edges = _quantile_edges(nums, N_BINS)
        bin_edges[feature] = edges
        table = count[feature]
        for raw, label in cont_values[feature]:
            value = _bucket_value(raw, edges)
            if value not in table:
                table[value] = dict.fromkeys(CLASSES, 0)
            table[value][label] += 1

    count = {feature: _prune_table(table) for feature, table in count.items()}
    default_class = max(class_totals, key=class_totals.get)
    # Per-feature vocabulary size = number of distinct values surviving pruning
    # (incl. __rare__). Consumed by detect_os as the Laplace-smoothing vocabulary
    # V in P(value|class) = (seen+1)/(total+V) -- proper naive Bayes per feature,
    # instead of a fixed denominator. See tools/sweep.py (--smooth vocab).
    vocab = {feature: len(table) for feature, table in count.items()}

    model = {
        "version": 6,
        "features": feature_names,
        "classes": CLASSES,
        "class_total": class_totals,
        "default_class": default_class,
        "counts": count,
        "vocab": vocab,
        "bin_edges": bin_edges,
    }

    with open(model_json, "w", encoding="utf-8") as model_file:
        json.dump(model, model_file, separators=(",", ":"))

    # Diagnostics to stderr only (the contract is the written model file).
    # sys.stderr.write (not print) keeps this flake8-print (T20) clean for the
    # subnet ruff gate while preserving server-side train diagnostics.
    sys.stderr.write(
        f"[train] features({len(feature_names)}): "
        f"cat={len(categorical)} cont={len(continuous)} bins={N_BINS}\n"
    )
    sys.stderr.write(f"[train] class totals: {class_totals}\n")


if __name__ == "__main__":
    main()
