"""
Paired comparison of two trained models on the SAME positions.

Typical use: does the rating help?  Compare the model trained WITH rating (A)
against the same model trained WITHOUT rating (B).

Why "paired": both models predict exactly the same positions, so instead of
comparing two accuracies (which are both noisy), we look position by position.

  * Top-1 accuracy, McNemar's test. Only positions where the two models
    DISAGREE carry information:
        only_a = positions where only A guessed the human move
        only_b = positions where only B guessed it
    If the models were equally good, only_a and only_b would be about equal.
    The p-value says how surprising the observed difference would be if they
    were in fact equally good (normal approximation with continuity
    correction; fine when only_a + only_b is more than a few dozen).

  * Loss (cross-entropy = -log of the probability given to the human move).
    For every position: loss_a - loss_b. The mean of these differences, with a
    95% confidence interval (mean +- 1.96 * standard error). Negative = A gives
    the human move more probability. Loss uses ALL positions, not only the
    disagreements, so it is usually more sensitive than top-1.

Per band, 12 tests are done at once, so some small p-values appear by chance.
The table therefore also shows Holm-adjusted p-values: use those when you claim
that a specific band differs.

Usage:
    python compare_models.py checkpoints/cnn_rating.pt checkpoints/cnn_norating.pt dataset_all.npz
    python compare_models.py A.pt B.pt dataset_all.npz --split test --csv compare_cnn_rating_test.csv
"""
import argparse
import csv
import logging
import math

import numpy as np
import torch
from torch.nn import functional as F

import legal_cache
from bands import band_label
from common import add_logging_args, load_dataset, setup_logging
from evaluate_model import load_checkpoint, pick_device
from evaluation import bands_of
from models import masked_logits
from move_batches import MoveBatches
from splits import TEST, VAL

log = logging.getLogger(__name__)

SPLIT_CODES = {"val": VAL, "test": TEST}


@torch.no_grad()
def per_position(model, batches, rows, batch_size=1024, device="cpu"):
    """For every row: (top-1 correct?, loss = -log P(human move))."""
    model.eval()
    hits, losses = [], []
    for batch in batches.iterate(rows, batch_size, device=device):
        logits = masked_logits(model(batch["boards"], batch["castling"], batch["rating"]), batch["legal"])
        hits.append((logits.argmax(dim=1) == batch["target"]).cpu().numpy())
        losses.append(F.cross_entropy(logits, batch["target"], reduction="none").cpu().numpy())
    return np.concatenate(hits), np.concatenate(losses)


def mcnemar_p(only_a, only_b):
    """Two-sided p-value of McNemar's test (normal approximation, continuity correction)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    z = max(0.0, abs(only_a - only_b) - 1) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2))


def holm(p_values):
    """Holm-adjusted p-values (same order as the input), for testing many groups at once."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running_max
    return adjusted


def compare_group(hit_a, hit_b, loss_a, loss_b):
    """All numbers for one group of positions (arrays of equal length)."""
    n = len(hit_a)
    only_a = int((hit_a & ~hit_b).sum())
    only_b = int((~hit_a & hit_b).sum())
    diff = loss_a - loss_b
    se = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return {
        "positions": n,
        "top1_a_pct": 100.0 * hit_a.mean(),
        "top1_b_pct": 100.0 * hit_b.mean(),
        "top1_diff_pts": 100.0 * (hit_a.mean() - hit_b.mean()),
        "only_a": only_a,
        "only_b": only_b,
        "mcnemar_p": mcnemar_p(only_a, only_b),
        "loss_diff": float(diff.mean()),
        "loss_diff_ci95": 1.96 * se,
    }


def compare(bands, hit_a, hit_b, loss_a, loss_b):
    """One row per band (with Holm-adjusted p) plus an 'all' row."""
    bands = np.asarray(bands)
    table = []
    for band in sorted(set(bands.tolist())):
        m = bands == band
        table.append({"group": band_label(band), **compare_group(hit_a[m], hit_b[m], loss_a[m], loss_b[m])})
    for row, adjusted in zip(table, holm([row["mcnemar_p"] for row in table])):
        row["holm_p"] = adjusted
    overall = {"group": "all", **compare_group(hit_a, hit_b, loss_a, loss_b)}
    overall["holm_p"] = overall["mcnemar_p"]
    return table + [overall]


def log_comparison(title, table):
    log.info("")
    log.info(title)
    log.info("  %-10s %7s %7s %7s %7s | %6s %6s %8s %8s | %s", "group", "n", "A top1", "B top1", "diff",
             "only A", "only B", "p", "Holm p", "loss A-B (95% CI)")
    for r in table:
        log.info("  %-10s %7d %6.1f%% %6.1f%% %+6.2f | %6d %6d %8.4f %8.4f | %+.4f +- %.4f",
                 r["group"], r["positions"], r["top1_a_pct"], r["top1_b_pct"], r["top1_diff_pts"],
                 r["only_a"], r["only_b"], r["mcnemar_p"], r["holm_p"], r["loss_diff"], r["loss_diff_ci95"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_a", help="checkpoint A, e.g. checkpoints/cnn_rating.pt")
    parser.add_argument("model_b", help="checkpoint B, e.g. checkpoints/cnn_norating.pt")
    parser.add_argument("dataset")
    parser.add_argument("--split", choices=sorted(SPLIT_CODES), default="val")
    parser.add_argument("--legal-cache", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--csv", default=None, help="save the comparison table to this CSV file")
    add_logging_args(parser)
    args = parser.parse_args()
    setup_logging(args.log_file, args.quiet)

    device = pick_device(args.device)
    data = load_dataset(args.dataset)
    flat, offsets = legal_cache.load_or_build(args.dataset, data["fens"], args.legal_cache)
    rows = np.flatnonzero(data["split"] == SPLIT_CODES[args.split])

    results = []
    for path in (args.model_a, args.model_b):
        model, checkpoint = load_checkpoint(path, device)
        batches = MoveBatches(data, flat, offsets, use_rating=checkpoint["config"]["use_rating"])
        results.append(per_position(model, batches, rows, device=device))
        log.info("%s: %s", path, checkpoint["config"]["name"])
    (hit_a, loss_a), (hit_b, loss_b) = results

    bands = np.asarray(bands_of(data["ratings"]))[rows]
    table = compare(bands, hit_a, hit_b, loss_a, loss_b)
    log_comparison(f"A = {args.model_a}  vs  B = {args.model_b}  on {args.split}", table)

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0].keys()))
            writer.writeheader()
            writer.writerows(table)
        log.info("Saved comparison to %s", args.csv)


if __name__ == "__main__":
    main()
