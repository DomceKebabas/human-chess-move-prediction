"""Tests for compare_models.py. Run with:  python -m pytest"""
import math

import numpy as np
import pytest

import legal_cache
from compare_models import compare, compare_group, holm, mcnemar_p, per_position
from evaluate_model import predict_topk
from models import build_model
from move_batches import MoveBatches
from test_models import random_dataset


def test_mcnemar_equal_disagreements_gives_p_one():
    assert mcnemar_p(25, 25) == 1.0
    assert mcnemar_p(0, 0) == 1.0


def test_mcnemar_known_value():
    # z = (|30 - 10| - 1) / sqrt(40) = 3.004, two-sided p = 0.00266
    assert mcnemar_p(30, 10) == pytest.approx(0.00266, abs=1e-4)
    assert mcnemar_p(10, 30) == mcnemar_p(30, 10)


def test_holm():
    # sorted p: 0.01, 0.02, 0.04 -> 3*0.01, max(that, 2*0.02), max(that, 1*0.04)
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_compare_group_counts_disagreements_and_loss_difference():
    hit_a = np.array([True, True, False, False])
    hit_b = np.array([True, False, True, False])
    row = compare_group(hit_a, hit_b, np.array([1.0, 1.0, 2.0, 2.0]), np.array([2.0, 2.0, 2.0, 2.0]))
    assert (row["only_a"], row["only_b"]) == (1, 1)
    assert row["top1_diff_pts"] == 0.0
    assert row["loss_diff"] == pytest.approx(-0.5)


def test_compare_has_one_row_per_band_plus_all():
    bands = [300, 300, 500, 500]
    hits = np.array([True, False, True, False])
    losses = np.ones(4)
    table = compare(bands, hits, hits, losses, losses)
    assert [row["group"] for row in table] == ["300-499", "500-699", "all"]
    assert all(row["mcnemar_p"] == 1.0 and row["holm_p"] == 1.0 for row in table)


def test_per_position_agrees_with_predict_topk():
    data = random_dataset(60, seed=2)
    flat, offsets = legal_cache.build(data["fens"])
    batches = MoveBatches(data, flat, offsets)
    model = build_model({"model": "cnn", "channels": 8, "blocks": 1})
    rows = np.arange(60)
    hits, losses = per_position(model, batches, rows, batch_size=16)
    topk, mean_loss = predict_topk(model, batches, rows, k=1, batch_size=16)
    assert np.array_equal(hits, topk[:, 0] == data["moves"][rows])
    assert losses.mean() == pytest.approx(mean_loss, rel=1e-5)
    assert np.all(np.isfinite(losses)) and not math.isnan(float(losses.sum()))
