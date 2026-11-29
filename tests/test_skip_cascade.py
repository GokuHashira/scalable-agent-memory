"""Encoder-skipping cascades: signal definitions, dev-only threshold tuning, and the reference policies."""

import numpy as np
import pytest

from mem27.retrieval.skip_cascade import (
    METRICS,
    analyse,
    bm25_margin,
    score,
    session_concentration,
    tune_threshold,
)


def test_signals():
    assert bm25_margin({"scores": [10.0, 9.0]}) == pytest.approx(0.1)
    assert bm25_margin({"scores": [4.0]}) == 1.0 and bm25_margin({"scores": []}) == 0.0
    bundle = {"note_ids": ["h:s1:0", "h:s1:3", "h:s2:1", "h:s1:9"]}
    assert session_concentration(bundle) == 0.75 and session_concentration({"note_ids": []}) == 0.0


def make_table(n: int = 200, seed: int = 0) -> dict:
    """The cheap plan is right exactly when the signal is high, so a perfect threshold exists at 0.5."""
    rng = np.random.default_rng(seed)
    signal = rng.random(n)
    good = signal >= 0.5
    table = {
        "split": np.array(["dev" if i % 4 == 0 else "test" for i in range(n)]),
        "bm25_margin": signal,
        "session_concentration": rng.random(n),  # uninformative
        "encode_ms": np.full(n, 300.0),
        "cheap_ms": np.full(n, 2.0),
        "full_ms": np.full(n, 302.0),
    }
    for metric in METRICS:
        table[f"cheap:{metric}"] = good.astype(float)
        table[f"full:{metric}"] = np.ones(n)
    return table


def test_threshold_is_tuned_on_dev_only_and_respects_the_tolerance():
    table = make_table()
    dev = table["split"] == "dev"
    tau = tune_threshold(table, "bm25_margin", "turn_recall@20", 0.0)
    assert tau == table["bm25_margin"][dev & (table["bm25_margin"] >= 0.5)].min()  # lowest lossless dev value
    table["bm25_margin"][~dev] = 0.0  # test-split values must not influence the choice
    assert tune_threshold(table, "bm25_margin", "turn_recall@20", 0.0) == tau
    assert tune_threshold(table, "bm25_margin", "turn_recall@20", 0.05) <= tau  # more tolerance, more skipping
    uninformative = make_table()
    uninformative["bm25_margin"] = np.zeros(len(dev))  # skipping anything skips everything, losing half
    assert tune_threshold(uninformative, "bm25_margin", "turn_recall@20", 0.0) == float("inf")


def test_score_and_reference_policies():
    table = make_table()
    test = table["split"] == "test"
    perfect = score(table, table["bm25_margin"] >= 0.5, test, "perfect")
    assert perfect["turn_recall@20"]["delta_vs_full"] == 0.0 and 0.4 < perfect["skip_rate"] < 0.6
    assert perfect["turn_recall@20"]["random_at_same_rate"] < perfect["turn_recall@20"]["value"]
    assert perfect["encode_ms_saved_per_query"] == pytest.approx(300.0 * perfect["skip_rate"])

    report = analyse(table)
    by_name = {row["policy"]: row for row in report["policies"]}
    assert by_name["always full"]["skip_rate"] == 0.0 and by_name["always cheap"]["skip_rate"] == 1.0
    assert by_name["oracle on turn_recall@20"]["turn_recall@20"]["delta_vs_full"] == 0.0
    tuned = next(row for name, row in by_name.items() if name.startswith("bm25_margin") and "loss <= 0.0)" in name)
    assert tuned["turn_recall@20"]["delta_vs_full"] > -0.05 and tuned["skip_rate"] > 0.3  # informative signal
    assert by_name["bm25_margin >= 0.1 (AgentIR)"]["turn_recall@20"]["delta_vs_full"] < -0.3  # 0.1 is too low here
    weak = next(row for name, row in by_name.items() if name.startswith("session_concentration") and "0.0)" in name)
    assert weak["skip_rate"] < tuned["skip_rate"]
    curves = report["curves"]
    assert curves["bm25_margin"][0]["skip_rate"] == 0.0
    assert curves["bm25_margin"][5]["turn_recall@20"] > curves["session_concentration"][5]["turn_recall@20"]
