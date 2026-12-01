"""Contract tests for the standard regime-gate interface and the benchmark pipeline."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from pairs_trading.benchmark.backtest import backtest_pair, backtest_portfolio
from pairs_trading.benchmark.config import (
    BacktestConfig,
    BenchmarkConfig,
    DataConfig,
    WalkForwardConfig,
)
from pairs_trading.benchmark.data import load_universe
from pairs_trading.benchmark.run import run_benchmark
from pairs_trading.benchmark.metrics import trading_metrics
from pairs_trading.benchmark.splits import Fold, fold_masks, walk_forward_folds
from pairs_trading.data.labels import FEATURE_NAMES, _first_touch_label
from pairs_trading.gate import (
    GateConfig,
    GateReversionEstimator,
    RegimeGate,
    TradeRules,
    available_models,
    build_pair_dataset,
    make_windows,
)
from pairs_trading.gate.dataset import NO_LABEL_END, PairDataset, label_end_dates
from pairs_trading.signals.reversion import ReversionProbabilityEstimator

RULES = TradeRules(entry_z=1.5, target_z=0.5, stop_z=3.0, horizon=8)
SMALL = {
    "tft": {"d_model": 8, "n_heads": 2},
    "autoformer": {"d_model": 8, "num_layers": 1},
    "wtransformer": {"d_model": 8, "num_heads": 2},
}


@pytest.fixture(scope="module")
def datasets():
    cfg = DataConfig(
        source="synthetic", synthetic_pairs=2, start="2015-01-01", end="2018-12-31"
    )
    return {
        p.pair_id: build_pair_dataset(p, a, b, rules=RULES, formation_end="2016-06-30")
        for p, a, b in load_universe(cfg)
    }


@pytest.fixture(scope="module")
def ds(datasets):
    return next(iter(datasets.values()))


# -- labels ------------------------------------------------------------------


def test_first_touch_label_order_matters():
    # short-spread trade (z>0): target 0.5 hit on day 2, stop on day 3 -> good trade
    assert _first_touch_label(2.0, np.array([1.8, 0.4, 3.5]), 0.5, 3.0) == 1
    # stop first -> bad trade, even though it later reverts
    assert _first_touch_label(2.0, np.array([3.2, 0.1]), 0.5, 3.0) == 0
    # long-spread trade (z<0) never reaches -0.5 -> bad
    assert _first_touch_label(-2.0, np.array([-1.9, -1.2, -0.8]), 0.5, 3.0) == 0


# -- dataset / windows ----------------------------------------------------------


def test_features_are_canonical_and_finite(ds):
    assert tuple(ds.features.columns) == FEATURE_NAMES
    assert np.isfinite(ds.features.to_numpy()).all()
    assert set(np.unique(ds.labels)) <= {-1, 0, 1}


def test_window_ends_on_decision_date(ds):
    w = make_windows(ds, 20, select="labeled")
    i = len(w) // 2
    row = ds.features.loc[pd.Timestamp(w.dates[i])].to_numpy()
    np.testing.assert_allclose(w.x[i, -1], row)
    assert (w.labels >= 0).all()


def test_signal_windows_include_unlabeled_tail(ds):
    sig = make_windows(ds, 20, select="signal")
    lab = make_windows(ds, 20, select="labeled")
    assert len(sig) >= len(lab)
    zs = ds.z.reindex(pd.DatetimeIndex(sig.dates)).abs()
    assert (zs >= RULES.entry_z).all()


def test_hedge_ratio_uses_formation_only(ds):
    from statsmodels.api import OLS, add_constant

    form = slice(None, ds.formation_end)
    beta = (
        OLS(ds.price_a.loc[form], add_constant(ds.price_b.loc[form]))
        .fit()
        .params.iloc[1]
    )
    assert ds.hedge_ratio == pytest.approx(beta)


# -- model contract ---------------------------------------------------------------


@pytest.mark.parametrize("name", available_models())
def test_every_model_honours_the_contract(name, ds, tmp_path):
    cfg = GateConfig(input_length=24, epochs=2, batch_size=32, model_kwargs=SMALL)
    tf = RegimeGate.frame_transform(name, cfg)
    w = make_windows(ds, cfg.input_length, tf, select="labeled")
    gate = RegimeGate(name, w.x.shape[-1], w.feature_names, cfg, label_horizon=8)
    n = len(w)
    gate.fit(w.subset(np.arange(n) < n * 0.8), w.subset(np.arange(n) >= n * 0.8))

    p = gate.predict_proba(w)
    assert p.shape == (n,) and p.dtype == np.float32
    assert ((p >= 0) & (p <= 1)).all()

    path = gate.save(tmp_path / f"{name}.pt")
    loaded = RegimeGate.load(path)
    np.testing.assert_allclose(loaded.predict_proba(w), p, rtol=1e-5, atol=1e-6)
    assert loaded.label_horizon == 8

    # live path from a raw canonical feature frame matches the windowed path
    live = gate.predict_frame(ds.features.loc[: pd.Timestamp(w.dates[-1])])
    assert live == pytest.approx(float(p[-1]), abs=1e-5)


def test_wrong_input_shape_rejected(ds):
    cfg = GateConfig(input_length=24, epochs=1, model_kwargs=SMALL)
    w = make_windows(ds, 24, select="labeled")
    gate = RegimeGate("logistic", w.x.shape[-1], w.feature_names, cfg)
    gate.fit(w)
    with pytest.raises(ValueError):
        gate.predict_proba(w.x[:, :10])


def test_estimator_plugs_into_signals_layer(ds):
    cfg = GateConfig(input_length=24, epochs=1)
    w = make_windows(ds, 24, select="labeled")
    gate = RegimeGate(
        "logistic", w.x.shape[-1], w.feature_names, cfg, label_horizon=RULES.horizon
    )
    gate.fit(w)
    est: ReversionProbabilityEstimator = GateReversionEstimator(
        gate
    )  # satisfies the Protocol
    p_t = est.probability(ds.features, horizon=RULES.horizon)
    assert 0 < p_t <= 1
    assert isinstance(est.allow_entry(ds.features), bool)


def test_estimator_rejects_mismatched_horizon(ds):
    """A gate trained on an 8-day outcome must not answer a 5-day question."""
    cfg = GateConfig(input_length=24, epochs=1)
    w = make_windows(ds, 24, select="labeled")
    gate = RegimeGate("logistic", w.x.shape[-1], w.feature_names, cfg, label_horizon=8)
    gate.fit(w)
    with pytest.raises(ValueError, match="8-day"):
        GateReversionEstimator(gate).probability(ds.features, horizon=5)
    gate.label_horizon = None  # unknown training horizon
    with pytest.raises(ValueError, match="label_horizon"):
        GateReversionEstimator(gate)


# -- splits / backtest -------------------------------------------------------------


def test_label_end_is_t_plus_h_in_the_pairs_own_series():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-10", "2020-01-11"])
    ends = label_end_dates(pd.Series([1.0, 2.0, 3.0, 4.0], index=idx), horizon=2)
    # t=Jan 1 -> 2 observations later is Jan 10 (the gap is skipped, not counted)
    assert ends.iloc[0] == pd.Timestamp("2020-01-10")
    assert ends.iloc[1] == pd.Timestamp("2020-01-11")
    assert (ends.iloc[2:] == pd.Timestamp(NO_LABEL_END)).all()


def test_purge_uses_each_pairs_label_end_not_the_calendar():
    """Review comment 1: a pair with missing days must not leak into the next block."""
    fold = Fold(
        0,
        train_start=pd.Timestamp("2020-01-01"),
        val_start=pd.Timestamp("2020-03-01"),
        test_start=pd.Timestamp("2020-04-01"),
        test_end=pd.Timestamp("2020-05-01"),
    )
    # Same decision date, ~3 weeks before val. Pair A's label ends before val;
    # pair B has a data gap, so its t+H lands inside val -> must be purged.
    dates = pd.to_datetime(["2020-02-07", "2020-02-07", "2020-03-20", "2020-03-20"])
    ends = pd.to_datetime(["2020-02-19", "2020-03-04", "2020-03-31", "2020-04-02"])
    tr, va, te = fold_masks(dates.to_numpy(), ends.to_numpy(), fold)
    assert tr.tolist() == [True, False, False, False]
    assert va.tolist() == [False, False, True, False]
    assert not te.any()


def test_walk_forward_never_trains_or_validates_on_formation(ds):
    """Review comment 6: features inside formation come from the in-sample fit."""
    cal = ds.features.index
    folds = walk_forward_folds(
        cal,
        ds.formation_end,
        n_folds=3,
        val_fraction=0.15,
        initial_train_fraction=0.3,
    )
    w = make_windows(ds, 20, select="labeled")
    dates, ends = pd.DatetimeIndex(w.dates), pd.DatetimeIndex(w.label_ends)
    for f in folds:
        assert f.train_start > ds.formation_end
        tr, va, te = fold_masks(w.dates, w.label_ends, f)
        assert tr.any() and va.any() and te.any()
        assert (dates[tr | va] > ds.formation_end).all()
        assert (ends[tr] < f.val_start).all()  # train labels end before val
        assert (ends[va] < f.test_start).all()  # val labels end before test
        assert not (tr & va).any() and not ((tr | va) & te).any()
    # test blocks are consecutive and start after the initial train block
    assert all(a.test_end < b.test_start for a, b in zip(folds, folds[1:]))
    assert folds[0].test_start > folds[0].val_start


def test_oracle_backtest_matches_labels(datasets):
    """Labels and backtest share one rule: a perfect gate only ever exits at target."""
    start = max(d.formation_end for d in datasets.values())
    end = min(d.z.index[-1] for d in datasets.values())
    probs = {pid: (d.labels == 1).astype(float) for pid, d in datasets.items()}
    _, trades = backtest_portfolio(
        datasets, probs, start, end, RULES, BacktestConfig(), 0.5
    )
    assert len(trades) > 0
    assert set(trades["reason"]) <= {"target", "end"}


def _toy_pair(z_path):
    """Minimal PairDataset whose spread/z follow ``z_path`` (beta=1, B flat)."""
    idx = pd.bdate_range("2020-01-01", periods=len(z_path))
    z = pd.Series(z_path, index=idx, dtype=float)
    feats = pd.DataFrame(0.0, index=idx, columns=list(FEATURE_NAMES))
    return PairDataset(
        pair_id="TOY",
        features=feats,
        labels=pd.Series(-1, index=idx, dtype=np.int8),
        label_end=label_end_dates(z, RULES.horizon),
        z=z,
        spread=z.copy(),
        price_a=100.0 + z,
        price_b=pd.Series(100.0, index=idx),
        hedge_ratio=1.0,
        intercept=0.0,
        formation_end=idx[0],
        cointegration_pvalue=0.0,
        rules=RULES,
    )


def test_same_day_stop_and_target_is_a_stop_in_labels_and_backtest():
    """Review comment 3: one tie rule for the label and the executed trade."""
    # z = 2.0 -> entry (short spread); next day jumps to -3.5: through the target
    # AND past the stop on the same day.
    z_path = [0.0, 2.0, -3.5, -3.6, 0.0, 0.0]
    assert _first_touch_label(2.0, np.array(z_path[2:]), 0.5, 3.0) == 0
    ds = _toy_pair(z_path)
    always = pd.Series(1.0, index=ds.z.index)
    _, trades = backtest_pair(
        ds, always, ds.z.index[0], ds.z.index[-1], RULES, BacktestConfig(), 0.5
    )
    assert trades[0].reason == "stop"


def test_max_drawdown_counts_from_starting_equity():
    """Review comment 4: a first-day loss is a drawdown."""
    ret = pd.Series([-0.10, 0.05], index=pd.bdate_range("2020-01-01", periods=2))
    m = trading_metrics(ret, pd.DataFrame(), capital=1.0)
    assert m["max_drawdown"] == pytest.approx(-0.10)


# -- end to end --------------------------------------------------------------------


def test_benchmark_end_to_end(tmp_path):
    cfg = BenchmarkConfig(
        name="test",
        models=("logistic", "tft"),
        seeds=(0,),
        data=DataConfig(
            source="synthetic",
            synthetic_pairs=2,
            start="2015-01-01",
            end="2018-12-31",
            formation_end="2016-06-30",
        ),
        rules=RULES,
        gate=GateConfig(input_length=20, epochs=2, model_kwargs=SMALL),
        walk_forward=WalkForwardConfig(n_folds=2, min_train_signals=30),
    )
    res = run_benchmark(cfg, out_root=tmp_path)
    assert list(res.summary.index) == ["logistic", "tft", "ungated", "oracle"]
    assert res.summary.loc["ungated", "take_rate"] == 1.0
    assert res.summary.loc["oracle", "auc"] == 1.0
    for f in (
        "report.md",
        "summary.csv",
        "predictions.csv.gz",
        "equity.csv",
        "models/tft_seed0.pt",
    ):
        assert (res.out_dir / f).exists()
    # every model is scored on the same decisions as the ungated reference
    p = res.predictions

    def keys(s):
        return set(
            map(tuple, p[p.strategy == s][["pair_id", "date"]].astype(str).to_numpy())
        )

    assert keys("tft") == keys("logistic") == keys("ungated")
    # every strategy covers the same evaluated folds
    folds_by = p.groupby("strategy")["fold"].unique().map(lambda f: sorted(f))
    assert folds_by["tft"] == folds_by["logistic"] == folds_by["ungated"]
    assert RegimeGate.load(res.out_dir / "models" / "tft_seed0.pt").label_horizon == 8


def test_benchmark_fails_clearly_when_every_fold_is_skipped(tmp_path):
    """Review comment 2: no silent fallback to a stale model / empty run."""
    cfg = BenchmarkConfig(
        name="skip",
        models=("logistic",),
        data=DataConfig(
            source="synthetic",
            synthetic_pairs=1,
            start="2015-01-01",
            end="2018-12-31",
            formation_end="2016-06-30",
        ),
        rules=RULES,
        gate=GateConfig(input_length=20, epochs=1),
        walk_forward=WalkForwardConfig(n_folds=2, min_train_signals=10**6),
    )
    with pytest.raises(RuntimeError, match="no fold has enough training signals"):
        run_benchmark(cfg, out_root=tmp_path)


def test_config_file_loads():
    from pairs_trading.benchmark.config import load_config

    for path in ("configs/benchmark.toml", "configs/smoke.toml"):
        cfg = load_config(path)
        assert set(cfg.models) <= set(available_models())
        assert dataclasses.is_dataclass(cfg.rules)
