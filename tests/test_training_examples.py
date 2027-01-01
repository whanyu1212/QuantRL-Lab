"""Exercise example orchestration without network calls or agent training."""

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from quantrl_lab.alpha_research import AlphaSelector
from quantrl_lab.experiments.backtesting.runner import BacktestRunner


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/end_to_end/single_asset"))
    with patch("dotenv.load_dotenv"):
        import train_shared_policy
        import train_single_symbol

    return train_shared_policy, train_single_symbol


def prices() -> pd.DataFrame:
    return pd.DataFrame(
        {"Open": 10, "High": 11, "Low": 9, "Close": 10, "Volume": 100},
        index=pd.date_range("2025-01-01", periods=50),
    )


def test_shared_training_uses_raw_cutoff_and_finite_features(scripts: tuple) -> None:
    shared, _ = scripts
    frames = {symbol: prices() for symbol in ("A", "B")}
    sector = pd.DataFrame({"date": ["2025-01-20"], "gain": [1.5]})
    enrichment = {"A": {"sector_perf_df": sector}}
    with (
        patch.object(shared, "init_data_sources"),
        patch.object(shared, "_fetch_all_symbol_data", return_value=(frames, enrichment)),
        patch.object(AlphaSelector, "suggest_for_universe", return_value=[{"SMA": {"window": 5}}]) as select,
    ):
        panel, cutoff = shared.get_multi_stock_data(shared.RunConfig(symbols=["A", "B"], window_size=3))
    assert cutoff == frames["A"].index[40]
    for frame in select.call_args.args[0].values():
        assert len(frame) == 40 and frame.index.max() < cutoff
    assert np.isfinite(panel.drop(columns="Symbol").values).all()
    assert panel.loc[panel.Symbol == "B", "sector_gain"].eq(0).all()
    assert panel.loc[panel.Symbol == "A", "sector_gain"].iloc[-1] == 1.5
    assert len(panel.loc[panel.index >= cutoff]) == 20


async def test_industry_survives_failed_sector(scripts: tuple) -> None:
    shared, _ = scripts
    profile = pd.DataFrame({"sector": ["Tech"], "industry": ["Chips"]})
    fmp = SimpleNamespace(
        async_fetch_ratings=AsyncMock(return_value=("A", None)),
        async_fetch_company_profile=AsyncMock(return_value=("A", profile)),
        async_fetch_sector_perf=AsyncMock(side_effect=RuntimeError("unavailable")),
        async_fetch_industry_perf=AsyncMock(return_value=("Chips", prices())),
    )
    result = await shared._fetch_enrichment_for_symbol(
        MagicMock(), fmp, None, "A", datetime(2025, 1, 1), datetime(2025, 3, 1)
    )
    assert result["sector_perf_df"] is None
    pd.testing.assert_frame_equal(result["industry_perf_df"], prices())


def test_crossq_reaches_result_inspection(scripts: tuple) -> None:
    _, single = scripts
    result = SimpleNamespace(execution_time=0.1)
    with (
        patch.object(single, "build_processed_data", return_value=(prices(), prices())),
        patch.object(BacktestRunner, "run_job", return_value=result),
        patch.object(BacktestRunner, "inspect_result", autospec=True) as inspect,
    ):
        single.main(single.RunConfig(algo="CrossQ"))
    inspect.assert_called_once_with(result)
