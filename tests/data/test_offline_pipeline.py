"""End-to-end checks using only in-memory market data."""

import pandas as pd
import pytest

from quantrl_lab.data import DataPipeline, NumericConversionStep, TechnicalIndicatorStep


@pytest.mark.parametrize("second_close", ["12.0", "16.0"])
def test_pipeline_keeps_independent_symbol_histories(second_close: str) -> None:
    raw = pd.DataFrame(
        {
            "Symbol": ["A", "B", "A", "B"],
            "Open": [9, 99, 11, 108],
            "High": [11, 102, 17, 111],
            "Low": [8, 98, 10, 105],
            "Close": ["10", "100", second_close, "110"],
            "Volume": ["1000", "2000", "3000", "4000"],
        },
        index=pd.to_datetime(["2025-01-02", "2025-01-02", "2025-01-03", "2025-01-03"]),
    )
    original = raw.copy()
    pipeline = (
        DataPipeline().add_step(NumericConversionStep()).add_step(TechnicalIndicatorStep([{"SMA": {"window": 2}}]))
    )
    result, metadata = pipeline.execute(raw)
    pd.testing.assert_frame_equal(raw, original)
    assert result["Volume"].tolist() == [1000, 2000, 3000, 4000]
    last = result.loc["2025-01-03"].set_index("Symbol")
    assert last["SMA_2"].to_dict() == {"A": (10 + float(second_close)) / 2, "B": 105}
    assert metadata.final_shapes["processed"] == result.shape
