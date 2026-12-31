"""Numeric conversion processing step."""

from typing import List, Optional

import pandas as pd

from quantrl_lab.data.config import config
from quantrl_lab.data.processing.processor import ProcessingMetadata


def _should_convert(column: str, values: pd.Series) -> bool:
    """Exclude identifiers and dates when inferring numeric columns."""
    name = column.lower()
    if name == "symbol" or name in (col.lower() for col in config.DATE_COLUMNS):
        return False
    # A four-digit volume can otherwise be parsed as a year.
    if name in config.OHLCV_COLUMNS_LOWER:
        return True

    sample = values.dropna()
    if sample.empty:
        return False
    try:
        pd.to_datetime(sample.iloc[0])
    except (ValueError, TypeError):
        return True
    return False


def convert_numeric_columns(df: pd.DataFrame, columns: Optional[List[str]]) -> pd.DataFrame:
    """Convert object and string columns in place for both processing APIs.

    Args:
        df: Data to update.
        columns: Explicit columns, or None to infer columns excluding symbols and dates.

    Returns:
        The input frame with invalid numeric values coerced to missing values.
    """
    if columns is not None and not isinstance(columns, list):
        raise ValueError(f"Invalid type for 'columns': expected list, got {type(columns).__name__}.")

    candidates = df.columns if columns is None else columns
    for col in candidates:
        if col not in df.columns or not pd.api.types.is_string_dtype(df[col].dtype):
            continue
        if columns is not None or _should_convert(col, df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


class NumericConversionStep:
    """
    Convert DataFrame columns to numeric types.

    This step converts object and string columns to numeric, while preserving
    dates and symbols during inference. Useful for ensuring proper data types before
    feeding to ML models.

    Example:
        >>> step = NumericConversionStep(columns=["volume", "price"])
        >>> result = step.process(df, metadata)
    """

    def __init__(self, columns: Optional[List[str]] = None):
        """
        Initialize numeric conversion step.

        Args:
            columns (List[str], optional): Specific columns to convert. If None, converts
                object and string columns excluding dates and symbols. Defaults to None.
        """
        self.columns = columns

    def process(self, data: pd.DataFrame, metadata: ProcessingMetadata) -> pd.DataFrame:
        """
        Convert specified columns to numeric.

        Args:
            data (pd.DataFrame): Input DataFrame.
            metadata (ProcessingMetadata): Processing metadata (not modified).

        Returns:
            pd.DataFrame: DataFrame with numeric columns.

        Raises:
            ValueError: If columns is not a list.
        """
        return convert_numeric_columns(data.copy(), self.columns)

    def get_step_name(self) -> str:
        """Return step name."""
        return "Numeric Conversion"
