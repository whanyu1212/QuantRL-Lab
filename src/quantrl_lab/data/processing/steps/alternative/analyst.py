"""Analyst data processing steps."""

import pandas as pd
from loguru import logger

from quantrl_lab.data.processing.metadata import ProcessingMetadata
from quantrl_lab.data.utils import merge_asof_features


class AnalystEstimatesStep:
    """
    Merge analyst grades and ratings into the DataFrame.

    This step merges historical analyst data (grades, ratings) onto the main
    OHLCV DataFrame based on timestamps. Since analyst updates are sparse,
    values are forward-filled to represent the "current" analyst consensus
    at each time step.

    Attributes:
        grades_df (pd.DataFrame): Historical grades data.
        ratings_df (pd.DataFrame): Historical ratings data.
    """

    def __init__(self, grades_df: pd.DataFrame | None = None, ratings_df: pd.DataFrame | None = None):
        self.grades_df = grades_df
        self.ratings_df = ratings_df

    def process(self, data: pd.DataFrame, metadata: ProcessingMetadata) -> pd.DataFrame:
        """
        Merge and forward-fill analyst data.

        Args:
            data: Input OHLCV DataFrame (must have datetime index or 'Date'/'Timestamp' column)
            metadata: Processing metadata

        Returns:
            DataFrame with added analyst features
        """
        if (self.grades_df is None or self.grades_df.empty) and (self.ratings_df is None or self.ratings_df.empty):
            return data

        df = data.copy()

        for name, features, drop_columns in (
            ("grades", self.grades_df, ["symbol"]),
            ("ratings", self.ratings_df, ["symbol", "rating"]),
        ):
            if features is None or features.empty:
                continue
            if "date" not in features.columns:
                logger.warning("Analyst {} data is missing a 'date' column. Skipping enrichment.", name)
                continue
            has_symbol = "symbol" in features.columns
            by_symbol = "Symbol" in df.columns and has_symbol
            df, added_columns = merge_asof_features(
                df,
                features.drop_duplicates(subset=["date", "symbol"] if has_symbol else ["date"], keep="last"),
                feature_date_column="date",
                drop_columns=drop_columns,
                base_by_columns=["Symbol"] if by_symbol else [],
                feature_by_columns=["symbol"] if by_symbol else [],
            )
            metadata.add_optional_columns(added_columns)

        return df

    def get_step_name(self) -> str:
        return "Analyst Estimates Enrichment"
