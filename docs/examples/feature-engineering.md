# Feature Engineering Example

## Sentiment Analysis with Exponential Decay

This example demonstrates how to use the `exponential_decay` strategy for sentiment analysis. Unlike forward-filling, decay gives older observations less weight.

### Configuration

The `SentimentFeatureGenerator` now accepts a `decay_rate` parameter.

- `fillna_strategy="exponential_decay"`: Activates the decay logic.
- `decay_rate` (float): The factor by which the sentiment score is multiplied for each subsequent row without news. Default is `0.8`.

### Example Usage

```python
from quantrl_lab.data.processing.features.sentiment import SentimentFeatureGenerator
from quantrl_lab.data.processing.sentiment import HuggingFaceProvider, SentimentConfig

import pandas as pd

# Supplied scores avoid any model download or provider credentials.
ohlcv_df = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=3), "Close": [10, 11, 12]})
news_df = pd.DataFrame({"date": ["2025-01-01"], "sentiment_score": [1.0]})

# Initialize provider and config
provider = HuggingFaceProvider()
config = SentimentConfig(text_column="headline", date_column="date")

# Create generator with exponential decay
# A decay rate of 0.8 means the signal retains 80% of its strength each day.
# Day 0: 1.0 (News event)
# Day 1: 0.8
# Day 2: 0.64
# ...
generator = SentimentFeatureGenerator(
    sentiment_provider=provider,
    sentiment_config=config,
    news_data=news_df,
    fillna_strategy="exponential_decay",
    decay_rate=0.8
)

# Generate features
enriched_df = generator.generate(ohlcv_df)
```

## Analyst Estimates Integration

The pipeline also supports integrating analyst grades (e.g., "Strong Buy", "Hold").

### Backward alignment

Each bar receives the latest grade published **at or before** its timestamp. A grade released late in January cannot affect earlier bars in January. For multiple symbols, include `Symbol` in prices and `symbol` in grades.

```python
from quantrl_lab.data.processing import DataProcessor

grades_df = pd.DataFrame({"date": ["2025-01-02"], "analystRatingsStrongBuy": [4]})
processor = DataProcessor(ohlcv_data=ohlcv_df, analyst_grades=grades_df)
processed_data, metadata = processor.data_processing_pipeline()
assert pd.isna(processed_data["analystRatingsStrongBuy"].iloc[0])
```

Missing optional values do not remove price rows. Choose a neutral value or another explicit policy before training; do not backfill from future releases.
