# Offline PPO backtest

This checks the training and evaluation path, not whether a strategy is profitable. After [installation](../getting-started/installation.md), run the blocks in order in one Python session. No account, data download or broker connection is required.

## Create a chronological split

```python
import numpy as np
import pandas as pd
from quantrl_lab.data import DataProcessor

rng = np.random.default_rng(42)
close = 100 * np.exp(rng.normal(0, 0.01, 320).cumsum())
prices = pd.DataFrame({
    "Date": pd.bdate_range("2023-01-02", periods=len(close)),
    "Open": close, "High": close * 1.01, "Low": close * 0.99,
    "Close": close, "Volume": rng.integers(1000, 5000, len(close)),
})
splits, metadata = DataProcessor(prices).data_processing_pipeline(
    indicators=[{"SMA": {"window": 10}}], split_config={"train": 0.8, "test": 0.2}
)
train_df, test_df = splits["train"], splits["test"]
print(metadata["date_ranges"])
```

## Train and evaluate

The builder creates separate training and evaluation environments. The holdout must be longer than the observation window. For real prices, substitute the two frames from the [Yahoo Finance example](../getting-started/quickstart.md).

```python
from stable_baselines3 import PPO
from quantrl_lab.environments.stock.strategies.actions import StandardActionStrategy
from quantrl_lab.environments.stock.strategies.observations import FeatureAwareObservationStrategy
from quantrl_lab.environments.stock.strategies.rewards import PortfolioValueChangeReward
from quantrl_lab.experiments.backtesting.builder import BacktestEnvironmentBuilder
from quantrl_lab.experiments.backtesting.core import ExperimentJob
from quantrl_lab.experiments.backtesting.runner import BacktestRunner

def build_config(train, holdout):
    return (
        BacktestEnvironmentBuilder()
        .with_data(train_data=train, test_data=holdout)
        .with_strategies(
            action=StandardActionStrategy(), reward=PortfolioValueChangeReward(),
            observation=FeatureAwareObservationStrategy(),
        )
        .with_env_params(window_size=10, initial_balance=10_000)
        .build()
    )

runner = BacktestRunner(verbose=False)
result = runner.run_job(ExperimentJob(
    algorithm_class=PPO, env_config=build_config(train_df, test_df),
    algorithm_config={"n_steps": 64, "batch_size": 32, "seed": 42},
    n_envs=1, total_timesteps=128, num_eval_episodes=1,
))
if result.status != "completed":
    raise RuntimeError(result.error)
print("Holdout return (%):", result.metrics["test_avg_return_pct"])
```

The short run is a smoke test. For research, use a longer training period, compare multiple seeds and [tune on validation data](hyperparameter-tuning.md), not the final test period.
