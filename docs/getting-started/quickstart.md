# Quickstart

Start with the [offline PPO backtest](../examples/basic-backtest.md) if you want a reproducible run without credentials. To try real historical prices, follow the [installation guide](installation.md) and run the example below. It uses Yahoo Finance over the network and does not place orders.

## Historical prices without a key

```python
from quantrl_lab.data import DataProcessor, YFinanceDataLoader

prices = YFinanceDataLoader().get_historical_ohlcv_data(
    symbols="AAPL", start="2021-01-01", end="2024-01-01", timeframe="1d"
)
if prices.empty:
    raise RuntimeError("No prices returned. Check connectivity or use the offline backtest.")

splits, metadata = DataProcessor(prices.sort_values("Date")).data_processing_pipeline(
    indicators=[{"SMA": {"window": 20}}], split_config={"train": 0.8, "test": 0.2}
)
train_df, test_df = splits["train"], splits["test"]
print(metadata["date_ranges"])
```

The first 19 rows are warm-up for the moving average. Check the resulting dates before comparing runs. Pass `train_df` and `test_df` into the [environment builder](../examples/basic-backtest.md#train-and-evaluate). Keep the test period out of feature selection and hyperparameter searches.

## Strategies

### Try Different Reward Strategies

All built-in reward strategies:

| Class | Import | Description |
|-------|--------|-------------|
| `PortfolioValueChangeReward` | `strategies.rewards` | Raw portfolio value change each step |
| `DifferentialSharpeReward` | `strategies.rewards` | Return scaled by total volatility (Sharpe-based) |
| `DifferentialSortinoReward` | `strategies.rewards` | Return scaled by downside volatility only (Sortino-based) |
| `DrawdownPenaltyReward` | `strategies.rewards` | Penalizes drawdown from portfolio peak |
| `TurnoverPenaltyReward` | `strategies.rewards` | Penalizes excessive trading / high turnover |
| `InvalidActionPenalty` | `strategies.rewards` | Penalizes invalid actions (e.g. selling with no position) |
| `OrderExpirationPenaltyReward` | `strategies.rewards` | Penalizes limit/stop orders that expire unfilled |
| `BoredomPenaltyReward` | `strategies.rewards.boredom` | Penalizes holding a stale position past a grace period |
| `LimitExecutionReward` | `strategies.rewards.execution_bonus` | Rewards price improvement from limit order fills vs market price |
| `CompositeReward` | `strategies.rewards` | Weighted combination of any of the above |

!!! note
    `BoredomPenaltyReward` and `LimitExecutionReward` are not yet exported from the top-level `strategies.rewards` package — import them directly from their modules.

Use `CompositeReward` to blend multiple signals:

```python
from quantrl_lab.environments.stock.strategies.rewards import (
    CompositeReward,
    PortfolioValueChangeReward,
    DifferentialSortinoReward,
    InvalidActionPenalty,
    TurnoverPenaltyReward,
)

reward_strategy = CompositeReward(
    strategies=[
        PortfolioValueChangeReward(),      # (1)!
        DifferentialSortinoReward(),       # (2)!
        InvalidActionPenalty(),            # (3)!
        TurnoverPenaltyReward(),           # (4)!
    ],
    weights=[0.5, 0.3, 0.1, 0.1],
    auto_scale=True  # (5)!
)
```

1. Rewards portfolio value growth each step
2. Return scaled by downside volatility — penalizes losses more than equivalent gains
3. Penalizes invalid actions (e.g. selling with no position held)
4. Penalizes excessive trading to discourage overtrading
5. Normalizes each component to N(0,1) before weighting — recommended when combining strategies with different scales

### Custom Reward Strategies

Use the current portfolio and the previous step's value to compute a reward. Never read future prices. For example, this variant penalizes losses twice as heavily as gains:

```python
from quantrl_lab.environments.core.interfaces import TradingEnvProtocol
from quantrl_lab.environments.stock.strategies.rewards import PortfolioValueChangeReward

class LossAverseReward(PortfolioValueChangeReward):
    def calculate_reward(self, env: TradingEnvProtocol) -> float:
        change = super().calculate_reward(env)
        return 2 * change if change < 0 else change
```

Pass `LossAverseReward()` as the builder's `reward` argument. See [environment configuration](configuration.md), [experiments](../experiments.md) and the [data processing API](../api-reference/processing.md) for more options.
