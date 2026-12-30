"""Regression tests for simulation settings passed through backtest factories."""

import pandas as pd
import pytest
from pydantic import ValidationError

from quantrl_lab.environments.core.types import Actions
from quantrl_lab.environments.stock import SingleStockTradingEnv
from quantrl_lab.environments.stock.components.config import SimulationConfig
from quantrl_lab.environments.stock.strategies.actions.standard import StandardActionStrategy
from quantrl_lab.environments.stock.strategies.observations import FeatureAwareObservationStrategy
from quantrl_lab.environments.stock.strategies.rewards import PortfolioValueChangeReward
from quantrl_lab.experiments.backtesting.builder import BacktestEnvironmentBuilder
from quantrl_lab.experiments.backtesting.runner import BacktestRunner


@pytest.fixture
def prices() -> pd.DataFrame:
    return pd.DataFrame({"Close": [100.0] * 30})


@pytest.fixture
def builder(prices: pd.DataFrame) -> BacktestEnvironmentBuilder:
    return (
        BacktestEnvironmentBuilder()
        .with_data(prices, prices, eval_data=prices)
        .with_strategies(StandardActionStrategy(), PortfolioValueChangeReward(), FeatureAwareObservationStrategy())
    )


@pytest.mark.parametrize("legacy", [False, True], ids=["builder", "legacy-factory"])
def test_orders_use_requested_simulation_settings(
    builder: BacktestEnvironmentBuilder, prices: pd.DataFrame, legacy: bool
) -> None:
    if legacy:
        config = BacktestRunner.create_env_config_factory(
            prices,
            prices,
            StandardActionStrategy(),
            PortfolioValueChangeReward(),
            FeatureAwareObservationStrategy(),
            eval_data=prices,
            initial_balance=200,
            transaction_cost_pct=0.01,
            slippage_pct=0.02,
            order_expiration_steps=2,
        )
    else:
        config = builder.with_env_params(
            initial_balance=200, transaction_cost_pct=0.01, slippage=0.02, order_expiration_steps=2
        ).build()

    assert config.parameters["slippage_pct" if legacy else "slippage"] == 0.02
    for factory in (config.train_env_factory, config.eval_env_factory, config.test_env_factory):
        assert callable(factory)
        env = factory()
        assert isinstance(env, SingleStockTradingEnv)
        with env:
            portfolio = env.portfolio
            portfolio.execute_market_order(Actions.Buy, current_price=100, amount_pct=1, current_step=0)
            # One share at $102 after slippage, plus $1.02 commission.
            assert portfolio.executed_orders_history[-1]["price"] == pytest.approx(102)
            assert portfolio.balance == pytest.approx(96.98)

            portfolio.place_limit_order(
                Actions.LimitBuy, current_price=100, amount_pct=1, price_modifier=0.5, current_step=1
            )
            portfolio.process_open_orders(current_step=3, current_price=100)
            assert len(portfolio.pending_orders) == 1
            portfolio.process_open_orders(current_step=4, current_price=100)
            assert not portfolio.pending_orders
            assert portfolio.balance == pytest.approx(96.98)


@pytest.mark.parametrize(
    "params, expected",
    [
        ({}, (0.001, 0.0005, 5)),
        ({"transaction_cost_pct": 0.0, "slippage": 0.0}, (0.0, 0.0, 5)),
        ({"simulation": SimulationConfig(transaction_cost_pct=0.03, slippage=0.04)}, (0.03, 0.04, 5)),
        ({"simulation": {"slippage": 0.01, "order_expiration_steps": 7}}, (0.001, 0.01, 7)),
        ({"simulation": {"slippage": 0.01, "order_expiration_steps": 7}, "slippage": 0.0}, (0.001, 0.0, 7)),
    ],
)
def test_builder_records_effective_settings(
    builder: BacktestEnvironmentBuilder, params: dict[str, object], expected: tuple[float, float, int]
) -> None:
    config = builder.with_env_params(**params).build()
    assert callable(config.train_env_factory)
    env = config.train_env_factory()
    assert isinstance(env, SingleStockTradingEnv)
    with env:
        portfolio = env.portfolio
        assert (portfolio.transaction_cost_pct, portfolio.slippage, portfolio.order_expiration_steps) == expected
    fields = ("transaction_cost_pct", "slippage", "order_expiration_steps")
    assert tuple(config.parameters[k] for k in fields) == expected
    if "simulation" in params:
        assert tuple(config.parameters["simulation"][k] for k in fields) == expected


@pytest.mark.parametrize("params", [{"transaction_cost_pct": -0.1}, {"slippage": 1}, {"order_expiration_steps": 0}])
def test_builder_rejects_invalid_simulation_settings(
    builder: BacktestEnvironmentBuilder, params: dict[str, float]
) -> None:
    with pytest.raises(ValidationError):
        builder.with_env_params(**params).build()
