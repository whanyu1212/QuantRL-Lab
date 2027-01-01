# Utilities

## Experiments

::: quantrl_lab.experiments.backtesting.core
    options:
        show_root_heading: true

::: quantrl_lab.experiments.backtesting.runner
    options:
        show_root_heading: true

`OptunaRunner.optimize_hyperparameters` accepts `direction="maximize"` (default) or `direction="minimize"`.
Use a distinct study name when changing the metric or direction: an existing SQLite study retains its original direction.

::: quantrl_lab.experiments.tuning.optuna_runner
    options:
        show_root_heading: true

## Data Partitioning

::: quantrl_lab.data.partitioning.date_range
    options:
        show_root_heading: true

::: quantrl_lab.data.partitioning.ratio
    options:
        show_root_heading: true

## Indicator Registry

::: quantrl_lab.data.indicators.registry
    options:
        show_root_heading: true

## Environment Utilities

::: quantrl_lab.environments.utils.market_data
    options:
        show_root_heading: true
