# Hyperparameter tuning

Use the imports, frames, `runner` and `build_config` from the [offline PPO example](basic-backtest.md). For a fresh experiment, skip the final `run_job` call until you have chosen the parameters.

`OptunaRunner` optimizes a metric from the builder's `test_data` slot. Pass **validation rows** there during tuning. The final `test_df` stays outside the study.

```python
from quantrl_lab.experiments.tuning.optuna_runner import OptunaRunner

boundary = int(len(train_df) * 0.8)
fit, validation = train_df.iloc[:boundary], train_df.iloc[boundary:]
tuner = OptunaRunner(runner=runner, storage_url="sqlite:///:memory:")
study = tuner.optimize_hyperparameters(
    algo_class=PPO,
    env_config=build_config(fit, validation),
    study_name="offline-ppo",
    search_space={"learning_rate": {"type": "float", "low": 1e-4, "high": 1e-3, "log": True}},
    fixed_params={"n_steps": 32, "batch_size": 32, "seed": 42},
    n_trials=2, total_timesteps=128, num_eval_episodes=1,
    optimization_metric="test_avg_return_pct", direction="maximize",
)
print(study.best_params)
```

Two trials only verify the workflow. To score the chosen configuration, use `build_config(train_df, test_df)` and pass `{**study.best_params, "n_steps": 32, "batch_size": 32, "seed": 42}` as `algorithm_config` in the final job. Use the same number of training environments as during tuning (the default is four). See the [experiments guide](../experiments.md) for persistent studies.
