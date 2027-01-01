# Installation

## Prerequisites

- Python 3.11.5 or higher
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

## Quick Install

=== "uv (Recommended)"

    ```bash
    # Clone the repository
    git clone https://github.com/whanyu1212/QuantRL-Lab.git
    cd QuantRL-Lab

    # Install the locked runtime dependencies
    uv sync --locked --no-dev

    # Install with specific extras
    uv sync --locked --extra dev --extra notebooks

    # Activate virtual environment
    source .venv/bin/activate
    ```

=== "pip"

    ```bash
    # Clone the repository
    git clone https://github.com/whanyu1212/QuantRL-Lab.git
    cd QuantRL-Lab

    # Create virtual environment
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate

    # Install package
    pip install -e ".[dev,notebooks]"
    ```

## Optional provider credentials

Skip this section for [synthetic data](../examples/basic-backtest.md), your own historical files, or Yahoo Finance. Only the last of these needs a network connection after setup.

If you use another provider, set its variables in the process environment. Alternatively, copy `.env.example` to `.env` **only if you don't already have one**, edit it locally, and call `load_dotenv()` from `dotenv` before constructing loaders. Never commit the file or paste its contents into a report.

| Provider | Variables | Access |
| --- | --- | --- |
| Alpaca | `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` | Account required. Market data coverage depends on the feed and plan. |
| Alpha Vantage | `ALPHA_VANTAGE_API_KEY` | Limited daily data with a free key; intraday and full history can require premium access. |
| Financial Modeling Prep | `FMP_API_KEY` | Endpoint and historical coverage depend on your plan. |

## Verify Installation

```bash
# Check imports
python -c "from quantrl_lab import environments, data, experiments; print('Installation successful')"

# From a checkout with dev dependencies installed, exclude live API calls
uv run --locked --extra dev pytest -m "not integration"
```

## Jupyter Setup (Optional)

Install the `notebooks` extra first. To launch a notebook server, install Jupyter Notebook separately or use an editor that supports Jupyter kernels.

```bash
# Install Jupyter kernel
python -m ipykernel install --user --name quantrl-lab --display-name "QuantRL-Lab"

# Start Jupyter
jupyter notebook
# Then select "QuantRL-Lab" kernel in notebook
```

## Troubleshooting

??? warning "Import Error: `ModuleNotFoundError: No module named 'quantrl_lab'`"
    Ensure you're in the virtual environment:
    ```bash
    source .venv/bin/activate  # Unix/Mac
    .venv\Scripts\activate     # Windows
    ```

??? warning "API Key Errors"
    Check the variable names and whether the endpoint is available on your plan. Confirm that `.env` is loaded before constructing a client. Do not print secret values.

??? warning "Dependency Conflicts"
    From the checkout, run `uv sync --locked` to restore the locked environment. Include any extras you use in the same command.

## Next Steps

- [Quickstart Guide](quickstart.md) - Train your first agent
- [Configuration](configuration.md) - Customize environment settings
- [Examples](../examples/basic-backtest.md) - Run a PPO backtest
