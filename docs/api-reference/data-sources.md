# Data Sources

## Base Interface

::: quantrl_lab.data.interface
    options:
        show_root_heading: true

For fundamentals, the second positional argument is a reporting frequency for Yahoo Finance or a list of metrics for Alpha Vantage. Alpaca and Yahoo Finance do not provide instrument discovery; check `supports_feature("instrument_discovery")` before calling `list_available_instruments()`.

## Data Loaders

### Alpaca
::: quantrl_lab.data.sources.alpaca_loader
    options:
        show_root_heading: true

### YFinance
::: quantrl_lab.data.sources.yfinance_loader
    options:
        show_root_heading: true

### Alpha Vantage
::: quantrl_lab.data.sources.alpha_vantage_loader
    options:
        show_root_heading: true

### Financial Modeling Prep (FMP)
::: quantrl_lab.data.sources.fmp_loader
    options:
        show_root_heading: true

## Registry
::: quantrl_lab.data.source_registry
    options:
        show_root_heading: true
