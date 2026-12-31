#!/usr/bin/env bash
# Build from the sdist, then install only what the wheel declares.
set -euo pipefail
cd "$(dirname "$0")/.."

work=$(mktemp -d "${TMPDIR:-/tmp}/quantrl-wheel.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
uv build --out-dir "$work/dist"
uv export --locked --no-dev --no-emit-project --no-hashes --output-file "$work/constraints.txt" --quiet
uv venv "$work/env"
python="$work/env/bin/python"
uv pip install --python "$python" --constraints "$work/constraints.txt" "$work"/dist/*.whl
uv pip check --python "$python"

# Isolated mode ignores PYTHONPATH and the checkout, even in an activated dev environment.
expected=$(uv version --short)
"$python" -I - "$expected" <<'PY'
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import quantrl_lab
from quantrl_lab.data import DataProcessor, YFinanceDataLoader
from quantrl_lab.environments.stock import SingleStockTradingEnv
from quantrl_lab.experiments.backtesting.runner import BacktestRunner

installed = Path(quantrl_lab.__file__).resolve().parent
assert installed.is_relative_to(sys.prefix)
source = Path("src/quantrl_lab")
missing = [p for p in source.rglob("*.py") if not (installed / p.relative_to(source)).is_file()]
assert not missing, f"Source modules missing from wheel: {missing}"
assert quantrl_lab.__version__ == version("quantrl-lab") == sys.argv[1]
for extra in ("pytest", "mkdocs", "transformers", "litellm", "plotly", "pyarrow", "optuna_dashboard", "ipykernel"):
    assert find_spec(extra) is None, f"Unexpected optional module: {extra}"
print(f"Verified core wheel {quantrl_lab.__version__} from {quantrl_lab.__file__}")
PY
