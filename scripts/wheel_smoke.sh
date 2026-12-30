#!/usr/bin/env bash
# Build the wheel, install it into a fresh venv outside the checkout, and run each CLI's --help.
# Catches what the src/ pythonpath in pytest hides: modules missing from the wheel.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
uv build --wheel --out-dir "$work/dist"
uv venv "$work/env" --python 3.12 -q
py="$work/env/bin/python"
if [ "$(uname -s)" = Linux ]; then
  # CPU-only torch, as in pyproject's tool.uv.sources; the default Linux wheel pulls CUDA.
  uv pip install -q --python "$py" torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
fi
uv pip install -q --python "$py" "$work"/dist/*.whl
cd "$work"
"$py" -c "import wm811k; print('import ok:', wm811k.__file__)"
for m in prepare baselines train spc yield_loss shift report retest retest_demo demo; do
  "$py" -m "wm811k.$m" --help >/dev/null
  echo "wm811k.$m --help ok"
done
