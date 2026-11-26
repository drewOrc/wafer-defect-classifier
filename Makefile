.PHONY: setup lint format test pickle-globals prepare baselines train train-all spc

CONFIG ?= configs/baseline.yaml
SEED ?= 42
SEEDS := 42 43 44

setup:
	uv sync --locked

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run python scripts/check_em_dash.py

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

# Lists the globals LSWMD.pkl would import, without running it (AC1). Review before prepare.
pickle-globals:
	uv run python -I scripts/pickle_globals.py data/LSWMD.pkl

# AC0: pickle -> data/wm811k_64.npz and results/data_summary.json; exit 1 on count mismatch.
prepare:
	uv run python -m wm811k.prepare --config $(CONFIG)

baselines:
	uv run python -m wm811k.baselines --config $(CONFIG) --seed $(SEED)

train:
	uv run python -m wm811k.train --config $(CONFIG) --seed $(SEED) $(if $(WEIGHTING),--weighting $(WEIGHTING),)

# AC2 and AC4: both imbalance settings, three seeds, plus baselines.
train-all:
	set -e; for s in $(SEEDS); do \
		$(MAKE) baselines SEED=$$s; \
		$(MAKE) train SEED=$$s WEIGHTING=none; \
		$(MAKE) train SEED=$$s WEIGHTING=inv_sqrt; \
	done

spc:
	uv run python -m wm811k.spc --config $(CONFIG)
