.PHONY: setup lint format test smoke inputs dev late final-test demo demo-check demo-retrain pickle-globals prepare baselines train train-all spc yield-loss retest shift intervention report

CONFIG ?= configs/baseline.yaml
SEED ?= 42
SEEDS := 42 43 44
PICKLE ?= data/LSWMD.pkl.zip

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

# Lists the globals LSWMD.pkl would import, without running it. Review before prepare.
pickle-globals:
	uv run python -I scripts/pickle_globals.py $(PICKLE)

# pickle -> data/wm811k_64.npz and results/data_summary.json; exit 1 on count mismatch.
prepare:
	uv run python -m wm811k.prepare --config $(CONFIG)

baselines:
	uv run python -m wm811k.baselines --config $(CONFIG) --seed $(SEED)

train:
	uv run python -m wm811k.train --config $(CONFIG) --seed $(SEED) $(if $(WEIGHTING),--weighting $(WEIGHTING),) $(if $(EXTRA),--extra-none $(EXTRA),) $(if $(INPUT),--input $(INPUT),)

# Both imbalance settings, three seeds, plus baselines.
train-all:
	set -e; for s in $(SEEDS); do \
		$(MAKE) baselines SEED=$$s; \
		$(MAKE) train SEED=$$s WEIGHTING=none; \
		$(MAKE) train SEED=$$s WEIGHTING=inv_sqrt; \
	done

spc:
	uv run python -m wm811k.spc --config $(CONFIG)

# Fail dies per pattern, observed and over the normal wafers of the same die-count proxy.
yield-loss:
	uv run python -m wm811k.yield_loss --config $(CONFIG)

# Retest accounting on two public STDF demo files, put in data/stdf (docs/retest-yield.md).
retest:
	uv run python -m wm811k.retest_demo

# Validation-to-test drop: class mix and unseen products (needs data/predictions from make train).
shift:
	uv run python -m wm811k.shift --config $(CONFIG) --weighting none

# Product-coverage intervention: extra 'none' from unlabeled Training-lot wafers, and an
# oversampling control with the same count; plain loss, three seeds each. About 1.6 h on CPU.
intervention:
	set -e; for extra in unlabeled oversample; do \
		for s in $(SEEDS); do $(MAKE) train SEED=$$s WEIGHTING=none EXTRA=$$extra; done; \
		uv run python -m wm811k.shift --config $(CONFIG) --weighting none --extra-none $$extra; \
	done

# README results block from results/*.json; `make test` fails while it is stale.
inputs:
	set -e; for input in fail fail_radius; do \
		for s in $(SEEDS); do $(MAKE) train SEED=$$s WEIGHTING=none INPUT=$$input; done; \
		uv run python -m wm811k.shift --config $(CONFIG) --weighting none --input $$input; \
	done

# model selection on the development split (docs/model-selection.md); VARIANT=baseline by default
dev:
	set -e; for s in $(SEEDS); do \
		uv run python -m wm811k.dev --config $(CONFIG) --seed $$s --variant $(or $(VARIANT),baseline); \
	done

# drift check: frozen model trained on early Training lots, scored on Training lots from Test's range
late:
	set -e; for s in $(SEEDS); do \
		uv run python -m wm811k.dev --config $(CONFIG) --seed $$s --variant $(or $(VARIANT),augment_inv_sqrt_residual_long) --split late; \
	done

# the one Test run of the model frozen on the development split; refuses to overwrite
final-test:
	set -e; for s in $(SEEDS); do \
		uv run python -m wm811k.dev --config $(CONFIG) --seed $$s --final-test; \
	done

# demo/examples.js from the verified weights in data/checkpoints/; never trains or scores all of Test
demo:
	uv run python -m wm811k.demo --config $(CONFIG)

# the committed demo examples against the dataset and the checkpoint
demo-check:
	uv run python -m wm811k.demo --config $(CONFIG) --check

# weights for `make demo`: retrains the final model, seed 42 (over 2 h), then scores all of Test
# once to compare with the published run
demo-retrain:
	uv run python -m wm811k.demo --config $(CONFIG) --retrain

smoke:
	scripts/wheel_smoke.sh

report:
	uv run python -m wm811k.report
