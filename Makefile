.PHONY: help bootstrap install lock test test-fast lint format clean run run-quick run-thesis run-thesis-smoke run-full serve docker-build docker-smoke validate report ui pre-commit

PY := .venv/bin/python
PIP := .venv/bin/pip
PYTEST := .venv/bin/pytest
CONFIG ?= configs/quick_synthetic.yaml

help:
	@echo "Demand Stability Research — common targets"
	@echo ""
	@echo "  bootstrap     create .venv and install pinned deps"
	@echo "  install       install editable package + base deps"
	@echo "  lock          regenerate requirements-lock.txt"
	@echo "  test          run full pytest suite"
	@echo "  test-fast     skip slow ARIMA/ETS tests"
	@echo "  lint          run ruff (read-only) + mypy (best-effort)"
	@echo "  format        apply black + ruff --fix"
	@echo "  pre-commit    install pre-commit hooks"
	@echo ""
	@echo "  run CONFIG=<path>      run pipeline with chosen config"
	@echo "  run-quick              configs/quick_synthetic.yaml"
	@echo "  run-thesis             configs/thesis_full.yaml (recommended for thesis)"
	@echo "  run-thesis-smoke       configs/thesis_smoke.yaml (~10 min representative)"
	@echo "  run-full               configs/full_m5.yaml"
	@echo "  serve                  Flask deployment demo (serve_model.py)"
	@echo "  docker-build           build the reproducible Docker image"
	@echo "  docker-smoke           run a smoke pipeline inside the container"
	@echo "  validate               check that outputs/ has every expected artifact"
	@echo "  report                 print outputs/report.md"
	@echo "  ui                     start Flask dashboard"
	@echo "  clean                  remove generated outputs and __pycache__"

bootstrap:
	./scripts/bootstrap.sh

install:
	$(PIP) install --upgrade pip
	$(PIP) install -e .

lock:
	$(PIP) freeze --exclude-editable > requirements-lock.txt

test:
	$(PYTEST) -q --cov=src --cov-report=term --cov-fail-under=70

test-fast:
	$(PYTEST) -q --ignore=tests/test_statistical_models.py

lint:
	@$(PY) -m ruff check src tests || true
	@$(PY) -m mypy src --ignore-missing-imports || true

format:
	@$(PY) -m black src tests scripts
	@$(PY) -m ruff check --fix src tests

pre-commit:
	@$(PY) -m pre_commit install

run:
	$(PY) scripts/run_pipeline.py --config $(CONFIG)

run-quick:
	$(PY) scripts/run_pipeline.py --config configs/quick_synthetic.yaml

run-thesis:
	$(PY) scripts/run_pipeline.py --config configs/thesis_full.yaml

run-thesis-smoke:
	$(PY) scripts/run_pipeline.py --config configs/thesis_smoke.yaml

run-full:
	$(PY) scripts/run_pipeline.py --config configs/full_m5.yaml

serve:
	$(PY) scripts/serve_model.py --config configs/quick_synthetic.yaml

docker-build:
	docker build -t demand-stability .

docker-smoke:
	docker run --rm -v $(CURDIR)/outputs:/app/outputs demand-stability \
		scripts/run_pipeline.py --config configs/quick_synthetic.yaml

validate:
	$(PY) scripts/validate_outputs.py

report:
	@cat outputs/report.md

ui:
	$(PY) scripts/run_ui.py

clean:
	@find . -type d -name __pycache__ -prune -exec rm -rf {} +
	@rm -rf outputs/figures outputs/tables outputs/predictions outputs/logs outputs/report.md outputs/run_config.json outputs/dataset_summary.json outputs/best_hparams.json
