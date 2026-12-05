.PHONY: venv install test run bench lint docker clean

PYTHON ?= python3.11
VENV_DIR := .venv

ifeq ($(OS),Windows_NT)
	VENV_PY := $(VENV_DIR)/Scripts/python.exe
	VENV_PIP := $(VENV_DIR)/Scripts/pip.exe
	SET_PYTHONPATH := set PYTHONPATH=src&&
else
	VENV_PY := $(VENV_DIR)/bin/python
	VENV_PIP := $(VENV_DIR)/bin/pip
	SET_PYTHONPATH := PYTHONPATH=src
endif

venv:
	$(PYTHON) -m venv $(VENV_DIR)

install:
	$(VENV_PIP) install -r requirements.txt
	$(VENV_PIP) install --no-deps --no-build-isolation -e .

test:
	$(VENV_PY) -m pytest -q --cov=src/valuation --cov-report=term-missing

run:
	$(VENV_PY) -m valuation.cli run --all

bench:
	$(VENV_PY) scripts/bench.py

lint:
	$(VENV_PY) -m ruff check src tests scripts
	$(VENV_PY) -m mypy src

docker:
	docker build -t yubi2 .
	docker run --rm yubi2

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache artifacts/*.png artifacts/*.html artifacts/*.csv artifacts/*.json
