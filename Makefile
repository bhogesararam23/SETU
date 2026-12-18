# Offline reproduction of the committed results.
# Requires: Python 3.10+, deps from requirements.txt, committed fixtures.

PYTHON ?= python3
export PYTHONPATH := src
export SETU_CACHE_DIR ?= data/fixtures/upstream
export SETU_OFFLINE ?= 1
export PYTHONHASHSEED ?= 0
export OPENBLAS_NUM_THREADS ?= 1
export OMP_NUM_THREADS ?= 1
export MKL_NUM_THREADS ?= 1

.PHONY: reproduce verify test figures lock

reproduce:
	$(PYTHON) -m setu reproduce

verify:
	$(PYTHON) -m setu verify --days 92

test:
	$(PYTHON) -m pytest

figures:
	$(PYTHON) -m setu figures

# Refresh the lockfile after `pip install -r requirements.txt` in a clean venv.
# Prefer a clean venv so system packages are not mixed into the pin list.
lock:
	$(PYTHON) -m pip freeze > requirements.lock
