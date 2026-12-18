# Five-minute quickstart

Reproduce the committed Rajkot twin results without network access.

## 1. Install (≈1 min)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional: pin exact wheels from a prior freeze
# pip install -r requirements.lock
```

## 2. Offline environment

```bash
export PYTHONPATH=src
export SETU_CACHE_DIR=data/fixtures/upstream
export SETU_OFFLINE=1
export PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

`data/fixtures/upstream/` is a committed Open-Meteo snapshot. With `SETU_OFFLINE=1`
the pipeline never leaves the machine.

## 3. One command (≈3–4 min)

```bash
make reproduce
# or: python -m setu reproduce
```

That replays the committed run against `results/validation.json`, checks the
experiment registry and bibliography, and regenerates tables/figures/evidence.
Exit 0 means the quoted numbers still hold.

## 4. Glance at the outputs

- Headlines: [`results/VALIDATION.md`](../results/VALIDATION.md)
- Studies: [`results/STUDY.md`](../results/STUDY.md)
- Hypotheses: [`results/EVIDENCE.md`](../results/EVIDENCE.md)
- Figures: [`results/figures/`](../results/figures/)

For the longer development loop (tests, studies, field mode) see
[`DEVELOPMENT.md`](DEVELOPMENT.md) and the root [`README.md`](../README.md).
