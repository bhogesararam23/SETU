# Development

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest-cov
export PYTHONPATH=src
export SETU_CACHE_DIR=data/fixtures/upstream SETU_OFFLINE=1   # what CI does
```

The last two lines matter. They point every run at the committed snapshot of
real Open-Meteo responses and forbid egress, so the suite and the replay gate see
the same bytes on every machine. Without them a handful of tests that assert the
run was offline will fail, which is a signal about your shell and not the code.

A five-minute offline path that only checks the committed results is in
[`QUICKSTART.md`](QUICKSTART.md): `make reproduce` (or `python -m setu reproduce`).

## Test

```bash
python -m pytest                       # about 6 minutes; the whole suite
python -m pytest tests/test_field_*.py # the field layer, seconds
python -m setu verify --days 92        # replay the committed run and compare numbers
make reproduce                         # verify + experiments + references + figures
```

A C++ compiler (`g++`) is used by `tests/test_firmware_logic.py` to build the
firmware's logic header; the test skips where none exists.

## Where things are

| You want to change | Look in | Prove it with |
| --- | --- | --- |
| What a node may send | `field/schema.py` | `test_field_schema.py`, `test_firmware_logic.py` |
| How frames become hours | `field/aggregate.py` | `test_field_aggregate.py` |
| The live cycle | `field/cycle.py` | `test_field_cycle.py`, `test_field_e2e.py` |
| An API route | `api/field.py` (live), `api/server.py` (run console) | `test_field_api.py`, `test_api.py` |
| A lever, gate or citation | `configs/action_table.yaml` | `test_engine.py`, then `setu study --only sensitivity` |
| A source signature | `configs/signatures.yaml` | `test_attribute.py`, `test_twin.py` |
| The twin's physics | `twin.py` | `test_twin.py`; expect `setu verify` to move |

## Rules this repository holds itself to

- **Say what a number is.** A figure from the twin is a statement about the
  algorithm. Never quote one as a measurement; `docs/LIMITATIONS.md` is where the
  caveat lives, and it is written first.
- **A missing value is never replaced by a plausible one.** Not forward-filled, not
  zero-filled, not interpolated across a gap. `null` on the wire means "not
  measured".
- **A gate that refuses logs why.** Suppression is a result.
- **Numbers that moved are explained.** If `setu verify` fails after your change,
  either you broke something or the committed run is stale; regenerate with
  `python -m setu run --threshold 15` and say in the commit message why the
  numbers moved.
- **Tests assert behaviour that could be wrong.** A test that cannot fail is
  deleted, not kept for the count.
- **One purpose per commit,** with the tests and docs that belong to it.

## Adding things

**A city.** Copy `configs/rajkot.yaml`, change the site, the lattice and the
timezone, and run `python -m setu --site <name> check`. The source signatures are
Delhi-NCR receptor ranges; a city with a different source mix needs its own
`signatures.yaml` and a fresh look at `docs/LIMITATIONS.md` section 3.

**A lever.** Add it to `configs/action_table.yaml` with a cited `effect_pct` and
`half_life_min` (or `null` where nothing is measured), an `owner`, and a policy
line. The engine refuses a policy that names a lever that does not exist.

**A node field.** Change the firmware header, the schema and the store together,
then the host test will tell you if the two ends disagree. Bump `SCHEMA` in
`field/schema.py` if old nodes would be misread.

**An experiment.** Write `experiments/X###-*.yaml`, commit it alone, then run the study it names and commit the results, then flip the record to `measured` with outcomes. `python -m setu figures` regenerates `results/EVIDENCE.md` and the tables and figures; a test fails if they are stale. See `experiments/README.md`.

**A study.** Add a module under `src/setu/study/` that returns a JSON-able dict,
register it in `study/runner.py`, and give it a test on a small slice.

## Release

Bump `version` in `pyproject.toml`, `__version__`, and `CITATION.cff`, add the
entry to `CHANGELOG.md` (a test checks they agree), merge, then tag `vX.Y.Z`.
Refresh `requirements.lock` from a clean install of `requirements.txt` when the
declared pins move. The release workflow re-runs the tests and the replay gate
before it publishes the image.
