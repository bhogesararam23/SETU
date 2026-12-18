# SETU

**S**ource-attributed, **E**vidence-graded **T**rigger for **U**rban air.
*setu* — Sanskrit सेतु, a bridge.

A prototype decision layer for urban air quality: it takes a hyperlocal sensor
grid, works out **which source** is causing a breach at **which street**, and
doses the municipality's existing levers to the measured decay curve of each one.

An open-source research project on urban air quality, anchored on Rajkot, Gujarat. SETU explores how source attribution, uncertainty-aware calibration, and measured intervention effects can support more local air-quality decisions.

> India does not have an air-data problem. It has an air-decision problem.

---

## The gap this targets

Three facts that do not currently fit together:

1. **Coverage.** India ran fewer than 600 continuous air-quality stations for
   ~1.44 billion people in 2024. The World Bank counts roughly one monitor per
   0.3 million people in high-income countries. 28 of the 130 NCAP cities have no
   continuous station at all.
2. **Aggregation.** A city AQI is one number. ARAI's receptor study measured
   winter PM2.5 across 20 Delhi-NCR sites at a mean of 168 ± 45 µg/m³ with a
   range of 92–254 — a **2.8× spread reported as a single value**.
3. **Response.** The Graded Response Action Plan is the only statutory mechanism
   that turns a reading into an action, it is legally confined to the NCR, and it
   triggers on the city average. Its measured effect has been characterised as
   *"limited and meteorology-dependent"*. The other 129 NCAP cities have nothing
   equivalent.

So action is triggered late, applied uniformly to every street and every resident,
and never evaluated.

## What SETU does

```
   real background                     per-node, per hour
   ┌──────────────┐   ┌───────────┐   ┌──────────────────────────────┐
   │ CAMS PM2.5,  │   │ 40-node   │   │ 1  hygroscopic correction    │
   │ PM10, CO,    ├──►│ lattice   ├──►│ 2  calibration to a reference│
   │ NO2, O3, dust│   │ @ 320 m   │   │ 3  drift quarantine (CUSUM)  │
   │ + IFS wind,  │   │ SPS30 +   │   └──────────────────────────────┘
   │ RH, T        │   │ PMS5003   │        ┌─────────────────────────┐
   └──────────────┘   └───────────┘        │ source posterior + σ    │
        ▲                                  │ road dust / construction│
        │                                  │ burning / secondary     │
   ┌────┴─────────┐   ┌────────────────┐   └────────────┬────────────┘
   │ re-measure   │   │ graded local   │                ▼
   │ the treated  │◄──│ response:      │   ┌─────────────────────────┐
   │ stretch at   │   │ dispatch +     │   │ wind-aware graph        │
   │ 45 min       │   │ owner + σ      │◄──│ nowcast, 1/3/6 h        │
   └──────────────┘   └────────────────┘   └─────────────────────────┘
        ▲                      │                    ▲
        └──────────────────────┴────────────────────┘
              every intervention is an experiment
```

Three layers, each independently testable:

- **Perceive** — a node built around the fraction nobody else measures. The
  SPS30 reports four mass channels (PM1/2.5/4/10), so coarse PM₂.₅–₁₀ — the
  road-dust channel — is *measured*, not inferred. Most low-cost units and every
  consumer app report only PM2.5 and are structurally blind to it.
- **Attribute** — calibration that carries an uncertainty a municipal officer can
  act on and defend, then a learned source classifier over size fractions, gases
  and wind. The claim is narrow. The closest published use of the same channel
  (Kaur, Mangin & Kelly, *AMT* 19:1077, 2026) thresholds the sensor-reported
  coarse-to-submicron ratio and humidity to find dust-dominated periods and
  correct PM2.5 underestimation; it does not attribute sources. What this adds is
  a source posterior with an abstention gate that feeds a response decision.
  `docs/LITERATURE.md` lays out the prior work and what each paper does and does
  not show.
- **Act** — a graded local response table keyed to source, not to a city average,
  with each lever re-applied on a fraction of its **measured** half-life.

## The result that makes triggering worth building at all

Every lever has a published decay constant, and they are brutal:

| Lever | Measured effect | How long it lasts | Source |
| --- | --- | --- | --- |
| Water sprinkling, major arterial (Baoding, China) | 37–53% road-environment PM (TRAKER method) | effective control **~62 min**, gone by 72 | Zhang et al., *J. Environ. Sci.* 124:735, 2023, doi:10.1016/j.jes.2021.12.005 |
| Sweeping + washing | up to 24.4% of ambient PM10 (sweeping alone: effect lasted no more than 2–3 h) | 2–3 h | Chou et al., *Int. J. Environ. Pollut.* 31:431, 2007, doi:10.1504/ijep.2007.016507 |
| CaCl₂ at 30 g/m² | 97.6% PM10 emission-factor reduction (Pimpri-Chinchwad) | the paper also samples at 24 h | Shaikh et al., *J. Air Pollut. Health* 8(4), 2023, doi:10.18502/japh.v8i4.14542 |

A field campaign across 259 locations in 32 Indian cities found silt loads that differ
by road type and region by more than an order of magnitude (Katiyar et al., *Sci. Total
Environ.* 912:169232, 2024) — a spread no city average can see. So the product is not
"sprinkle more". It is dose to the decay curve, which is only possible if you
know which street, which source, and when.

## Validation

`python -m setu run` produces `results/VALIDATION.md`. Current headline, 40 nodes
over 1,772 hours of real Rajkot background:| | Raw sensor | Calibrated |
| --- | --- | --- |
| PM2.5 MAE | 10.41 µg/m³ | **3.21 µg/m³** (−69.1%) |
| PM2.5 R² | −1.06 | **0.59** |
| Bias | +8.13 | **−2.02** |
| Threshold accuracy @ 15 µg/m³ | 0.75 | **0.92** |

- **Transfer** — 38 nodes calibrated by pair-based transfer without ever seeing a
  reference: MAE 10.46 → 3.36 µg/m³, overlap R² 0.971. Scored by donor distance
  rather than averaged over it: MAE 1.41 within one lattice pitch, 3.48 beyond
  3.5 pitches (mean 1.8 km, out to 2.5 km), Pearson r between distance and error
  **+0.248**. Transfer is not co-location in disguise, and that is the number
  which would have shown it if it were.
- **Attribution** — 0.597 accuracy on 15,451 node-hours against 0.200 chance;
  0.837 above a 0.60 posterior, on 66.7% of hours. The model declines to name a
  source on 53.3% of hours rather than guessing, and 84.3% of the hours the twin
  labelled background or mixed stay unnamed — the reject class is what keeps the
  other numbers from being confabulation. That holds for the twin's own background;
  on a twin with nothing injected the model names a source on 51% of hours
  (`results/STUDY.md` section 5), so abstention here is not detection of absence. Coefficient signs are scored against
  every published direction the grid can test, and 15 of 25 agree; the 10 that
  do not are in the report rather than tuned away.
- **Forecast** — pooled skill against persistence is −0.028 / −0.092 / −0.016 at 1/3/6 h. The model loses to persistence across the full evaluation window; only the nearest walk-forward fold is positive. See `results/VALIDATION.md` for the decay curve and under-nominal forecast interval coverage.
- **Response** — over the full 40-node grid: 8,060 dispatches, 62,820 suppressed,
  every one carrying a logged gate reason. That is 2.7 dispatches per zone per
  day, and the suppression ledger's gate-by-gate costs are in the report rather
  than smoothed over. The figure used to read 739/3,299, which was wrong: a
  display cap was silently stopping the engine after about three nodes.

**Studies.** `python -m setu study` (output in [`results/STUDY.md`](results/STUDY.md);
each study is a registered experiment in [`experiments/`](experiments/), with its
hypotheses, what would falsify them, and the outcome, including the failures, in
[`results/EVIDENCE.md`](results/EVIDENCE.md)) tests the claims above against
alternatives, over nodes, seeds and settings rather than hours. In short:

- On the twin, forward-in-time calibration beats a humidity-only or linear
  correction, removing the size-fraction channels costs the classifier about seven
  accuracy points and the gases about thirty-five, and it beats the fixed
  coarse/fine rule and the majority class by a wide margin. Time-of-day inputs
  *hurt* out of sample.
- **Those numbers are optimistic.** On a Mie-scattering optical counter (open-source
  physics, assumptions stated) calibration errors are 2 to 4 times larger and a
  classifier trained on the base twin falls from 0.91 to 0.59 accuracy. On five real
  SPS30 units from a public dataset the raw error is 9 to 92 ug/m3 and no calibrated
  unit meets the EPA targets (calibration layer only; whether the units were
  co-located with the reference is not stated).
- Losing most of the coarse reading to an assumed inlet cut-off barely moves the
  pipeline (calibration within 10%, classifier loss at most about five points); the
  curve is an assumption, not a measurement.
- **A negative control fails.** On a twin with nothing injected the classifier names
  a source on 51% of hours and the engine issues 172 coarse-source dispatches, so its
  abstention is not detection of absence (issue #13).
- The response result is a property of the action level (silent from 25 ug/m3 up)
  and, less so, of dwell and posterior floor; across five twin seeds forecast skill
  is positive at 1 h and 6 h but not at 3 h in every seed. Ten-seed bootstrap
  intervals and held-out untuned-twin rates are in `results/STUDY.md` §12 and
  `results/tables/multi_seed.csv` (X012).

### Figures from the studies

![Calibration and attribution contrasts](results/figures/contrasts.svg)

![Misspecification sweep](results/figures/misspecification.svg)

![Sensitivity of response counts](results/figures/sensitivity.svg)

![Forecast skill by seed](results/figures/forecast_skill_by_seed.svg)

![Real SPS30 MAE vs reference](results/figures/real_sps30_mae.svg)

Same caveat as everything here: results about the algorithm on simulated and
borrowed data, not about Rajkot.

**Read [docs/LIMITATIONS.md](docs/LIMITATIONS.md) before quoting any of them.**
In short: no hardware exists, so the sensors are a digital twin over real
background; CPCB was unreachable, so the reference is CAMS at ~10 km rather than
a β-gauge; the source-share cross-check fails for one source for a stated
reason; and triggering earns **nothing** on a long-lived lever or a chronic
source, which is reported in the same table as the case where it does.

## Running it

No API keys, no accounts, no paid services. For a five-minute offline path see
[`docs/QUICKSTART.md`](docs/QUICKSTART.md).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src    # or pip install -e .
                         # Windows cmd: set PYTHONPATH=src

pytest                       # full offline test suite
python -m setu check         # fast end-to-end run, headline numbers to stdout
python -m setu run           # full run, writes results/VALIDATION.md + .json
python -m setu verify        # replay the committed run and compare every quoted number
make reproduce               # verify + experiments + references + figures (offline)
python -m setu serve         # operator console on http://127.0.0.1:8090
python -m setu probe-upstream  # which data sources are reachable from here
python -m setu bom           # lever table, gates, and the do-not-build list
python -m setu study         # cross-validation, ablations, sensitivity, seed robustness
```

To reproduce `results/` exactly as committed - no network, no keys, same numbers
the README quotes:

```bash
SETU_CACHE_DIR=data/fixtures/upstream SETU_OFFLINE=1 \
  python -m setu run --threshold 15
# or one shot:
make reproduce
```

`--threshold 15` matters. It is the WHO 2021 24-hour guideline, and it is what
the headline dispatch counts were produced at. Left out, the run defaults to the
Indian NAAQS 24-hour limit of 60 µg/m³ - which Rajkot's monsoon and post-monsoon
window never reaches, so the response layer correctly does nothing at all. That
is a real finding about a clean season, and it is reported as such.

`data/fixtures/upstream/` is a committed snapshot of the real Open-Meteo
responses used by the reproducible validation run. It allows the full pipeline
to be re-run without credentials or network access.

`python -m setu verify` runs the same replay and then *checks* it: the fresh
payload is compared field by field with `results/validation.json` - input
fingerprint, window, counts and gate totals exactly, measured quantities within
a stated tolerance - and exits non-zero if a quoted number moved. That is the
job the CI replay runs, so "the results reproduce" is enforced rather than
remembered.

## Running it for real

Everything above replays a simulation. The same code also runs as a service that
takes frames from physical nodes, turns them into dispatches, and records the
human decision on each. [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) is the full
walk-through; the short version:

```bash
export SETU_DEVICE_SECRET=$(openssl rand -hex 32)
python -m setu token create --name you --role admin     # shown once; stored hashed
python -m setu provision-node rajkot-07                 # the token to flash into that node
python -m setu serve --live --host 127.0.0.1            # ingest + cycle + console + sign-off
python -m setu doctor                                   # is this fit to leave running?
```

No hardware yet? `python -m setu seed` fills a scratch store with simulated nodes
speaking the real wire format, and `python -m setu cycle --at <instant>` runs the
live path over it, so a new install can be exercised end to end.

What a deployment does and does not give you, stated plainly:

- Nodes post `setu.node.v1` frames to `/api/v1/ingest` with a per-node token.
  Malformed frames are refused by code; suspect ones (dead bench, tamper, PM2.5
  above PM10) are kept, flagged and excluded from averages.
- Every cycle (default 15 min) aggregates to site-clock hours, calibrates,
  attributes, replays the response engine and stores dispatches under stable ids.
  A node with no co-located reference is **provisional**: humidity-corrected,
  harmonised to its peers, with a wide interval, and labelled so on each dispatch.
  Supplying a reference series (`docs/DEPLOYMENT.md` section 6) is what changes that.
- Officers approve, reject or complete a dispatch in the console's Field tab or
  over the API. Roles are viewer, dispatcher, admin; every decision is in an audit
  trail. Optional signed webhook notices retry with backoff.
- The service refuses to listen on a routable address with no operator tokens.
- The attribution model is trained on the twin. How well it transfers to real
  aerosol is the first thing a field campaign has to measure; see
  [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## The operator console

`python -m setu serve` starts a read-only console and JSON API on
`http://127.0.0.1:8090`; the generated API reference is at `/docs`. It reads a
completed run, so `python -m setu run` has to have happened first - and the header
says how old that run is, because there is no live feed behind this.

Six sections, each a view over the same `results/validation.json`, plus a Field
tab (live fleet, live dispatches, sign-off) when the service runs in field mode:

| Section | What it answers |
| --- | --- |
| Overview | What, where, which source, what was done - the top of the queue, plus the lattice and the validation rows that failed |
| Queue | Dispatches ordered by expected effect, with owner, priority, trigger interval, recheck time and sign-off; filterable by desk and lever |
| Gates | What the suppression chain refused, grouped by gate, with the clock that clears each reason (one window, or the dwell expiry) |
| Forecast | Skill against persistence by horizon with every walk-forward fold drawn behind it, interval coverage against nominal, and the node-hours the fit could not use |
| Evidence | The JSON record behind a dispatch: posterior, coarse fraction, lever citation, trigger interval |
| Data | The window that was read, its gaps and duplicates, the cache, the upstreams, and what this run cannot support |

The console never recomputes a metric: ordering, grouping and filtering happen in
the browser, skill and counts do not. The validation views mutate nothing, and no
endpoint sends a crew anywhere: the only write in the whole service is a recorded
human decision on a dispatch (field mode). Failures are
rendered rather than swallowed: a missing run, a corrupt payload, an unreachable
service and a query the API rejects each get their own message and a retry that
reloads only the affected panel.

Without operator tokens it is a loopback-only research console. With them
(`setu token create`) every `/api/*` route needs a bearer token, and the service
will bind a routable address.

## What is real and what is not

| | Real | Simulated |
| --- | --- | --- |
| Hourly PM2.5, PM10, CO, NO₂, O₃, SO₂, mineral dust, AOD | ✅ CAMS global ensemble via Open-Meteo, 92 days back | — |
| Temperature, RH, 10 m wind vector, PBL height | ✅ IFS via Open-Meteo | — |
| India NAAQS, WHO 2021 guidelines, CPCB AQI breakpoints | ✅ notified values | — |
| Lever effect sizes and half-lives | ✅ published, cited inline in `configs/action_table.yaml` | — |
| Sensor readings, size channels, drift, dead benches | — | ✅ digital twin, `src/setu/twin.py`, and a Mie-scattering optical counter, `src/setu/hardware/` |
| SPS30 mass, RH and temperature against a reference monitor | ✅ five real units, Turin 2022 (public dataset, calibration layer only; `results/STUDY.md` §8) | — |
| The 40-node lattice | — | ✅ synthetic, centred on the city |
| CPCB reference observations | adapter written | ❌ endpoint unreachable from the dev network |
| Hardware | BOM priced; firmware logic compiled and tested on a host | ❌ never built or flashed |
| Node frames to the service | wire format, ingest, store, cycle and sign-off, tested end to end | ✅ fed by a simulated fleet speaking the real format |

Everything simulated is marked `provenance: digital-twin` in the payloads.

## Layout

```
configs/       per-city files: site, source signatures, action table  ← citations live here
src/setu/
  io/          keyless fetchers + auditable HTTP cache
  grid.py      node placement, wind-aware directed graph
  twin.py      digital twin over the real background
  calibrate/   hygroscopic correction, regression, transfer, CUSUM quarantine
  attribute/   size-fraction source posterior with carried uncertainty
  forecast/    graph nowcast and 1/3/6 h horizon
  respond/     graded local response engine, dose schedule, effect scoring
  metrics.py   error + threshold-classification statistics
  pipeline.py  end-to-end orchestration
  report.py    VALIDATION.md / validation.json / evidence packs
  cli.py       argparse entry point
  api/         FastAPI operator service (+ field.py: ingest, fleet, sign-off)
  field/       what a deployment adds: frame schema, SQLite store, auth, hourly
               aggregation, the live cycle, notices, simulated fleet, doctor
  study/       cross-validation, ablations, sensitivity, seed robustness
dashboard/     operator console, no build step
deploy/        compose file, Caddyfile, systemd unit, env template
firmware/      ESP32-S3 node: tested logic header + Arduino sketch (not yet built)
tests/         offline test suite; CI uses the committed Open-Meteo snapshot
docs/          architecture, deployment, operations, data sources, validation
               protocol, limitations
results/       generated output, committed so the repo is readable without running it
data/fixtures/ committed snapshot of the real upstream responses (see its README)
```

GitHub Actions CI runs the offline test suite, regression gates, and a full
replay against the committed Open-Meteo snapshot. The unit-test job sets
`SETU_CACHE_DIR=data/fixtures/upstream` and `SETU_OFFLINE=1` so the suite does
not depend on live upstream responses. See `.github/workflows/ci.yml` and
`docs/VALIDATION_PROTOCOL.md` for the validation protocol and current evidence.

## Design decisions worth arguing about

Recorded with their reasoning in `docs/ARCHITECTURE.md`. The short version:

- **Refuse to act on secondary aerosol.** It is the single largest winter source
  in the Delhi receptor studies and, by a government source-apportionment report quoted
  in the design notes, most of it arrives from beyond 30 km (the exact share could not be
  verified and nothing depends on it). A system
  that dispatches a sweeper against advection spends the budget and forfeits the
  credibility, so `secondary` maps to an empty action list on purpose.
- **A do-not-build list next to the policy.** Smog towers (CAQM and NEERI advised
  the NGT they are ineffective; IIT Bombay withdrew from the Delhi pilot),
  blanket odd-even (measured to have cut nothing), default tree belts (can raise
  street-canyon PM by trapping).
- **Every suppressed trigger is logged.** A dispatcher who gets the same alert
  forty times in a night stops reading it.
- **Human sign-off on every notice.** The system produces an evidence pack with σ
  attached; it never produces a penalty.
- **Gradient-boosted trees, not a GNN**, despite the design arguing for a graph
  model — because ~58k node-hours is the wrong dataset size for that
  architecture, and saying so beats quietly overfitting something impressive.

## Maintainers and contributors

- **Ram Bhogesara** — project maintainer
- **Bhavik Pandit** — project contributor

SETU is developed as an open-source research project based in Gujarat, India.

## License

MIT.
