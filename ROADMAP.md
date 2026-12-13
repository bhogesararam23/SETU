# SETU Development Roadmap

## Overview

This document tracks SETU's remaining work toward a robust, reproducible, scientifically credible open-source air-quality research project. Completed items are marked; unresolved scientific and deployment limits stay open.

**Current Status:**
- The full offline suite passes with no skips; see CI for the current count.
- Field operation is in: node ingest, a durable store, a live cycle, operator
  roles, human sign-off, signed notices, a container image and runbooks.
- Studies (`setu study`) test the calibration, the classifier and the response
  settings against alternatives and across twin seeds.
- Full pipeline runs end-to-end
- Digital twin validates algorithms against known ground truth
- Calibration, attribution, forecasting, response and I/O layers all functional
- Milestones 4 (attribution), 5 (forecast), 6 (response), 7 (data pipeline),
  8 (operator console) and 10-12 complete; milestone 5's GNN task is deferred with
  its reason written down, and milestone 9's firmware is verified only as far as
  a host can verify it
- The console shows a completed validation run (queue, gate ledger, forecast
  trajectory, evidence packs, provenance) and, in field mode, the live fleet and
  dispatches with sign-off
- Documentation is comprehensive and honest about limitations, and now quotes
  the walk-forward forecast numbers rather than the in-sample ones


---

## Milestone Structure

### Milestone 0: Foundation (Current State)
- [x] Repository structure and architecture documented
- [x] All major components functional
- [x] Comprehensive test suite (313 tests)
- [x] Honest limitations documented
- [x] Validation protocol defined

### Milestone 1: Test Reliability (Complete)
**Goal:** All 313 tests passing reliably.

The earlier confidence-monotonicity, transfer-calibration and drift-detection
failures have been resolved. The full offline suite now passes, and the
reproducibility gate exercises the generated report rather than trusting a
successful pipeline exit.

#### Tasks:
- [x] Resolve `test_accuracy_rises_with_confidence` and document non-monotonic
      confidence behaviour where it remains a measured model limitation
- [x] Resolve `test_transfer_calibrates_a_node_that_was_never_co_located`
- [x] Resolve `test_a_drifting_node_diverges_over_the_window`
- [x] Run the full 313-test suite
- [x] Add CI regression and offline replay gates

### Milestone 2: Code Quality & Maintainability
**Goal:** Clean, maintainable, production-ready codebase

#### Tasks:
- [ ] Fix all deprecation warnings (NumPy timedelta, pandas API changes)
- [ ] Add type hints throughout (currently partial)
- [ ] Improve error messages and validation
- [ ] Add docstrings to all public functions
- [ ] Refactor duplicate code in calibration and attribute modules
- [ ] Add logging for operational visibility
- [ ] Improve configuration validation

### Milestone 3: Calibration Improvements
**Goal:** More robust calibration with better uncertainty quantification

#### Tasks:
- [x] Bring calibration 10th–90th interval coverage to 0.794 against 0.80 nominal; forecast conformal coverage remains 0.658–0.729 and is tracked under milestone 5
- [ ] Improve uncertainty estimation (consider conformal prediction)
- [ ] Add cross-validation for calibration models
- [ ] Improve transfer calibration robustness
- [ ] Add calibration diagnostics and health checks
- [ ] Implement periodic recalibration triggers

### Milestone 4: Attribution Enhancements
**Goal:** More accurate and interpretable source attribution

#### Tasks:
- [x] Correct source-share cross-check reporting; only secondary remains outside its published band and is disclosed rather than tuned away
- [x] Improve classifier interpretability
- [x] Add feature importance analysis
- [x] Validate against published receptor study signatures
- [x] Improve handling of mixed/background sources
- [x] Add confidence calibration for posterior probabilities

### Milestone 5: Forecast Layer Improvements
**Goal:** More accurate and actionable forecasts

#### Tasks:
- [ ] Implement proper graph neural network (when data volume supports it)
  - Deferred with the reason recorded rather than the box ticked: 40 nodes, one
    season, 1,772 hours. What a GNN buys over the per-node model is spatial
    structure learned from many nodes across many regimes, and at this size the
    upwind channel adds nothing measurable - the plume crosses a 320 m pitch in
    under three minutes, so own lags already carry the signal. Revisit at >150
    nodes and a full year of data.
- [x] Add forecast uncertainty estimation - split conformal at 0.20, per
      horizon, with coverage and mean width scored on every run
- [x] Improve handling of missing meteorological data - gaps up to three hours
      bridged and counted, longer ones left missing rather than filled with a
      wind from hours ago; warm-up and weather losses counted separately
- [x] Add forecast validation against persistence baseline - walk-forward rather
      than one split, so the number is the one a refitted deployment gets
- [x] Implement multi-step ahead forecasting - `forecast_path` chains 1 h
      predictions into an hourly trajectory for peak timing; the direct horizon
      models stay the answer for "will it breach at 6 h"
- [x] Add forecast diagnostics - per-fold decay curve, bias, and the count of
      nodes that beat persistence, because a pooled mean of zero cannot tell a
      uniformly marginal grid from a split one

### Milestone 6: Response Engine Enhancements
**Goal:** More effective and measurable interventions

#### Tasks:
- [x] Fix equal-cost comparison for long-lived levers - a pass is no longer
      awarded at an hour that already has one, and `passes_used`/`saturated`
      make the ~20 h suppressant read as a saturated lever rather than a tie
- [x] Improve action scheduling and prioritization - priority is excess over the
      action level times the lever's effect times the posterior; `dispatch_plan`
      defers the lowest-priority rows under a crew capacity with a reason and a
      retry hour
- [x] Add intervention effect measurement framework - before/after with an
      untreated-node control, refused when the cadence cannot resolve the
      lever's window, null on a twin with no intervention dynamics
- [x] Implement adaptive dosing based on measured decay - `DosingController`
      moves each lever's interval within 0.5x-2x of its published decay
- [x] Add response validation and testing - including the tests that assert no
      gain where none should exist (chronic dust, saturated suppressant)
- [x] Improve suppression reason tracking - gate number from the ordered chain,
      plus the time the gate could next change its answer

### Milestone 7: Data Pipeline & I/O Improvements
**Goal:** More robust and maintainable data pipeline

#### Tasks:
- [x] Complete CPCB adapter (currently unreachable) - parsing, provenance and
      window behaviour are now tested against the published CSV layout, so the
      adapter is finished as far as the network allows. The host is still
      unreachable from this environment and that stays reported, not fixed
- [x] Add data quality checks and validation - coverage against the claimed
      span, largest gap, duplicates, physical ranges, frozen-channel runs
- [x] Improve cache management and expiration - `setu cache` with `--list`,
      `--prune-age-days` and `--prune-bytes`, oldest-first and never keeping a
      stale entry at the expense of a fresh one
- [x] Add data provenance tracking - a fingerprint over the six required
      channels, plus per-response staleness, in every run's provenance block
- [x] Implement offline mode improvements - offline runs mark stale cache
      responses instead of serving them silently, and say so in the report
- [x] Add data source reachability monitoring - `setu sources` probes every
      upstream with status and latency, and refuses to pretend in offline mode

### Milestone 8: Dashboard & API Improvements
**Goal:** An operator interface that can be read against the report

#### What it had to fix

The API served the display sample, so the queue was in arrival order, the ledger
was a bar chart of reason strings with no gate behind it, the forecast had no
trajectory, and a missing run and a corrupt one both arrived as a dict-shaped
shrug. The console could not answer "which gate is costing me the trigger" or
"when could this pass" from what it was given.

#### Tasks:
- [x] Fix dashboard display issues - rebuilt as six sections. The queue is the
      ranked head with priority, trigger interval, owner and sign-off; the gate
      ledger is grouped by stage with the clock that clears each reason; the
      forecast is a trajectory with every fold drawn behind the pooled line;
      evidence opens the pack a row references; data is the provenance, gaps and
      cache. Loading, empty, stale, unavailable and rejected-request states each
      have a rendering rather than a stack trace
- [x] ~~Add real-time monitoring capabilities~~ - not done, and deliberately:
      there is no live feed to monitor until hardware exists. What landed instead
      is the honest substitute - `/api/run` dates the payload, reports its age,
      and the console marks a run stale past seven days
- [x] Improve evidence pack generation and display - packs follow the head of the
      queue, so every row in the default view has one, and `/api/evidence` lists
      what exists instead of the console guessing
- [x] Add API documentation - typed response schemas for every endpoint, tags,
      summaries, and generated `/docs`; null means "not measured" throughout
- [x] Implement proper error handling in API - `results_missing` 503,
      `results_corrupt` 500, `invalid_request` 422, `evidence_not_found` 404,
      each with a `code` and a `hint`, plus strict same-origin CSP and no-store
- [ ] Add authentication and authorization (for production) - deferred with its
      reason recorded in `docs/LIMITATIONS.md`: the service is loopback-only,
      read-only, holds no personal data and has no mutation endpoint. Exposing it
      needs a reverse proxy that authenticates the desk reading it, and that is a
      deployment decision rather than a prototype one

### Milestone 9: Firmware Readiness
**Goal:** Firmware that is ready for a first bench bring-up, with everything that
can be verified without hardware verified.

#### Tasks:
- [x] Complete sensor integration (SPS30, PMS5003, BME280, anemometer) - the
      Modbus wind read, the PMS5003 frame parser and the SPS30/BME280 calls are
      written. The pure parts are compiled and tested on a host; the Arduino layer
      is not built for the board
- [x] Fix `client.setInsecure()` - the node verifies the server against a
      configured root certificate (`secrets.h`); no insecure path remains
- [x] Implement `readBme()` and `readWind()` - real reads, with a Modbus CRC and
      a parser that rejects a plausible wrong wind instead of reporting it
- [x] Add a firmware testing framework - `firmware/test/test_node_logic.cpp`
      compiled with `-Werror` in the Python suite, whose rendered frames are then
      validated by the server's own schema, so the wire contract fails in CI
      rather than in the street
- [ ] Implement OTA update capability - deliberately not started: it needs signed
      images and a rollback partition, and a half-built OTA path is a larger risk
      than none. Written down in `firmware/README.md`
- [x] Add firmware monitoring and health checks - a health byte, a hardware
      watchdog, sequence numbers that make a dropout a visible gap, battery and
      tamper bits, all surfaced in the Field tab

### Milestone 10: CI/CD & DevOps
**Goal:** Automated testing and validation on every change.

#### Tasks:
- [x] Create GitHub Actions CI workflow
- [x] Add automated testing on pull requests and milestone branch pushes
- [x] Implement regression gates and exact-count offline replay
- [x] Add code coverage tracking - reported on every run and uploaded as XML
- [ ] Implement automated documentation builds - the docs are Markdown read on
      GitHub; a built site would add a moving part without a reader asking for it
- [x] Add release automation - a `v*` tag runs the tests and the replay gate,
      checks the tag against the package version, and publishes the container
      image
- [x] Build the container image in CI and probe it

### Milestone 11: Documentation Improvements
**Goal:** Comprehensive, accurate, and accessible documentation.

#### Tasks:
- [x] Update README with current validation results and limitations
- [x] Improve ARCHITECTURE.md with implementation details - the field layer, why a
      cycle is stateless, why a node can be provisional, trust boundaries
- [x] Update VALIDATION_PROTOCOL.md with the regenerated results and reproducibility policy
- [x] Add developer guide - `docs/DEVELOPMENT.md`
- [x] Add user guide - `docs/DEPLOYMENT.md` (install, provision, configure) and
      `docs/OPERATIONS.md` (symptom, check, fix; when to distrust the output)
- [x] Publish typed API schemas and generated OpenAPI documentation
- [x] Update LIMITATIONS.md to distinguish calibration coverage from forecast-band coverage
- [x] Keep a changelog and one version across package, API and changelog

### Milestone 12: Reproducibility & Validation
**Goal:** Fully reproducible results with strong validation

#### Tasks:
- [x] Add reproducibility checks - `setu verify` re-runs the pipeline from the
      committed snapshot and compares the fresh payload against
      `results/validation.json` field by field: fingerprint and counts exact,
      measured quantities inside a stated tolerance, a field the payload
      predates reported as skipped rather than passed. The CI replay job now
      runs this instead of a bare `setu run`, which only proved nothing crashed
- [x] Implement a field-by-field result comparison framework in `setu.reproduce`, with exact fingerprints/counts and explicit per-metric tolerances
- [x] Add comparison with published literature - the calibration is scored
      against the US EPA PM2.5 sensor performance targets, the classifier against
      the fixed coarse/fine rule the state of the art uses, and effect sizes stay
      cited inline in `configs/action_table.yaml`. Forecast skill is still not
      compared band by band to the papers it quotes
- [x] Implement cross-validation framework - forward-chaining folds per node,
      four methods on the same blocks, bootstrap intervals over nodes
      (`setu.study.calibration_cv`)
- [x] Add sensitivity analysis - action level, posterior floor, persistence,
      dwell, the uncertainty gate and every lever half-life
      (`setu.study.sensitivity`)
- [x] Add ablations and seed robustness - classifier inputs removed one group at
      a time against the majority class and the fixed rule, and the whole pipeline
      rerun across twin seeds (`attribution_ablation`, `robustness`); the latter
      found and fixed a crash on a draw with no open burning
- [x] Document reproducibility procedures - `docs/VALIDATION_PROTOCOL.md` §5
      states the command, what is compared, and what the current run produces

---

## Implementation Priority

### Done
- Test reliability, and a CI workflow with coverage, a container build and releases
- Calibration, attribution, forecast, response and data-pipeline milestones
- The operator console, its typed API, authentication and human sign-off
- Field operation: ingest, durable store, live cycle, notices, deployment and
  operations guides
- Cross-validation, ablations, sensitivity and seed robustness

### Next
0. Open research issues: coarse inlet losses (#18), more real datasets (#19), fleet fault injection (#20), remaining unverified citations (#21), and the classifier naming sources on a null twin (#13)
1. A 60-90 day co-location of one node against a CPCB CAAQMS: nothing else in
   this list is worth more, and it needs the hardware this repository cannot build
2. Measure the attribution model's sim-to-real gap on that campaign's data
3. Build the firmware sketch for the board and run the bring-up in
   `firmware/README.md`
4. OTA updates with signed images, once a node has run for a week unattended
5. A GNN forecast, when there are more than 150 nodes and a full year

---

## Commit Guidelines

Each commit should:
- Address exactly one issue or feature
- Include tests for new functionality
- Update documentation as needed
- Maintain backward compatibility where possible
- Include meaningful commit message with context

## Testing Strategy

- All commits must pass the full test suite (313 collected)
- New features must include tests
- Bug fixes must include regression tests
- Performance improvements must maintain accuracy

## Quality Gates

Before accepting a commit:
1. All tests pass
2. No new warnings introduced
3. Code coverage maintained or improved
4. Documentation updated
5. No breaking changes without deprecation period

---

## Progress Tracking

| Milestone | State |
| --- | --- |
| 0 Foundation | done |
| 1 Test reliability | done - the suite is green; the three named failures were fixed before this pass |
| 2 Code quality | partial - deprecations and types are addressed where the code was touched, not swept |
| 3 Calibration | partial - conformal intervals, recalibration triggers and drift monitoring landed; cross-validation of the calibration fit did not |
| 4 Attribution | done |
| 5 Forecast | done, except the GNN task, deferred with its reason recorded |
| 6 Response | done |
| 7 Data pipeline | done, except CPCB reachability, which is a network fact rather than a code gap |
| 8 Operator console | done, including authentication and roles (landed with the field layer) |
| 9 Firmware | logic done and tested on a host; the sketch is unbuilt; OTA not started |
| 10 CI/CD | done, except a documentation build, which was judged not worth a moving part |
| 11 Documentation | done |
| 12 Reproducibility | done - replay gate, cross-validation, ablations, sensitivity, seed robustness |
| Field operation | done - ingest, store, live cycle, sign-off, notices, deployment; untested against a real node |

## Next Steps

What is left cannot be done inside this repository. The service is runnable and
its path from a node frame to a signed-off dispatch is tested end to end, but
nothing has been fed by a real node, and every absolute concentration it
reports is provisional until a co-located reference exists. The shortest route
from here to a number that means something is one node, one reference monitor,
sixty days, and `docs/DEPLOYMENT.md` section 6.
