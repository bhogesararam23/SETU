# Changelog

Notable changes, newest first. The version in `pyproject.toml` is the one the
container image and the service report.

## 0.4.0 - evidence rigor

Claims now carry their unit, their baseline and their boundary.

- **Experiment registry.** `experiments/X###-*.yaml` records declare the question,
  hypotheses (each with a `falsified_if`), unit of inference, analysis and what the
  result will not estimate. `setu experiments verify` checks fingerprints, that
  every hypothesis has an outcome, and, from git history, that a prospective
  record was committed before its results. X001-X004 are recorded as
  retrospective; X005-X006 are prospective.
- **Dependence-aware inference.** Paired cluster sign-flip tests with the p-value
  floor reported, Holm over a named family, and a Kish design effect; applied to
  the calibration and ablation contrasts.
- **Negative controls (X005).** Permuted labels and shuffled inputs behave as a
  leak-free evaluation should. Two hypotheses are falsified: on a twin with
  nothing injected the classifier names a source on 51% of hours and the engine
  issues 172 coarse-source dispatches (issue #13).
- **Misspecification (X006).** The method ordering and the dispatch counts hold
  across perturbations of the twin's sensor model.
- **Outputs.** `setu figures` builds CSV tables, SVG figures and
  `results/EVIDENCE.md`, byte-identical on regeneration; study runs write a
  manifest. `docs/REPORTING.md` fixes the reporting conventions; `CITATION.cff`
  added.
- **Fixed.** The pre-registration check wrongly failed on shared provenance; a
  partial `setu study --only` no longer shrinks the report.

## 0.3.0 - field operation

A deployment can now take real node frames and hand an officer a sign-off queue.

- **Ingest.** `POST /api/v1/ingest` accepts one frame or a store-and-forward batch
  in the `setu.node.v1` format, authenticated by a per-node device token. Frames
  are validated at the edge; suspect ones are kept with flags.
- **Store.** Durable SQLite (WAL) for frames, dispatches, sign-offs, suppressions
  and an audit trail written in the same transaction as the change it records.
- **Live cycle.** Hourly aggregation on the site clock, calibration (reference
  series when supplied, otherwise a labelled provisional correction), attribution
  and a stateless replay of the response engine. Dispatch ids are stable, so a
  restart repeats nothing.
- **Operators.** Bearer tokens with viewer/dispatcher/admin roles, hashed at rest;
  human sign-off through a legal-transition table; signed, retrying webhook
  notices; the Field tab in the console.
- **Operations.** `setu token | provision-node | cycle | seed | doctor`, `/healthz`
  and `/readyz`, container image, compose file, systemd unit, deployment and
  operations guides. A routable bind without operator tokens is refused.
- **Firmware.** Rebuilt around a header of pure logic that is compiled and tested
  on a host, with its rendered frames validated by the server's own schema.
  Verified TLS replaces `setInsecure()`. Still not built for the board.
- **Studies.** `setu study`: forward-chaining calibration cross-validation against
  baselines and the EPA PM2.5 targets, classifier ablations against the fixed
  coarse/fine rule, response sensitivity, and robustness across twin seeds.
  Output in `results/STUDY.md`.
- **Fixed.** The pipeline crashed, and then the report, whenever a twin draw
  contained no open burning. Found by the seed study.
- **Fixed.** The wire format conflated the PMS5003's cumulative counts with the
  twin's differential bins; the server now converts, and trains without the
  channel the sensor cannot see.

## 0.2.0 - operator console, replay gate

Typed read-only API and the six-section console; `setu verify` replays the
committed run and fails if a quoted number moves; the offline fixture snapshot.

## 0.1.0 - prototype

Digital twin over real CAMS/IFS background, calibration with carried
uncertainty, source attribution, graph forecast, graded response engine.
