# Changelog

Notable changes, newest first. The version in `pyproject.toml` is the one the
container image and the service report.

## 0.7.0 - dispatch reconciliation (partial)

- **Reconciliation across cycles (X018, refs #35).** A pending dispatch from an earlier
  cycle is superseded (kept, with the replacement's id and an audit event, never
  deleted) when a later cycle produces a different dispatch for the same node and
  lever inside the dwell; an approved dispatch is never touched; a dispatch created
  more than `late_after_hours` (6) after its trigger carries `evidence.late` and is not
  queued for notification. `Store.supersede`, the `superseded` status filter and
  summary counters are new; no schema change.
- **What it does not fix.** When the corrected data produce no dispatch at all for
  something an incomplete cycle issued, nothing withdraws it (X018 H1 and H2
  falsified on two of three placements). Left to a follow-up that studies flapping
  first.
- Single-cycle behaviour is unchanged (12 scenarios match X015).

## 0.6.3 - arrival model and live clock

- **Arrival time from true time, and a live server clock (X017, #38).** The
  generator keeps each frame's true emission time beside it (`frames_with_true_time`);
  the public stream is unchanged. Registered before any code: the lag signal now sees
  clock skew (-4, -12 and +8 minute nodes named with the right size and direction);
  the 10th-percentile correction of X016 still separates reordering from skew (the
  median names all three reordered victims); no regression and no false positive.
- **A node 15 minutes ahead is refused entirely** (0 of 864 frames stored) and leaves
  no trace; it looks offline, not skewed (#40).
- X015 and X016 keep their original arrival model and reproduce byte-identically.
- Closes #38.

## 0.6.2 - fault detector correction

- **Detector no longer reads reordered delivery as clock skew (X016, #36).** The
  lag signal is the 10th percentile of the arrival gap (`LAG_QUANTILE`), not the
  median. Registered before the change: no finding on any reordered victim, 12 of 12
  at the X015 parameters with no false positive, and 11 of 12 on parameter variants
  the thresholds were not written against, also with none. X015 keeps the median
  (a parameter) and reproduces identically.
- The one miss, a +15 minute skew, comes from the simulator deriving arrival time
  from the node's own timestamp; the lag-quantile change was not exercised by the
  skew cases (#38).
- The fleet generator takes a `stuck_vane_deg` parameter; the study counts frames
  the ingest refuses as too far ahead of the server clock.
- Closes #36.

## 0.6.1 - fleet fault effects

- **Fleet fault effects (X015),** registered before any study code existed. One
  simulated fleet through the real ingest and cycle path, clean against a single
  fault on a single victim. A frozen vane, a reboot loop and duplicated, reordered
  frames change no dispatch and lose no frame; a -8 minute clock skew moves a
  dispatch by an hour (H2 falsified); an outage followed by a late burst changes
  healthy nodes' dispatches and issues unmarked backfilled ones (H1 falsified, H4
  supported). The detector names all 12 injected placements with no false
  positive, and misnames duplicated, reordered frames as clock skew.
- **Duplicated and reordered frames** added to the fleet fault generator (not in
  the default `seed --faults` plan, which stays on the four detectable faults).
- Closes #20.

## 0.6.0 - honesty gates, co-location pool, reproduce

- **Null-twin OOD gate (X010).** Class-conditional Mahalanobis gate (default off)
  on the attribution classifier. Re-check of X005: ungated named share 0.510 and
  172 coarse dispatches. Gated named share 0.029 meets the <20% bound; coarse
  dispatches fall to 29 (still above 0) and ID accuracy loss is 0.611 (bound
  0.03). Humidity-decorrelation hypothesis not supported. Issue #13 stays open.
- **Drift monitor grid (X011).** 144 settings × 5 seeds. No setting reached
  sens≥0.75 and spec≥0.90. Peer CUSUM defaults adopted for the pipeline; a
  clean-node regression guards false quarantine. Issue bounds not met.
- **Multi-seed + untuned twin (X012).** Ten seeds with bootstrap intervals;
  held-out untuned twin rates in `results/tables/multi_seed.csv` and STUDY §12.
  Untuned attribution accuracy drops outside the 0.05 bound; some untuned label
  shares sit outside published bands.
- **Forecast honesty (X013).** Diurnal-climatology baseline and recent-half
  split conformal. Skill vs persistence still not positive pooled (H1
  falsified); skill vs diurnal positive (H2 supported); coverage not in
  [0.75, 0.85] (H3 falsified). Numbers left untuned.
- **Pooled co-location (X014).** Four SHA-256-pinned Zenodo datasets (11 units).
  Humidity correction helps a majority of RH-reporting units; SPS and PMS each
  helped; humidity/raw nearer the Mie twin than raw. No Indian open series found
  (stated boundary). Issue #19 close depends on that goal being treated as met
  by maintainers.
- **Code quality.** Coverage floor 90% in CI (cli/`__main__` omitted from the
  measure), ruff + mypy on a gradual file list, narrower exception handling,
  shared helpers extracted. Study JSON left byte-identical.
- **Reproduce + release.** `python -m setu reproduce` / `make reproduce` runs
  verify + experiments + references + figures offline. Five-minute
  `docs/QUICKSTART.md`, `requirements.lock`, README figure embeds.

## 0.5.1 - coarse inlet loss

- **Inlet loss.** The Mie counter takes an optional size-dependent transmission.
  X009, registered before any code existed: with d50 at 6, 4 and 2.5 um the sensor
  keeps 0.50, 0.29 and 0.12 of its coarse reading, PM2.5 calibration moves by under
  10%, and a classifier trained without loss gives up 0.036 to 0.053 accuracy.
  Two of five hypotheses falsified (H3 by 0.002; H5, recall did not fall). The
  transmission curve is an assumption. Closes #18.

## 0.5.0 - hardware simulation, real data, verified literature

- **Optical hardware simulation.** `setu.hardware`: an optical particle counter
  built on Mie scattering (PSL calibration, kappa-Koehler growth, composition-
  dependent refractive index); `MieTwin` runs the pipeline against a sensor whose
  errors have a physical origin. X007: errors are 2-4x larger than on the base
  twin and a classifier trained on the base twin loses 0.32 accuracy; the method
  ordering and the value of the size-fraction channels survive.
- **Real sensor data.** A checksum-pinned loader for Zenodo datasets
  (`setu.io.zenodo`) and X008 on five real SPS30 units against a reference
  monitor: raw error 9-92 ug/m3, calibrated pooled R^2 0.04-0.25, none meeting the
  EPA targets. Three of five hypotheses falsified, one of them because the
  registered test could not have rejected with five sensors; the record says so.
- **Bibliography.** 82 references resolved against Crossref (or with their
  verification method stated), `setu references build|check|verify`, a weekly
  re-verification workflow, and `docs/LITERATURE.md` positioning the work.
- **Corrected claims.** The closest prior paper (Kaur, Mangin & Kelly 2026) was
  mis-described; the sweeping effect was mis-cited; the 84% transport share and a
  Delhi silt-load range were unsupported. Each is fixed or hedged where it lived.
- **Fixed.** The evidence-map test caught a stale map, as designed.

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
