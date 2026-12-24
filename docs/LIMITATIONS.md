# Limitations

Written first, not last, because the honest boundary of this prototype is the
most useful thing in it.

## 1. No hardware has been built

The most important limitation. No one working on this repository has measured
real air with a real low-cost sensor. There is no SPS30 on a bench, no flashed
ESP32, no co-location campaign of ours.

The exceptions are public datasets analysed here, not collected here. X008 used
five real SPS30 units next to a reference monitor in Turin, Italy
([@casari2023airmlp]). X014 adds SHA-256-pinned co-location series for a
Plantower PMS5003 ([@si2019pms5003]), three Madrid hyperlocal IoT sites
([@illueca2023madrid]), and a short Southampton SPS030+PMS5003 vs FIDAS fire
event ([@bulot2020pyonair]). No Indian / South Asian open co-location series
with a usable reference was found in that Zenodo search. The Turin set supplies
PM2.5 mass, humidity and temperature only, so it tests the calibration layer and
nothing about attribution or response, and it says the sensors in the twin are
too good. Raw SPS30 error there is 9 to 92 ug/m3 MAE, the best calibration
reaches a pooled R^2 of 0.04 to 0.25, and none of the five meets the EPA targets;
the dataset does not state that the units were physically co-located with the
monitor, so part of that may be spatial separation. Treat every twin accuracy in
this repository as an upper bound.

What exists instead is a **digital twin**: real hourly CAMS air quality and
meteorology for Rajkot, distributed over a 40-node lattice, given point sources
with published size modes, and passed through the documented failure modes of an
optical particle counter — hygroscopic over-read, per-node gain and dark-count
error, gain drift, inlet obstruction, counting noise, dead optical bench.

That makes the calibration, attribution and response layers testable in the only
sense currently available: does the pipeline recover a signal whose ground truth
is known, and does it survive artefacts that were added on purpose. It does not
make any error figure here an instrument-compliance result.

**What would change if real sensors were attached:** sensor-to-sensor variability
would be larger than the seeded spread; drift would be non-monotone and
humidity-coupled rather than a clean ramp; the number bins would have counting
efficiency curves we have modelled as ideal. Expect the calibration MAE to worsen
and the attribution accuracy to fall, most likely below the 0.45 posterior floor
for the construction/road-dust pair, which are the two hardest to separate.

## 2. The reference is a model, not a monitor

CPCB's public endpoints are unreachable from the network this was developed on —
`app.cpcb.gov.in` refuses the connection and the mirror 404s every report path.
`src/setu/io/cpcb.py` is a real adapter against the documented CSV endpoints with
a `reachability_report()` that records what happened, but it has never returned a
row.

So the calibration target is CAMS reanalysis at ~0.1° (~10 km), not a β-gauge
station. Consequences:

- A 10 km model cannot be the reference for a 320 m grid. The spatial argument
  this project is built on is precisely the thing the current reference cannot
  resolve.
- Absolute concentrations carry CAMS bias, which for Indian winter episodes is
  reported in the literature at −17 µg/m³ by day three of a forecast.
- Every metric in `results/` validates the algorithms against the twin's own
  ground truth. That is a real test of the software and no test at all of the
  instrument.

The first field action is a 60–90 day co-location against one CPCB CAAQMS.
Nothing else in the plan is worth doing before that.

## 3. The share cross-check passes because the twin was tuned to pass it

An earlier run of this report failed the share cross-check for two sources:
road dust at 59.5% of attributed hours against a 2–45% published band, and
traffic combustion at 2.8% against 5–25%. The cause was the twin, not the
classifier: the generator injected a road-dust increment at any node whose
seeded road factor exceeded 1.0, which was four nodes in five, so `road_dust`
was simply the most frequent label in the record and no classifier trained on
it could have passed.

The fix, named here before it was done, was to tune the injection rates to a
published apportionment. That is now the default: road re-suspension clears its
threshold at about half the lattice, traffic exhaust adds enough at peak NO₂ to
win 14–24% of classifiable hours depending on the window, burning and
construction occur often enough to register, and secondary aerosol no longer
wins over half the record. `tests/test_twin.py` asserts the generator's own
label shares sit inside the published bands on the 30-day fixture, so a change
that quietly re-breaks the apportionment fails a test rather than a report
nobody reads.

What this does and does not prove:

- It proves the classifier can recover a literature-shaped apportionment from
  size fractions, gases and wind. That is a real test of discrimination, and
  the coefficient signs and permutation importances above are what stop it
  being circular.
- X012 held out the pre-tune injection rates over ten seeds: untuned label
  shares leave road dust and traffic outside the published bands, and mean
  attribution accuracy falls from 0.595 to 0.509 (difference 0.086, above the
  registered 0.05). The tuning is load-bearing for both the share check and
  part of the accuracy.
- It does **not** make the shares a measurement of Rajkot. The bands are
  seasonal Delhi-NCR ranges applied to a monsoon window in Gujarat; the tuning
  matches the bands, not the city.
- The classifier still inflates road dust relative to the twin's own labels on
  some windows, because coarse-dominated background hours resemble it. The
  reject classes decline the hours with nothing injected; they do not separate
  background dust from re-suspended dust, and nothing short of measuring the
  road can.

## 4. Triggering earns nothing in two of three configurations

The equal-cost comparison is reported for both the favourable and the
unfavourable case:

| Basis | Sprinkling (62 min) | Sweeping (150 min) | CaCl₂ (~20 h) |
| --- | --- | --- | --- |
| Episodic sources (construction, burning) | **+0.12** | **+0.18** | 0.00 |
| Continuous road-proximate dust | **0.00** | 0.00 | 0.00 |

A lever that lasts a day does not care where you put it. A source that runs
around the clock cannot be fixed by scheduling at all — only by a longer-lived
lever or by removing the emission. So the value of SETU is conditional on a
short-lived lever acting on an episodic source, and the system reports a
zero-gain result rather than hiding it.

## 5. A calibration does not survive a season

On the 92-day run, absolute post-fit residuals tripped the drift monitor on
every live node: the calibration was fitted on the monsoon and scored on the
post-monsoon period, and the residual relationship moved with it. That common-
mode walk is a real operational finding (recalibration is periodic, not
one-off), but it is not the same as the twin's injected per-node gain drift.

X011 searched a registered CUSUM grid on absolute and peer-relative residuals
against those gain-drift labels over five seeds. No setting reached mean
sensitivity ≥ 0.75 and specificity ≥ 0.90: seasonal and transfer error still
look like drift on clean nodes. The pipeline now monitors peer-relative
residuals (node residual minus the cross-sectional median) at the selected
setting; the committed run quarantines fewer than all live nodes, and a
synthetic clean residual does not quarantine. The cost of co-location stays
manageable because one reference visit refreshes every node transferred from it.

## 6. Interval coverage is under-nominal

The calibration 10th–90th quantile band covers 0.794 of held-out observations
against a 0.80 nominal in this synthetic evaluation. That is near nominal, but
it does not establish real-world sensor coverage: the reference is CAMS and the
labels come from the digital twin. Separately, forecast conformal bands remain
under-nominal after the X013 recent-half recalibration (full-run coverages
0.786 / 0.742 / 0.663 at 1/3/6 h against a 0.80 nominal; 16-node study
0.774 / 0.741 / 0.669); see `results/study/forecast_honesty.json` and the
forecast section of `results/VALIDATION.md`.

## 7. Attribution is evaluated against the generator that made it

The classifier is trained and scored on labels produced by the twin's own
injection model. It is therefore validated as "can this recover the truth that
was put in", which is the right test for the software and the wrong test for the
science. The real question — do published size signatures actually separate
construction dust from road dust in what a ₹3,099 sensor reports — cannot be
answered without the co-location campaign in §2.

**What the negative controls showed (X005).** On a twin with every injected
source switched off (its own ground truth: 100% regional background) the
classifier names a source on 51% of node-hours, against 20.5% on held-out hours
the real twin labelled regional background, and the response engine issues 172
coarse-source dispatches (143 road dust, 29 construction). The pre-registered
bounds were 20% and zero; both are falsified. Two readings are consistent with
this: the null twin is out of distribution for a classifier trained where events
and humidity co-occur (it names `secondary` 6,886 times on hours with no
secondary increment, which looks like leaning on relative humidity as a proxy),
or the abstention gate reflects ambiguity rather than absence. Either way, the
headline statement that the model declines to name a source on most background
hours is true only for the twin's own background distribution; it is not
evidence that the model detects the absence of a source. Permuted labels
(0.236, bound 0.25, interval to 0.301) and shuffled inputs (0.842 to 0.291)
behaved as a leak-free evaluation should.

**What the OOD gate did (X010).** A class-and-reject Mahalanobis gate (default
off) cut null-twin named share from 0.510 to 0.029, meeting the 0.20 bound, but
left 29 construction dispatches (bound 0) and cost 0.611 of attribute()
accuracy on named-source hours (bound 0.03). Humidity-decorrelated training did
not reduce secondary naming on the null twin. The gate is available and stays
off by default; issue #13 stays open because the joint bounds were not met.

## 8. Adaptation to another city is a config change in code, not in practice

`configs/rajkot.yaml` and `configs/action_table.yaml` are the whole per-city
surface, and swapping them does produce a working run. What does not come free is
municipal integration: a signal-retiming action needs an ITS operator's API and a
legal basis, a site notice needs a register of construction sites to reference,
and a patrol route needs someone to receive it. The action table is portable; the
permissions are not.

## 9. What a deployment is, and is not

The service now takes node frames, authenticates people, records sign-offs and
can notify by webhook (`docs/DEPLOYMENT.md`). That makes it runnable. It does not
make what it reports a measurement, and the gaps are listed here rather than
left for a reader to discover.

- **Nothing has been fed by a real node.** The ingest path, store, cycle and
  sign-off are tested end to end, but with a simulated fleet that speaks the real
  wire format. Real-world failure shapes (a node that reboots every ten minutes,
  a SIM that drops for a day and floods the batch endpoint on return, clock
  skew, a vane that sticks) are exactly what the first week of a pilot will
  teach, and the tests do not know them.
- **Faults I injected are my encodings, and the cycle does not reconcile late
  data (X015).** Against a clean run, a frozen vane, a reboot loop and duplicated,
  reordered frames change no dispatch and lose no frame. Two things do matter. A
  -8 minute clock skew moves a dispatch by an hour. And an outage followed by a
  late burst leaves healthy nodes with a different dispatch set: a cycle run while
  the faulty node's data were missing shifts peer harmonisation, issues a
  dispatch, and the corrected one is never created after the data arrive, because
  dispatches are append-only. Backfilled dispatches for events more than six hours
  old carry no late marker. The fault detector was written beside the generator,
  so naming its own faults is a regression guard. It named duplicated, reordered
  frames as clock skew until the lag signal was changed to a low quantile (X016;
  #36). The fleet simulator derives each frame's arrival time from the node's own
  timestamp, so a skewed clock never shifts the simulated arrival lag: every skew
  scenario is detected through the cadence-phase signal alone, and a +15 minute
  skew (three cadence steps) was missed (#38). The lag-quantile change was
  therefore not exercised by the skew cases. X017 corrected both (arrival from true
  time, a live server clock): the lag signal then names -4, -12 and +8 minute skews
  with the right size and direction. It also showed that a node running 15 minutes
  ahead is refused outright (0 of 864 frames stored, ingest limit of ten minutes
  ahead of the server clock) and leaves no trace, so it looks offline rather than
  skewed (#40). The arrival model (true time plus 30 s, held frames flushed with the
  newest) is still an assumption about a link. Counts are from one fleet of eight, one window
  and three victim placements per fault.
- **Reconciliation is partial (X018, #35).** A pending dispatch from an earlier
  cycle is now superseded (kept, linked, audited) when a later cycle produces a
  different dispatch for the same node and lever inside the dwell; an approved one is
  never touched; a dispatch created more than six hours after its trigger is flagged
  late and not notified. That repairs the case where corrected data produce a
  replacement. It does not repair the case where they produce none: a cycle run
  while a faulty node's data were missing issued dispatches on healthy nodes that
  complete data do not produce at all, and nothing withdraws them (4 in total over
  two of three outage placements). Withdrawing them could make dispatches flap when
  the background or the model change between cycles, which is untested; the offline
  snapshot is fixed.
- **Provisional nodes are not calibrated nodes.** Until a co-located reference
  series exists for a node, it is humidity-corrected and harmonised to its peers
  with a ±25% interval. A fleet whose every node drifts the same way is
  invisible to peer harmonisation, which is the failure a reference is for.
- **Attribution is trained on the twin and applied to real aerosol.** The
  sim-to-real gap is unmeasured. The wire carries the PMS5003's six cumulative
  counts, so the sub-0.3 µm bin the twin models is absent in the field and the
  model is trained with it zeroed; whether the remaining bins separate sources as
  cleanly as the twin's log-normal modes is an empirical question.
- **One server, one SQLite file.** There is no replication, no failover, and no
  schema migration beyond refusing a newer database. That is right for tens of
  nodes and wrong for a state.
- **The webhook is at-least-once.** A receiver that is slow to acknowledge will
  see a notice twice; the delivery id is in the headers for de-duplication.
- **Authentication is a bearer token.** There is no SSO, no rotation reminder and
  no per-desk access control: the `owner` field is a printed desk name, and any
  dispatcher can sign off any dispatch. Tokens travel in an `Authorization`
  header, so TLS in front of the service is not optional.
- **The model artifact is a pickle.** It is read from the service's own state
  directory and nowhere else; anyone who can write there can run code as the
  service. Treat the state directory as part of the trusted base.
- **The firmware sketch has never been built for its target.** Its logic
  header is compiled and tested on a host; the Arduino layer is not.
- **Capacity is not modelled.** The queue orders by expected µg/m³ shaved per
  pass; the prototype has no crew count, so it reports `capacity_modelled: false`
  rather than inventing a deferral time.
- **The validation console still renders a completed run.** It dates the payload
  and marks it stale past seven days; live state is in the Field tab, and the two
  are different things.

## 9a. The coarse channel under inlet loss is an assumption

Published evaluations report that low-cost counters lose coarse particles, and
the coarse fraction is the channel the attribution layer relies on. X009 adds an
assumed transmission 1/(1+(d/d50)^3) to the Mie counter. With d50 down to 2.5 um
the sensor keeps about 12% of its coarse reading, and the pipeline still holds:
PM2.5 calibration changes by under 10%, a classifier trained without loss gives up
at most about five points, and recall on construction and road dust does not
fall. That is robustness to *this* curve. The curve, its steepness and the grid
are assumptions with no instrument behind them, a real inlet also depends on flow
and wind, and the twin's coarse mode is a log-normal chosen for its mass below
10 um. Two of five hypotheses (H3, H5) came out falsified; H3 by 0.002.

## 10. Small things a reviewer will notice

- `client.setInsecure()` in the firmware. Cert pinning is a real TODO.
- `readBme()` and `readWind()` are stubs.
- The forecast is gradient-boosted trees, not the graph neural network the design
  argues for. At 40 nodes and 92 days (~58k node-hours) a GNN is the right
  architecture for the deployed system and the wrong one for this dataset; the
  literature results quoted in the write-up come from dense reference networks and
  are not comparable to the skill figures here.
- **The forecast does not beat persistence across the window.** Scored
  walk-forward on the full 40-node run, pooled skill is -0.028 / -0.092 / -0.016
  at 1/3/6 h, and only 3 of 40 nodes win outright at one hour. Only the fold
  nearest its own training data is positive (+0.167 / +0.282 / +0.300). X013
  (16-node study, same model, hour-of-day diurnal baseline, recent-half
  conformal) measured -0.009 / -0.041 / +0.026 and falsified the claim that
  skill is positive at every horizon — skill was not tuned to pass. Read per
  fold that says the model is worth using exactly as long as it is refitted on
  current data; read pooled it says this is not yet a forecast to dispatch on
  without persistence alongside it. An earlier version of this project quoted
  +0.33/+0.57/+0.68, which was in-sample.
- **The forecast band under-covers out of sample.** Recent-half split conformal
  at a nominal 0.80 (X013) measures 0.786 / 0.742 / 0.663 at 1/3/6 h on the
  full 40-node run (study pool 0.774 / 0.741 / 0.669) — 1 h lands in
  [0.75, 0.85], longer horizons do not. Recalibrated bands also moved the
  response uncertainty gate (dispatches 8060 vs the prior full-slice count).
  Skill against hour-of-day diurnal remains positive (X013 H2).
- **Intervention effects have not been measured on anything.** The framework is
  built - before/after against an untreated-node control, and it refuses a window
  shorter than its reporting cadence - but every sample returns
  `insufficient_data` on this data: the twin simulates no intervention, and hourly
  cadence cannot resolve a 62-minute lever. A half-life claimed from this data
  would be invented, so none is claimed.
- **The equal-cost comparison rests on a footprint model**, not on measured
  downwind decay: one pass is credited with `ceil(half-life / 60)` hours of
  coverage, uniformly over the day. The comparison is a first-order argument, and
  the suppressant row exists to show where it stops being informative.
- The `regional_background` and `mixed` labels the twin emits are deliberately
  excluded from classifier accuracy, since the model has no class for them. That
  raises the reported accuracy and is disclosed here rather than buried.
- Node coordinates are a synthetic lattice centred on the city, not surveyed
  pole positions.
