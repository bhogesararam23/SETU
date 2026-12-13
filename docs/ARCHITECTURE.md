# Architecture

## Layering

Each layer is a pure function of the layer below plus a config file, so each can
be tested against a published number without running the others.

```
configs/*.yaml ──► config.py (validates, refuses silent defaults)
                          │
io/openmeteo ──► hourly frame ──► grid.py ──► twin.py ──► calibrate/ ──► attribute/
 (real CAMS+IFS)                             (digital     (raw→ref +     (posterior
                                              twin)        σ, transfer,    + σ)
                                                           CUSUM)               │
io/cpcb ──► reference (unreachable)                                            ▼
                                                            respond/engine.py
                                                            (gates → dispatch
                                                             → re-measure)
```

## Decisions and their reasons

### Why the coarse fraction is a hardware decision, not a software one

PM10 − PM2.5 is the road-dust channel. A sensor that reports only PM2.5 cannot
see the target source at all, and that is what most low-cost units and every
consumer app do. The SPS30 is chosen because it is the only common low-cost
device with four mass channels (PM1/2.5/4/10), so the coarse mode is measured
rather than inferred, and the difference is taken on-device from one sample
volume — computed in the cloud it inherits the reporting jitter of both channels.

### Why the response is keyed to source rather than to concentration

Because the same concentration from different sources needs opposite actions.
Secondary inorganic aerosol was a large share of winter PM2.5 at the Delhi
supersite, and a government report (AQuaIM/DPCC, 2023) is quoted for 84% of it
arriving from beyond 30 km; that report could not be retrieved, so the figure is
not relied on. Dispatching a sweeper
against advection spends the budget and forfeits the credibility. So
`secondary` maps to an empty action list, deliberately, and the engine reports
`refused_by_evidence` rather than inventing a lever.

### Why uncertainty is carried end to end instead of computed on request

The response engine's third gate refuses to fire while the interval straddles the
threshold. That is the only reason a municipal officer can act on a low-cost
number and defend the act — and it directly answers CPCB's stated objection that
low-cost accuracy, linearity, reliability and long-term performance are "not yet
fully established". Two quantile regressors are fitted alongside the median so σ
is a property of the prediction, not a post-hoc confidence score.

Coverage is currently 0.658 against a 0.80 nominal, so the gate is slightly more
permissive than advertised. Tracked in `docs/LIMITATIONS.md`.

### Why the drift monitor is centred on its in-control mean

A node that is stably 1.5 µg/m³ high has a calibration offset, not drift.
Accumulating a CUSUM on the raw residual quarantines it eventually no matter how
well behaved it is — which is what happened on the first full run, where 40 of 49
healthy nodes were pulled out of the grid. Centring on the warm-up mean makes the
monitor detect *change*, which is the thing that actually invalidates a
calibration.

### Why gradient-boosted trees and not a graph neural network

The design argument is a graph model, and the literature supports it (Chen et al.,
*Sci. Rep.* 14, 2024: RMSE 19.11, R² 0.84 at 7 h, 8.6% better than an LSTM). But
~58k node-hours is the wrong dataset size for that architecture, and the published
figures come from dense reference networks on clean inputs. A boosted-tree
regressor per horizon with wind-weighted neighbour features is auditable, trains
in seconds, and can be honestly compared to a persistence baseline. The GNN is
the right thing to try once there are months of real node data — not before.

### Why the twin labels by what was injected, not by the resulting ratio

If the ground-truth label were derived from a band on the coarse/fine ratio, the
classifier would be graded against a restatement of its own input feature. So the
twin tracks each injected increment separately and the label is the argmax of
what was actually added. Hours where nothing was injected are labelled
`regional_background`, and hours where two sources are within 55/45 of each other
are labelled `mixed` — the classifier is allowed to be told it has no business
guessing.

### Why transfer calibration exists at all

Reference stations cost roughly ₹7 lakh to buy and ₹15 lakh a year to run. Fitting
each node independently means coverage scales with reference-station budgets,
which is the bottleneck the project exists to get around. Pair-based transfer lets
one co-located donor teach 38 neighbours: MAE 9.89 → 1.90 µg/m³ on the current
run.

The first implementation mapped channel-to-channel and reused the donor's model.
That is wrong — it assumes both nodes breathe the same mixture, and it made
things *worse* (MAE 5.24 → 10.17). The fix was to learn raw-channels → donor's
calibrated output instead.

That failure was invisible in a summary MAE, which is why transfer is now
reported banded by donor distance rather than averaged: the mechanism only has to
survive *distance* to be worth anything, and one number cannot show either the
survival or the collapse. Current run: 1.13 µg/m³ within one pitch, 2.06 µg/m³
beyond 3.5 pitches (mean 1.79 km), r = +0.263. Skill decays with distance and
does not become co-location; both halves are in the same table.

### Why the do-not-build list is in the config, next to the policy

Because a well-meaning contributor will otherwise add a smog tower in a pull
request. The published reasons are in `configs/action_table.yaml` under
`refusals:` where they will be read at the moment someone is deciding what to
add, not in a document nobody opens.

### Why suppression is logged as carefully as dispatch

A dispatcher who receives the same alert forty times in a night stops reading it.
That is how pilot monitoring systems die. So every non-action carries a reason
code, the ledger is on the dashboard, and the validation report tabulates it —
which lets the gates be audited for what they cost as well as what they prevented.

### Why the report leads with what it cannot support

A report that opens with its own strengths is read as marketing. `report.py`
emits a "what this run can and cannot support" table before any accuracy number,
and the equal-cost section reports the configuration where triggering gains
nothing alongside the one where it gains something.

## The operator console

The console is a read-only view over one run, and the API is thin on purpose.
Every number it serves is copied from `results/validation.json`,
`results/evidence/`, or `configs/`. Nothing is recomputed per request. That is
the property the interface exists for: if the console and the report disagree,
the disagreement is a schema bug in one payload rather than two implementations
of a metric.

**The API computes views, not numbers.** Ordering the queue, grouping refusals
by gate, filtering by desk and deriving run age are transformations over the
payload. They are allowed to be wrong in a way a reader can check against the
JSON; a recomputed skill score would not be.

**Failure is a rendered state.** A missing run is 503 `results_missing`, a
corrupt payload is 500 `results_corrupt`, a bad query is 422
`invalid_request`, and an absent pack is 404 `evidence_not_found`. Each carries
a `code` and a `hint`, because the console has a panel for each one. An empty
city and an unreachable service must not look the same, which is why the run chip
reads "run unavailable" rather than going blank.

**The payload dates itself.** `results/validation.json` has a file time, not a
reading time. `/api/run` reports it as `generated_at` with `age_hours`, and the
console marks anything past seven days stale. There is no live feed behind this,
and a header that omits the window's date would let a monsoon window pass for
this morning.

**The console is one origin.** No framework, no build step, no CDN, no font
fetch. Vanilla JavaScript and inline SVG mean the strict `default-src 'self'`
policy is real rather than aspirational, and the page still works on a machine
with no internet but the loopback service. The generated `/docs` page is the one
exception, and its policy is loosened explicitly for the Swagger CDN rather than
globally.

**Nothing here dispatches.** The API exposes no mutation of any kind. Every
action row carries `requires_signoff: true` from the config, and the evidence
pack says that acting on it is a decision taken outside the service. This is a
design constraint, not a missing feature: a browser that can send a crew is a
browser that can send one by accident.

## The field layer

The research pipeline reads a digital twin. The field layer (`src/setu/field/`,
`src/setu/api/field.py`) reads what nodes actually send, and is the path a
deployment takes. It reuses the same calibration, attribution and response code;
what it adds is everything around them that a service needs.

```
 node ──POST /api/v1/ingest──► schema.parse_frame ──► store (SQLite, WAL)
 (device token = HMAC(fleet secret, node id))             │
                                                          ▼
              aggregate.to_hourly (site clock) ──► cycle.run_cycle
                                                          │  calibrate (reference or provisional)
              Open-Meteo background (gases, fallback met) │  attribute (twin-trained, cached)
                                                          │  replay ResponseEngine over last 48 h
                                                          ▼
                    dispatches (stable ids) ──► store ──► outbox ──► signed webhook
                                                          │
                            operator (bearer, role) ◄─────┘  sign-off → audit trail
```

### Why a cycle is stateless

A cycle rebuilds the response engine by replaying the recent window instead of
keeping engine state in memory. A restart, a crash or a second worker yields the
same dispatches under the same ids (`<node>-<lever>-<hour>`), and the store's
idempotent insert makes a repeat a no-op. The only state that survives is the
database and the fitted models, both of which are files.

### Why a node can be "provisional"

Calibrating a 320 m sensor to the 10 km CAMS model would teach it to agree with
the model and erase the local signal the network exists to see. So a node is
fitted to a reference only when a co-located monitor series has been supplied.
Without one it gets a humidity correction, a gain harmonised to the network
median, and a ±25% interval, labelled `provisional` on every dispatch it
produces. The uncertainty gate then suppresses most borderline triggers by
construction; that is the system declining to be confident, not malfunctioning.

### Why the wire carries cumulative counts

The PMS5003 reports particles *above* each cut; the twin and the classifier use
bins labelled by their upper edge. Sending the sensor's native numbers keeps the
firmware free of arithmetic, and the one conversion (`aggregate.to_model_bins`)
lives where it can be tested. The sub-0.3 µm bin does not exist in the field, so
the attribution model is trained with it zeroed.

### Why hours are cut on the site clock

India is UTC+5:30. A UTC hour straddles two local hours and never lines up with
the background series the models join to, so aggregation floors on the site's
clock.

### Trust boundaries

Two credentials that are never interchangeable: a device token (one function of
a node id, can only submit frames for that node) and an operator bearer token
(a role; only its hash is stored). The service refuses a routable bind without
operator tokens. The model artifact is a pickle read from the service's own
state directory; that directory is part of the trusted computing base.

## Failure posture

| Failure | Detection | Behaviour |
| --- | --- | --- |
| Dead optical bench | reports plausible zeros → health flag, not a value check | node quarantined, stays visible on the dashboard |
| Inlet obstruction | reads low vs upwind neighbours with elevated variance | flagged, down-weighted |
| Gain drift | CUSUM on centred residual | quarantined, recalibration scheduled |
| Upstream unreachable | `probe-upstream`, cache with staleness flag | falls back to cache; `SETU_OFFLINE=1` forbids egress entirely |
| Missing met history | leading hours dropped and counted | never forward-filled onto a concentration |
| Class absent from training | loader refuses, or caller narrows the class set | exclusion reported, priors renormalised |
| Node frame malformed | `parse_frame` rejects with a stable code | frame refused, rest of the batch kept |
| Node frame suspect (dead bench, tamper, PM2.5 > PM10) | flags on the frame | kept, excluded from averages, visible in the fleet view |
| Cycle raises | `LiveLoop.tick` | recorded in the store, next cycle starts from the database |
| Webhook receiver down | outbox attempts and backoff | retries up to ~6 h, then marked abandoned and shown in `/readyz` |
| Config that would mislead | loader raises (priors not summing to 1, grid coarser than the gradient, k > n) | refuses to start |

The common rule: a missing value is never replaced by a plausible one.
