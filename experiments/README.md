# Experiments

One YAML file per experiment, named `X###-short-title.yaml`. A record fixes what
will be tested *before* it runs, and `python -m setu experiments verify` checks
the repository against its records.

| Field | Meaning |
| --- | --- |
| `status` | `preregistered` (a plan), `measured` (results exist), `unrun` (a plan that was dropped or not executed; it must claim nothing) |
| `registration` | `prospective` (this file was committed before the commit that first added its results) or `retrospective` (written after looking; needs a `registration_note`) |
| `hypotheses` | each with an `id`, a `statement`, and a `falsified_if` that could actually happen |
| `unit_of_inference` | what is independent: node, seed, setting. Never "hour" |
| `analysis` | design, test, the family it is corrected over, the correction |
| `boundaries` | what the result will **not** estimate |
| `inputs.fingerprint` | the input fingerprint the results must carry |
| `results` / `provenance` | the result files this experiment produced (checked for ordering) / the shared provenance file carrying the input fingerprint (exempt, being older than any one experiment) |
| `outcomes` | once measured: `supported`, `falsified` or `inconclusive` per hypothesis, with evidence |

Rules the verifier enforces: a measured record names result files that exist and
carry the declared fingerprint; every hypothesis has an outcome; an `unrun` or
`preregistered` record points at no results; a `prospective` record was committed
strictly before its results. In a shallow clone the ordering check is reported as
skipped, never as passed, so CI fetches full history.

Workflow: write the record, commit it alone, then run the command it names,
commit the results, and flip the status to `measured` with outcomes. A result
that falsifies a hypothesis stays in the record as falsified.

`X001`-`X004` are retrospective: the studies were designed after the headline run
had been seen, and the records say so.

`X005` and `X006` are prospective: each was committed alone, before any code or
result for it existed, and `verify` shows it from git history. Two of X005's four
hypotheses came out falsified, and the record says so.
