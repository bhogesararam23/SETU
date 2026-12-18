"""Command line entry point.

`python -m setu check` is the one to try first: it runs the whole pipeline on a
short window and prints the headline numbers, so a reviewer can see whether the
repo works before deciding whether to read it.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

from .config import load_action_table, load_signatures, load_site
from .errors import SetuError
from .grid import build_lattice, holdout, instrumented
from .io import cpcb as cpcb_mod
from .io.cache import HttpCache
from .pipeline import run as run_pipeline
from .report import RESULTS_DIR, evidence_pack, to_json, to_markdown


def _cmd_fetch(args: argparse.Namespace) -> int:
    from .io import openmeteo as om

    site = load_site(args.site)
    cache = HttpCache()
    df, prov = om.load_hourly(site, cache, past_days=args.days, forecast_days=0)
    print(f"{len(df)} hourly rows for {site.label}")
    print(f"window {df.index[0]} -> {df.index[-1]}")
    print(f"dropped {df.attrs.get('dropped_incomplete_hours', 0)} rows with no met")
    for rec in prov.as_list():
        print(f"  {rec['label']}: {'cache' if rec['from_cache'] else 'live'}")
    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out)
        print(f"wrote {out}")
    return 0


def _cmd_grid(args: argparse.Namespace) -> int:
    site = load_site(args.site)
    nodes = build_lattice(site)
    print(f"{len(nodes)} lattice sites: {len(instrumented(nodes))} instrumented, "
          f"{len(holdout(nodes))} held out")
    for node in nodes[: args.show]:
        print(f"  {node.id}  {node.lat:.5f},{node.longitude:.5f}  "
              f"x={node.x_m:7.1f} y={node.y_m:7.1f}  {node.role}")
    return 0


def _cmd_probe_upstream(args: argparse.Namespace) -> int:
    site = load_site(args.site)
    report = cpcb_mod.reachability_report(HttpCache(), site=site)
    print(json.dumps(report, indent=2))
    return 0 if report["reachable"] else 1


def write_evidence(dispatches: list[dict], directory: Path,
                   limit: int) -> list[Path]:
    """Publish evidence packs for this run's dispatches, and only those.

    Packs from an earlier run are not overwritten by a shorter run, so the
    directory accumulates references to dispatches that no longer appear in
    validation.json - a reader who opens one finds a trigger the committed report
    does not contain. Clear first, then write.
    """
    target = directory / "evidence"
    target.mkdir(parents=True, exist_ok=True)
    for stale in target.glob("*.json"):
        stale.unlink()
    return [evidence_pack(action, directory)
            for action in dispatches[:max(0, limit)]]


def _cmd_run(args: argparse.Namespace) -> int:
    result = run_pipeline(args.site, past_days=args.days,
                          node_limit=args.nodes, verbose=True,
                          threshold=args.threshold)
    json_path = to_json(result)
    md_path = to_markdown(result)
    # sample_actions mixes dispatches with suppressions; only a dispatch has an
    # evidence pack. The queue comes first because it is the order the console
    # shows: a pack should exist for every row an officer can click.
    dispatches: list[dict] = []
    seen: set[str] = set()
    head = result.response.get("queue", {}).get("items", [])
    for row in list(head) + list(result.response.get("sample_actions", [])):
        ident = row.get("id")
        if ident and ident not in seen:
            seen.add(ident)
            dispatches.append(row)
    write_evidence(dispatches, RESULTS_DIR, args.evidence)
    print()
    print(f"validation json -> {json_path}")
    print(f"validation md   -> {md_path}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    result = run_pipeline(args.site, past_days=args.days,
                          node_limit=args.nodes or 8, verbose=False,
                          threshold=args.threshold)
    a = result.attribution
    c = result.calibration
    r = result.response

    def mean(rows, dotted):
        vals = []
        node = rows
        for row in node:
            cur = row
            for key in dotted.split("."):
                cur = cur.get(key) if isinstance(cur, dict) else None
                if cur is None:
                    break
            if isinstance(cur, (int, float)):
                vals.append(float(cur))
        return sum(vals) / len(vals) if vals else float("nan")

    print(f"site            {result.summary['site']}")
    print(f"threshold       {result.summary['threshold_ugm3']:.1f} ug/m3 "
          f"(background mean {result.summary['background_mean_pm25']}, "
          f"max {result.summary['background_max_pm25']})")
    print(f"background      {result.summary['hours']} real hours, "
          f"{result.summary['nodes']} nodes")
    print(f"calibration     MAE {mean(c, 'before.mae'):.2f} -> "
          f"{mean(c, 'after.mae'):.2f} ug/m3, "
          f"R^2 {mean(c, 'before.r2'):.2f} -> {mean(c, 'after.r2'):.2f}")
    print(f"interval cover  {mean(c, 'interval_coverage'):.3f} (nominal 0.80)")
    print(f"transfer        {result.transfer['nodes_transferred']} nodes, "
          f"MAE {result.transfer['mean_mae_before']:.2f} -> "
          f"{result.transfer['mean_mae_after']:.2f}")
    print(f"attribution     accuracy {a['accuracy']:.3f} "
          f"(chance {a['chance']:.2f}), log loss {a['log_loss']:.3f}")
    print(f"                above 0.60 posterior: {a['accuracy_above_060']:.3f} "
          f"on {a['share_of_hours_above_060']:.1%} of hours")
    for row in sorted(result.forecast, key=lambda x: x["horizon_h"]):
        band = (f", band covers {row['interval_coverage']:.1%}"
                if row.get("interval_coverage") is not None else "")
        print(f"forecast {row['horizon_h']:>2}h      RMSE {row['model_rmse']:.2f} "
              f"vs persistence {row['persistence_rmse']:.2f} "
              f"(skill {row['skill_vs_persistence']:+.3f}{band})")
    print(f"response        {r['actions']} dispatches, {r['suppressed']} suppressed")
    print(f"drift           {result.drift['nodes_with_alarms']} nodes alarmed")
    # equal_cost mixes per-lever rows with bookkeeping keys (breach_hours,
    # coarse_action_ugm3, action_threshold_ugm3, note), so select the rows the
    # same way report.py does instead of assuming every value is a lever.
    gains = [f"{k}: {v['gain']:+.2f}"
             for k, v in result.equal_cost.items()
             if isinstance(v, dict) and "gain" in v]
    if gains:
        print("equal cost      " + ", ".join(gains))
    else:
        print(f"equal cost      {result.equal_cost.get('note', 'undefined in this window')}")
    failing = [row["source"] for row in result.shares if not row["within"]]
    if failing:
        print(f"share cross-check FAILS for {', '.join(failing)} - see "
              f"docs/LIMITATIONS.md, this is a known open item")
    return 0


_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _settings(args: argparse.Namespace):
    import dataclasses

    from .field.settings import Settings

    settings = Settings.from_env()
    if getattr(args, "site", None) and args.site != "rajkot":
        settings = dataclasses.replace(settings, site=args.site)
    return settings


def _cmd_serve(args: argparse.Namespace) -> int:
    import logging

    import uvicorn

    from .api.server import build_app

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if not (args.field or args.live):
        uvicorn.run(build_app(args.site), host=args.host, port=args.port,
                    log_level="info")
        return 0
    settings = _settings(args)
    services = settings.build(live=args.live)
    if args.host not in _LOOPBACK and not services.auth_required:
        # An open console on a routable address would let anyone on the network
        # approve a crew. Refusing is the only safe default.
        print("error: refusing to bind a non-loopback address with no operator "
              "tokens configured.\n  Run `setu token create --name <you> --role "
              "admin` first, or bind 127.0.0.1.", file=sys.stderr)
        return 2
    if services.devices is None:
        print("warning: SETU_DEVICE_SECRET is not set; node ingest is disabled",
              file=sys.stderr)
    uvicorn.run(build_app(settings.site, field=services), host=args.host,
                port=args.port, log_level="info")
    return 0


def _cmd_token(args: argparse.Namespace) -> int:
    from .field.auth import OperatorAuth

    ops = OperatorAuth(_settings(args).operator_tokens)
    if args.action in {"create", "revoke"} and not args.name:
        print(f"error: `token {args.action}` needs --name", file=sys.stderr)
        return 2
    if args.action == "create":
        token = ops.create(args.name, args.role)
        print(f"operator {args.name} ({args.role}) created.")
        print("token (shown once, store it now):")
        print(token)
    elif args.action == "revoke":
        if not ops.revoke(args.name):
            print(f"no operator {args.name!r}", file=sys.stderr)
            return 1
        print(f"revoked {args.name}")
    else:
        for entry in ops.names():
            print(f"  {entry['name']:24s} {entry['role']}")
        if not ops.configured:
            print("  (none: the console is open)")
    return 0


def _cmd_provision(args: argparse.Namespace) -> int:
    from .field.auth import DeviceAuth

    secret = _settings(args).device_secret
    if not secret:
        print("error: SETU_DEVICE_SECRET is not set", file=sys.stderr)
        return 2
    print(DeviceAuth(secret).token_for(args.node))
    return 0


def _cmd_cycle(args: argparse.Namespace) -> int:
    from .field.cycle import FieldConfig, FieldRunner
    from .field.store import Store

    settings = _settings(args)
    store = Store(settings.database)
    runner = FieldRunner(store, FieldConfig(
        site=settings.site, state_dir=settings.state_dir,
        threshold=args.threshold or settings.action_level,
        background_days=args.background_days))
    at = None
    if args.at:
        from datetime import datetime
        at = datetime.fromisoformat(args.at.replace("Z", "+00:00"))
        if at.tzinfo is None:
            print("error: --at needs a UTC offset, e.g. 2026-10-10T18:40:00Z",
                  file=sys.stderr)
            return 2
    summary = runner.run_cycle(at)
    summary.pop("attribution_model", None)
    print(json.dumps(summary, indent=2, default=str))
    return 1 if summary.get("warnings") and not summary.get("nodes") else 0


def _cmd_seed(args: argparse.Namespace) -> int:
    """Fill a store with simulated frames, for a demonstration or a smoke test."""
    import pandas as pd

    from .field import simulate
    from .field.schema import parse_frame
    from .field.store import Store
    from .io import openmeteo as om

    settings = _settings(args)
    site = load_site(settings.site)
    hourly, _ = om.load_hourly(site, HttpCache(), past_days=args.days,
                               forecast_days=0)
    store = Store(settings.database)
    # The simulation ends at the last background hour; stamp "now" just after.
    end = hourly.index[-1].tz_localize(site.timezone).tz_convert("UTC")
    now = end.to_pydatetime() + timedelta(minutes=55)
    plan = simulate.fault_plan(args.nodes) if args.faults else None
    # Replay the arrival time too, not just the reading time: a buffered frame
    # from before an outage arrives when the node recovers, not at its stamp.
    arrivals: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    n = 0
    for doc in simulate.frames_for(hourly, site, node_count=args.nodes,
                                   hours=args.hours, end=hourly.index[-1],
                                   faults=plan):
        ts = pd.Timestamp(doc["ts"])
        node = doc["node"]
        max_ts, flush_at = arrivals.get(node, (None, None))
        if max_ts is not None and ts < max_ts:
            received = flush_at
        else:
            received = ts + pd.Timedelta(seconds=30)
            if max_ts is None or ts > max_ts:
                max_ts, flush_at = ts, received
            arrivals[node] = (max_ts, flush_at)
        n += int(store.add_frame(parse_frame(doc, now), received_at=received))
    print(f"stored {n} simulated frames from {args.nodes} nodes in "
          f"{settings.database}")
    if plan:
        print("injected faults: " + ", ".join(
            f"node {i:02d}={kind}" for i, kind in sorted(plan.items())))
    print(f"(simulation clock ends {now:%Y-%m-%d %H:%M}Z; run `setu cycle --at "
          f"{now:%Y-%m-%dT%H:%M}:00Z --background-days {args.days}`)")
    return 0


def _cmd_study(args: argparse.Namespace) -> int:
    from .study.runner import DEFAULT_SEEDS, STUDIES, load, render, run_all, write, write_manifest

    if args.render_only:
        # Re-render the report from the JSON already on disk, without rerunning
        # a ten-minute study: for a wording change, not a number change.
        results = load(RESULTS_DIR)
        if not results:
            print("error: no results/study/*.json to render", file=sys.stderr)
            return 2
        (RESULTS_DIR / "STUDY.md").write_text(render(results), encoding="utf-8")
        print(f"wrote {RESULTS_DIR / 'STUDY.md'}")
        return 0
    which = args.only or list(STUDIES)
    from .study import manifest as mf
    # Built before the run: a tree that is clean now describes the code that
    # runs; one that is dirty afterwards only reflects the results being written.
    man = mf.build(command="python -m setu study",
                   fingerprint=None, seeds=args.seeds or DEFAULT_SEEDS)
    fresh = run_all(which=which, nodes=args.nodes, days=args.days,
                    threshold=args.threshold,
                    seeds=args.seeds or DEFAULT_SEEDS,
                    robustness_nodes=args.robustness_nodes)
    # A partial run (`--only`) updates its sections and keeps the others, so the
    # report is never silently reduced to whatever was rerun.
    results = {**load(RESULTS_DIR), **fresh}
    for path in write(results):
        print(f"wrote {path}")
    man["input_fingerprint"] = (results.get("provenance") or {}).get("fingerprint")
    man["command"] = "python -m setu study" + (
        " --only " + " ".join(which) if args.only else "")
    print(f"wrote {write_manifest(man, which)}")
    for issue in mf.problems(man):
        print(f"warning: manifest: {issue}", file=sys.stderr)
    return 0


def _cmd_figures(args: argparse.Namespace) -> int:
    from . import experiments as ex
    from .study import evidence_map, figures, tables
    from .study.runner import load

    results = load(RESULTS_DIR)
    if not results:
        print("error: no results/study/*.json; run `setu study` first", file=sys.stderr)
        return 2
    made = [*tables.write(results, RESULTS_DIR / "tables"),
            *figures.build(results, RESULTS_DIR / "figures"),
            evidence_map.write(RESULTS_DIR, ex.load_all())]
    for path in made:
        print(f"wrote {path}")
    return 0


def _cmd_experiments(args: argparse.Namespace) -> int:
    from . import experiments as ex

    if args.action == "list":
        for row in ex.summary(ex.load_all()):
            print(f"  {row['id']}  {row['status']:<13} {row['registration']:<13} "
                  f"{row['title']}")
        return 0
    checks = ex.verify_all()
    for c in checks:
        mark = {"ok": " ok ", "fail": "FAIL", "skipped": "skip"}[c.status]
        print(f"  [{mark}] {c.experiment} {c.name:<34} {c.detail if c.status != 'ok' else ''}")
    failed = [c for c in checks if c.status == "fail"]
    skipped = [c for c in checks if c.status == "skipped"]
    print(f"\n{len(checks) - len(failed) - len(skipped)} ok, {len(skipped)} skipped, "
          f"{len(failed)} failed")
    return 1 if failed else 0


def _cmd_references(args: argparse.Namespace) -> int:
    from . import references as ref

    entries = ref.load()
    faults = ref.problems(entries)
    for f in faults:
        print(f"  [FAIL] {f}")
    if args.action == "build":
        out = ref.REFERENCES.parent
        (out / "references.bib").write_text(ref.bibtex(entries), encoding="utf-8")
        (out / "REFERENCES.md").write_text(ref.markdown(entries), encoding="utf-8")
        print(f"wrote {out / 'references.bib'} and {out / 'REFERENCES.md'} ({len(entries)} entries)")
    elif args.action == "check":
        docs = [p for p in [ref.ROOT / "README.md", *sorted((ref.ROOT / "docs").glob("*.md"))]]
        res = ref.check_citations(docs, entries)
        for line in res["unresolved"]:
            print(f"  [FAIL] unresolved citation {line}")
            faults.append(line)
        print(f"{len(entries)} entries, {len(res['uncited'])} not cited in the docs")
    else:
        bad = ref.verify_online(entries)
        for b in bad:
            print(f"  [FAIL] {b}")
        faults += bad
        print(f"{len(entries)} entries re-checked against Crossref")
    return 1 if faults else 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from .field.doctor import run_checks, worst

    checks = run_checks(_settings(args))
    marks = {"ok": " ok ", "warn": "warn", "fail": "FAIL"}
    for c in checks:
        print(f"  [{marks[c['status']]}] {c['check']:18s} {c['detail']}")
    verdict = worst(checks)
    print(f"\n{verdict}")
    return 1 if verdict == "fail" else 0


def _cmd_bom(args: argparse.Namespace) -> int:
    table = load_action_table()
    print("Levers available to the response engine:\n")
    for key, lever in table.levers.items():
        hl = "no measured decay" if lever.half_life_min is None else \
            f"{lever.half_life_min:.0f} min half-life"
        dose = "one-shot" if lever.dose_interval_min() is None else \
            f"re-dose every {lever.dose_interval_min():.0f} min"
        print(f"  {key:22s} {lever.label}")
        print(f"  {'':22s} {hl}, {dose}, owner={lever.owner}")
        print(f"  {'':22s} {lever.source}\n")
    print("Gates:", ", ".join(f"{k}={v}" for k, v in table.gates.__dict__.items()))
    print("\nRefusals (things the engine will not be extended to do):")
    for key in table.refusals:
        print(f"  - {key}")
    return 0


def _cmd_sources(args: argparse.Namespace) -> int:
    """Probe every upstream, not just the reference station."""
    from .io.sources import probe

    site = load_site(args.site)
    report = probe(site, HttpCache(), timeout=args.timeout)
    print(json.dumps(report, indent=2))
    if not report.get("probed"):
        # Offline is a supported mode, not a failure - but it did not check
        # anything, so it cannot report the network as healthy either.
        return 0
    return 0 if report.get("reachable") else 1


def _cmd_cache(args: argparse.Namespace) -> int:
    cache = HttpCache()
    if args.prune_age_days is not None or args.prune_bytes is not None:
        removed = cache.prune(
            max_age_seconds=(args.prune_age_days * 86400.0
                             if args.prune_age_days is not None else None),
            max_bytes=args.prune_bytes)
        print(f"pruned {len(removed)} entries")
        for url in removed[:args.show]:
            print(f"  {url}")
        if len(removed) > args.show:
            print(f"  ... and {len(removed) - args.show} more")
    print(json.dumps(cache.stats(), indent=2))
    if args.list:
        for entry in cache.entries()[:args.show]:
            print(f"  {entry['fetched_at_iso']}  {entry['age_seconds'] / 3600:8.1f} h  "
                  f"{entry['url'][:110]}")
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    site = load_site(args.site)
    sigs, window = load_signatures()
    print(json.dumps({
        "site": site.__dict__ | {"naaqs": dict(site.naaqs)},
        "lattice_sites": site.candidate_sites,
        "sources": {k: {"prior": v.prior_weight,
                        "actionable": v.actionable_locally}
                    for k, v in sigs.items()},
        "baseline_window_hours": window,
        "cache": HttpCache().stats(),
    }, indent=2, default=str))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    """Replay the committed run and check that it lands on the same numbers.

    A CI job that runs the pipeline only proves it did not crash. This proves
    the answer did not move, which is the property a reader of `results/` is
    relying on.
    """
    from .report import payload
    from .reproduce import compare, format_value, load_committed, summarise

    path = Path(args.against)
    if not path.exists():
        print(f"error: no committed payload at {path}", file=sys.stderr)
        return 2
    committed = load_committed(path)
    threshold = (args.threshold if args.threshold is not None
                 else float(committed["summary"]["threshold_ugm3"]))
    print(f"[setu] replaying {args.days} days at {threshold:g} ug/m3 and "
          f"comparing against {path}")
    result = run_pipeline(args.site, past_days=args.days,
                          node_limit=args.nodes, verbose=args.verbose,
                          threshold=threshold)
    checks = compare(committed, payload(result))
    width = max(len(check.name) for check in checks)
    for check in checks:
        mark = "ok  " if check.ok else "FAIL"
        print(f"  {mark} {check.name:<{width}}  committed "
              f"{format_value(check.committed, check.tolerance):>22}  fresh "
              f"{format_value(check.fresh, check.tolerance):>22}"
              + (f"  ({check.detail})" if check.detail else ""))
    print()
    print(summarise(checks))
    return 0 if all(check.ok for check in checks) else 1


def _cmd_reproduce(args: argparse.Namespace) -> int:
    """Offline one-shot: verify + experiments + references + figures."""
    from .reproduce import full_reproduce

    return full_reproduce(site=args.site, days=args.days,
                          against=Path(args.against) if args.against else None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="setu",
        description="SETU - source-attributed, evidence-graded trigger for "
                    "urban air quality")
    parser.add_argument("--site", default="rajkot", help="config name under configs/")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="pull the real background and report it")
    p.add_argument("--days", type=int, default=92)
    p.add_argument("--csv", help="also write the joined frame to this path")
    p.set_defaults(func=_cmd_fetch)

    p = sub.add_parser("grid", help="show the node lattice")
    p.add_argument("--show", type=int, default=12)
    p.set_defaults(func=_cmd_grid)

    p = sub.add_parser("probe-upstream",
                       help="report which data sources are reachable")
    p.set_defaults(func=_cmd_probe_upstream)

    p = sub.add_parser("sources", help="probe every upstream and report status")
    p.add_argument("--timeout", type=float, default=8.0)
    p.set_defaults(func=_cmd_sources)

    p = sub.add_parser("cache", help="inspect or prune the HTTP cache")
    p.add_argument("--list", action="store_true", help="list entries, oldest first")
    p.add_argument("--show", type=int, default=10)
    p.add_argument("--prune-age-days", type=float,
                   help="drop entries older than this many days")
    p.add_argument("--prune-bytes", type=int,
                   help="drop the oldest entries until the cache is under this size")
    p.set_defaults(func=_cmd_cache)

    p = sub.add_parser("run", help="full pipeline, writes results/")
    p.add_argument("--days", type=int, default=92)
    p.add_argument("--nodes", type=int)
    p.add_argument("--threshold", type=float,
                   help="override the action level in ug/m3 (default: NAAQS 24h)")
    p.add_argument("--evidence", type=int, default=60,
                   help="how many dispatches to write evidence packs for")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("check", help="fast end-to-end smoke run with headline numbers")
    p.add_argument("--days", type=int, default=45)
    p.add_argument("--nodes", type=int, default=8)
    p.add_argument("--threshold", type=float, default=15.0,
                   help="action level in ug/m3. Defaults to the WHO 24-hour "
                        "guideline rather than the 60 ug/m3 NAAQS limit: in a "
                        "monsoon window Rajkot never approaches the latter, so "
                        "the response layer would legitimately do nothing")
    p.set_defaults(func=_cmd_check)

    p = sub.add_parser(
        "reproduce",
        help="offline one-shot: verify + experiments + references + figures")
    p.add_argument("--days", type=int, default=92)
    p.add_argument("--against", default=str(RESULTS_DIR / "validation.json"))
    p.set_defaults(func=_cmd_reproduce)

    p = sub.add_parser(
        "verify", help="replay the committed run and check the numbers match")
    p.add_argument("--days", type=int, default=92)
    p.add_argument("--nodes", type=int)
    p.add_argument("--threshold", type=float,
                   help="action level in ug/m3. Defaults to the level the "
                        "committed payload was produced at, not to 60: replaying "
                        "a 15 ug/m3 run at the NAAQS limit would compare two "
                        "different experiments and call the difference drift")
    p.add_argument("--against", default=str(RESULTS_DIR / "validation.json"),
                   help="the committed payload to compare against")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("serve", help="run the operator API and dashboard")
    p.add_argument("--field", action="store_true",
                   help="field mode: node ingest, live dispatches, sign-off, "
                        "auth (configured through SETU_* environment variables)")
    p.add_argument("--live", action="store_true",
                   help="field mode plus a background cycle every "
                        "SETU_CYCLE_MINUTES")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090,
                   help="8090, not 3000: that port is taken by Grafana on the "
                        "development machine")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("token", help="manage operator tokens")
    p.add_argument("action", choices=["create", "list", "revoke"])
    p.add_argument("--name")
    p.add_argument("--role", choices=["viewer", "dispatcher", "admin"],
                   default="viewer")
    p.set_defaults(func=_cmd_token)

    p = sub.add_parser("provision-node",
                       help="print the device token for a node id")
    p.add_argument("node")
    p.set_defaults(func=_cmd_provision)

    p = sub.add_parser("cycle", help="run one live cycle over the stored frames")
    p.add_argument("--threshold", type=float)
    p.add_argument("--background-days", type=int, default=14)
    p.add_argument("--at", help="treat this UTC instant as 'now' (replaying a "
                                "seeded store or an archived window)")
    p.set_defaults(func=_cmd_cycle)

    p = sub.add_parser("seed", help="fill the store with simulated node frames")
    p.add_argument("--nodes", type=int, default=8)
    p.add_argument("--hours", type=int, default=96)
    p.add_argument("--days", type=int, default=92)
    p.add_argument("--faults", action="store_true",
                   help="inject one fault per node for the first four nodes: "
                        "reboot loop, outage then batch flood, clock skew, "
                        "stuck vane")
    p.set_defaults(func=_cmd_seed)

    from .study.runner import STUDIES as _STUDIES
    p = sub.add_parser(
        "study", help="calibration cross-validation, ablations, sensitivity and "
                      "seed robustness; writes results/study and results/STUDY.md")
    p.add_argument("--only", nargs="+", choices=list(_STUDIES))
    p.add_argument("--render-only", action="store_true",
                   help="rebuild STUDY.md from the committed JSON, without rerunning")
    p.add_argument("--nodes", type=int, default=16)
    p.add_argument("--days", type=int, default=92)
    p.add_argument("--threshold", type=float, default=15.0)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--robustness-nodes", type=int, default=12)
    p.set_defaults(func=_cmd_study)

    p = sub.add_parser("experiments",
                       help="list or verify the registry of declared experiments")
    p.add_argument("action", choices=["list", "verify"])
    p.set_defaults(func=_cmd_experiments)

    p = sub.add_parser("figures", help="build tables, figures and the evidence map "
                                       "from the committed study results")
    p.set_defaults(func=_cmd_figures)

    p = sub.add_parser("references", help="build, check or re-verify the bibliography")
    p.add_argument("action", choices=["build", "check", "verify"])
    p.set_defaults(func=_cmd_references)

    p = sub.add_parser("doctor", help="check whether this deployment is fit to run")
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser("bom", help="print the lever table and trigger gates")
    p.set_defaults(func=_cmd_bom)

    p = sub.add_parser("config", help="dump resolved configuration")
    p.set_defaults(func=_cmd_config)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except SetuError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
