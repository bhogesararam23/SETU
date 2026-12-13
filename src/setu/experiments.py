"""A registry of experiments: declared before they run, checked after.

An experiment record is a YAML file under `experiments/` that fixes, in advance,
the question, the hypotheses and what would falsify each, the unit of
inference, the analysis, and the evidence boundary (what the result will *not*
estimate). `setu experiments verify` then checks the repository against its own
records:

* a record is well formed and its id matches its filename;
* a `measured` record names result files that exist, carry the input
  fingerprint it declared, and state an outcome for every hypothesis;
* an `unrun` record claims no results (a plan must never read as a finding);
* a `prospective` record was committed *before* the commit that first added its
  results, which is what makes it a pre-registration and not a description;
* a `retrospective` record is allowed, labelled as such, and never counted as
  pre-registered: some studies were designed after looking, and saying so is
  cheaper than being found out.

The ordering check needs git history. In a shallow clone it is reported as
skipped, not passed.
"""

from __future__ import annotations

import dataclasses
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

from .errors import SetuError

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DIR = ROOT / "experiments"

STATUSES = ("preregistered", "measured", "unrun")
REGISTRATIONS = ("prospective", "retrospective")
OUTCOMES = ("supported", "falsified", "inconclusive")
ID_RE = re.compile(r"^X\d{3}$")
REQUIRED = ("id", "title", "status", "registration", "question", "hypotheses",
            "unit_of_inference", "analysis", "boundaries", "command")


class RegistryError(SetuError):
    pass


@dataclasses.dataclass(frozen=True)
class Check:
    experiment: str
    name: str
    status: str            # ok | fail | skipped
    detail: str = ""


def load_record(path: Path) -> dict[str, Any]:
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RegistryError(f"{path.name}: unreadable: {exc}") from exc
    if not isinstance(doc, dict):
        raise RegistryError(f"{path.name}: a record is a mapping")
    doc["_path"] = path
    return doc


def load_all(directory: Path = REGISTRY_DIR) -> list[dict[str, Any]]:
    return [load_record(p) for p in sorted(directory.glob("X*.yaml"))]


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                             text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _first_commit(path: Path, root: Path) -> str | None:
    rel = str(path.resolve().relative_to(root.resolve()))
    out = _git(["log", "--diff-filter=A", "--format=%H", "--", rel], root)
    return out.splitlines()[-1] if out else None


def _is_shallow(root: Path) -> bool:
    return _git(["rev-parse", "--is-shallow-repository"], root) != "false"


def _ancestor(a: str, b: str, root: Path) -> bool:
    try:
        subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=root,
                       check=True, capture_output=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def _dig(doc: Any, dotted: str) -> Any:
    for key in dotted.split("."):
        if not isinstance(doc, dict) or key not in doc:
            return None
        doc = doc[key]
    return doc


def verify_record(rec: dict[str, Any], root: Path = ROOT) -> list[Check]:
    eid = str(rec.get("id", rec["_path"].stem))
    out: list[Check] = []

    def add(name: str, ok: bool | None, detail: str = "") -> None:
        out.append(Check(eid, name, "skipped" if ok is None else "ok" if ok else "fail",
                         detail))

    missing = [k for k in REQUIRED if k not in rec]
    add("well_formed", not missing, f"missing {missing}" if missing else "")
    if missing:
        return out
    add("id_matches_file", bool(ID_RE.match(eid)) and rec["_path"].name.startswith(eid + "-"),
        f"{rec['_path'].name} for {eid}")
    add("status_known", rec["status"] in STATUSES and rec["registration"] in REGISTRATIONS,
        f"status={rec['status']} registration={rec['registration']}")
    hyps = rec["hypotheses"]
    shaped = isinstance(hyps, list) and hyps and all(
        isinstance(h, dict) and h.get("id") and h.get("statement") and h.get("falsified_if")
        for h in hyps)
    add("hypotheses_falsifiable", bool(shaped),
        "every hypothesis needs an id, a statement and a falsified_if")
    add("boundaries_stated",
        bool(rec["boundaries"]) and isinstance(rec["boundaries"], list)
        and all(isinstance(b, str) for b in rec["boundaries"]),
        "a list of strings saying what the result will not estimate (quote any item "
        "containing a colon, which YAML reads as a mapping)")

    results = rec.get("results") or []
    if rec["status"] == "unrun":
        add("unrun_claims_nothing", not results and not rec.get("outcomes"),
            "an unrun record must not point at results or outcomes")
        return out
    if rec["status"] == "preregistered":
        add("preregistered_claims_nothing", not results, "no results before it runs")
        return out

    # measured
    files = [root / r for r in results]
    add("results_exist", bool(files) and all(f.exists() and f.stat().st_size > 0 for f in files),
        f"{[str(f.relative_to(root)) for f in files if not f.exists()]} missing"
        if files else "a measured record names its result files")
    want = (rec.get("inputs") or {}).get("fingerprint")
    if want and files and all(f.exists() for f in files):
        # The fingerprint lives in the results, or in a shared provenance file
        # that every study of one input window points at. The provenance file
        # is shared context and is deliberately exempt from the ordering rule
        # below: it is older than any one experiment.
        found = set()
        sources = list(files)
        if rec.get("provenance"):
            sources.append(root / rec["provenance"])
        for f in sources:
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            fp = _dig(doc, "fingerprint") or _dig(doc, "provenance.fingerprint")
            if fp:
                found.add(fp)
        add("fingerprint_matches", want in found,
            f"declared {want}, results carry {sorted(map(str, found))}")
    outcomes = rec.get("outcomes") or {}
    ids = {h["id"] for h in hyps if isinstance(h, dict) and "id" in h}
    add("every_hypothesis_has_an_outcome",
        set(outcomes) == ids and all(
            isinstance(o, dict) and o.get("result") in OUTCOMES and o.get("evidence")
            for o in outcomes.values()),
        f"outcomes for {sorted(outcomes)}, hypotheses {sorted(ids)}")

    if rec["registration"] == "prospective":
        if _is_shallow(root):
            add("registered_before_results", None, "shallow clone: history unavailable")
        else:
            reg = _first_commit(rec["_path"], root)
            res = [_first_commit(f, root) for f in files if f.exists()]
            if not reg or not all(res):
                add("registered_before_results", None, "record or results not yet committed")
            else:
                ok = all(r != reg and _ancestor(reg, r, root) for r in res)
                add("registered_before_results", ok,
                    f"record first committed at {reg[:9]}, results at "
                    f"{[r[:9] for r in res]}")
    else:
        add("retrospective_is_labelled", bool(rec.get("registration_note")),
            "a retrospective record must say why it was written after the fact")
    return out


def verify_all(directory: Path = REGISTRY_DIR, root: Path = ROOT) -> list[Check]:
    records = load_all(directory)
    out: list[Check] = []
    ids = [r.get("id") for r in records]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        out.append(Check("registry", "unique_ids", "fail", f"duplicate {sorted(dup)}"))
    for rec in records:
        out.extend(verify_record(rec, root))
    return out


def summary(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"id": r.get("id", "?"), "status": r.get("status", "?"),
             "registration": r.get("registration", "?"), "title": r.get("title", "")}
            for r in records]
