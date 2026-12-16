"""The service's field surface: node ingest, fleet state, and human sign-off.

Everything under `/api/v1/` belongs here. The older read-only `/api/*` routes
keep describing a completed validation run; these describe what is happening
now.

Two credentials, never interchangeable. A node authenticates with the token
derived from its own id (`X-Device-Token`) and can do exactly one thing:
submit frames about itself. A person authenticates with a bearer token and
holds a role. When no operator tokens are configured the service is in local
research mode: reads are open and sign-off is attributed to `local-console`,
which is why `setu serve` refuses to bind a non-loopback address in that state.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel, Field

from ..field.auth import DeviceAuth, OperatorAuth, Principal, bearer
from ..field.cycle import FieldRunner
from ..field.schema import FrameRejected, parse_frame
from ..field.store import (DECISIONS, IllegalTransition, Store, StoreError,
                           UnknownDispatch)

#: A node flushes its store-and-forward cache in one POST; the firmware keeps
#: 48 batches, so a hundred leaves headroom and bounds the work per request.
MAX_BATCH = 100
MAX_BODY_BYTES = 256 * 1024

LOCAL = Principal("local-console", "dispatcher")


@dataclasses.dataclass
class FieldServices:
    store: Store
    operators: OperatorAuth
    devices: DeviceAuth | None = None
    runner: FieldRunner | None = None
    #: Set to run cycles in the background while the API is up.
    cycle_minutes: float | None = None
    retention_days: float | None = None
    #: (url, secret) of the notification webhook, if configured.
    webhook: tuple[str, str] | None = None

    @property
    def auth_required(self) -> bool:
        return self.operators.configured


class SignoffBody(BaseModel):
    decision: Literal["approved", "rejected", "completed", "cancelled"]
    note: str = Field("", max_length=500)


class IngestResult(BaseModel):
    accepted: int
    duplicates: int
    rejected: list[dict[str, Any]]


def _err(status: int, code: str, detail: str, hint: str | None = None):
    from .server import ApiError
    return ApiError(status, code, detail, hint)


def register(app: FastAPI, svc: FieldServices) -> None:
    def principal(request: Request) -> Principal:
        if not svc.auth_required:
            return LOCAL
        who = svc.operators.authenticate(bearer(request.headers.get("authorization")))
        if who is None:
            raise _err(401, "unauthorized", "a valid operator token is required",
                       "Send `Authorization: Bearer <token>`; ask an admin to "
                       "issue one with `setu token create`.")
        return who

    def need(role: str):
        def dep(who: Principal = Depends(principal)) -> Principal:
            if not who.allows(role):
                raise _err(403, "forbidden",
                           f"this needs the {role} role; you hold {who.role}")
            return who
        return dep

    # ---------------------------------------------------------------- ingest
    @app.post("/api/v1/ingest", response_model=IngestResult, tags=["field"],
              summary="Submit frames from a node",
              responses={401: {"description": "Missing or wrong device token."}})
    async def ingest(request: Request):
        if svc.devices is None:
            raise _err(503, "ingest_disabled", "this deployment takes no frames",
                       "Set SETU_DEVICE_SECRET to enable device ingest.")
        token = request.headers.get("x-device-token")
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            raise _err(413, "too_large", f"body exceeds {MAX_BODY_BYTES} bytes")
        try:
            import json
            doc = json.loads(raw)
        except ValueError:
            raise _err(400, "bad_json", "body is not valid JSON")
        frames = doc["frames"] if isinstance(doc, dict) and "frames" in doc else [doc]
        if not isinstance(frames, list) or not 0 < len(frames) <= MAX_BATCH:
            raise _err(400, "bad_batch", f"send 1..{MAX_BATCH} frames")

        accepted = duplicates = 0
        rejected: list[dict[str, Any]] = []
        authenticated = False
        for i, item in enumerate(frames):
            node = item.get("node") if isinstance(item, dict) else None
            if not isinstance(node, str) or not svc.devices.verify(node, token):
                rejected.append({"index": i, "code": "forbidden_node",
                                 "detail": "token does not match this node"})
                continue
            authenticated = True
            try:
                frame = parse_frame(item)
            except FrameRejected as exc:
                rejected.append({"index": i, "code": exc.code,
                                 "detail": exc.detail})
                continue
            if svc.store.add_frame(frame):
                accepted += 1
            else:
                duplicates += 1
        if not authenticated:
            # Nothing in the request proved who sent it. Say so once, with no
            # per-frame detail that would help someone guess a node id.
            raise _err(401, "unauthorized", "device token rejected")
        return IngestResult(accepted=accepted, duplicates=duplicates,
                            rejected=rejected)

    # ----------------------------------------------------------------- fleet
    @app.get("/api/v1/fleet", tags=["field"], summary="Every node and its state")
    def fleet(_: Principal = Depends(need("viewer"))):
        nodes = svc.store.node_status()
        from ..field.faults import by_node, detect
        faults = by_node(detect(svc.store))
        for node in nodes:
            node["faults"] = faults.get(node["node"], [])
        return {"nodes": nodes,
                "online": sum(1 for n in nodes if n["online"]),
                "total": len(nodes)}

    @app.get("/api/v1/cycle", tags=["field"],
             summary="The last live cycle and what it did")
    def cycle(_: Principal = Depends(need("viewer"))):
        last = svc.store.last_cycle()
        if last is None:
            raise _err(404, "no_cycle", "no live cycle has run yet",
                       "Start the service with --live, or run `setu cycle`.")
        return last

    # ------------------------------------------------------------ dispatches
    @app.get("/api/v1/dispatches", tags=["field"],
             summary="Live dispatches, highest priority first")
    def dispatches(status: Literal["pending", "approved", "rejected",
                                   "completed", "cancelled"] | None = None,
                   limit: int = 100, _: Principal = Depends(need("viewer"))):
        if not 1 <= limit <= 500:
            raise _err(422, "invalid_request", "limit must be 1..500")
        rows = svc.store.dispatches(status, limit)
        return {"count": len(rows), "dispatches": rows}

    @app.get("/api/v1/dispatches/{dispatch_id}", tags=["field"],
             summary="One dispatch with its evidence and sign-offs")
    def one(dispatch_id: str, _: Principal = Depends(need("viewer"))):
        try:
            return svc.store.dispatch(dispatch_id)
        except UnknownDispatch as exc:
            raise _err(404, "dispatch_not_found", str(exc))

    @app.post("/api/v1/dispatches/{dispatch_id}/signoff", tags=["field"],
              summary="Record a human decision on a dispatch")
    def signoff(dispatch_id: str, body: SignoffBody,
                who: Principal = Depends(need("dispatcher"))):
        try:
            return svc.store.sign_off(dispatch_id, who.name, body.decision,
                                      body.note)
        except UnknownDispatch as exc:
            raise _err(404, "dispatch_not_found", str(exc))
        except IllegalTransition as exc:
            raise _err(409, "illegal_transition", str(exc),
                       f"Allowed decisions: {', '.join(DECISIONS)}.")
        except StoreError as exc:
            raise _err(422, "invalid_request", str(exc))

    @app.get("/api/v1/audit", tags=["field"],
             summary="The audit trail, newest first")
    def audit(limit: int = 100, _: Principal = Depends(need("admin"))):
        return {"events": svc.store.audit_log(min(max(limit, 1), 1000))}

    @app.get("/api/v1/me", tags=["field"], summary="Who the service thinks you are")
    def me(who: Principal = Depends(principal)):
        return {"name": who.name, "role": who.role,
                "auth_required": svc.auth_required}
