"""Tell a person that a dispatch needs them.

A dispatch nobody reads is a dispatch that did not happen, so delivery is a
queue, not a call: the row is written with the dispatch, delivery retries with
exponential backoff, and an abandoned row stays visible. The body is signed
with HMAC-SHA256 so the receiver can tell a real notice from a forged one.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
from datetime import datetime, timedelta, timezone
from typing import Callable
from urllib.parse import urlparse

from ..errors import ConfigError
from .store import Store

log = logging.getLogger("setu.field")

SIGNATURE_HEADER = "X-Setu-Signature"
MAX_BACKOFF = timedelta(hours=6)


def sign(secret: str, body: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body.encode(),
                                hashlib.sha256).hexdigest()


def verify_signature(secret: str, body: str, header: str | None) -> bool:
    """For the receiving side, and for tests: constant-time comparison."""
    return bool(header) and hmac.compare_digest(sign(secret, body), header)


def validate_url(url: str) -> str:
    """Refuse a webhook that is not HTTPS, unless it is loopback.

    A plain-HTTP webhook to a routable host would send operational data in the
    clear; one pointed at a link-local address is how a notifier becomes an
    SSRF probe of the host it runs on.
    """
    u = urlparse(url)
    if u.scheme not in {"http", "https"} or not u.hostname:
        raise ConfigError(f"webhook url {url!r} is not an http(s) url")
    host = u.hostname
    loopback = host in {"localhost"}
    try:
        ip = ipaddress.ip_address(host)
        loopback = ip.is_loopback
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise ConfigError(f"webhook host {host} is not a routable address")
    except ValueError:
        pass
    if u.scheme != "https" and not loopback:
        raise ConfigError("webhook must use https unless it targets loopback")
    return url


def deliver_due(store: Store, url: str, secret: str, *,
                post: Callable | None = None, now: datetime | None = None,
                timeout: float = 10.0) -> dict[str, int]:
    """Attempt every due delivery once. Never raises on a delivery failure."""
    if post is None:
        import requests
        post = requests.post
    now = now or datetime.now(timezone.utc)
    sent = failed = 0
    for row in store.due_outbox(now):
        body = row["body"]
        try:
            resp = post(url, data=body.encode(), timeout=timeout,
                        headers={"Content-Type": "application/json",
                                 SIGNATURE_HEADER: sign(secret, body),
                                 "X-Setu-Delivery": str(row["id"])})
            ok = 200 <= resp.status_code < 300
            err = f"http {resp.status_code}"
        except Exception as exc:  # noqa: BLE001 - network failures are the norm
            ok, err = False, f"{type(exc).__name__}: {exc}"
        if ok:
            store.mark_delivered(row["id"])
            sent += 1
        else:
            wait = min(timedelta(minutes=2 ** row["attempts"]), MAX_BACKOFF)
            store.mark_failed(row["id"], err, now + wait)
            failed += 1
            log.warning("webhook delivery %s failed (%s); retry in %s",
                        row["id"], err, wait)
    return {"sent": sent, "failed": failed}
