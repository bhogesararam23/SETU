/* The Field tab: live fleet, live dispatches, and the human sign-off.
 *
 * Kept apart from app.js because it talks to a different API (`/api/v1/`) with
 * different failure modes: it needs a credential, it writes, and a 404 here
 * means "not a field deployment", not "no run". Every value from the server is
 * placed as text, never parsed as markup.
 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const KEY = "setu_token";

  function headers(json) {
    const h = { Accept: "application/json" };
    const token = sessionStorage.getItem(KEY);
    if (token) h.Authorization = `Bearer ${token}`;
    if (json) h["Content-Type"] = "application/json";
    return h;
  }

  async function call(path, options) {
    const res = await fetch(path, { cache: "no-store", ...options });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(body.detail && typeof body.detail === "string"
        ? body.detail : `${res.status} ${path}`);
      err.status = res.status;
      err.code = body.code || "http_error";
      err.hint = body.hint || "";
      throw err;
    }
    return body;
  }

  function cell(text, cls) {
    const td = document.createElement("td");
    td.textContent = text == null ? "n/a" : String(text);
    if (cls) td.className = cls;
    return td;
  }

  function age(seconds) {
    if (seconds == null) return "n/a";
    if (seconds < 90) return `${seconds} s ago`;
    if (seconds < 5400) return `${Math.round(seconds / 60)} min ago`;
    if (seconds < 172800) return `${(seconds / 3600).toFixed(1)} h ago`;
    return `${(seconds / 86400).toFixed(1)} d ago`;
  }

  function showError(err) {
    const box = $("field-error");
    box.hidden = false;
    box.textContent = "";
    const strong = document.createElement("strong");
    strong.textContent = `${err.code || "error"}: `;
    box.append(strong, document.createTextNode(err.message));
    if (err.hint) box.append(document.createElement("br"), document.createTextNode(err.hint));
  }

  function clearError() { const b = $("field-error"); b.hidden = true; b.textContent = ""; }

  function facts(dl, pairs) {
    dl.textContent = "";
    for (const [k, v] of pairs) {
      const dt = document.createElement("dt"); dt.textContent = k;
      const dd = document.createElement("dd"); dd.textContent = v == null ? "n/a" : v;
      dl.append(dt, dd);
    }
  }

  async function loadWho() {
    try {
      const me = await call("/api/v1/me", { headers: headers() });
      $("field-who").textContent = me.auth_required
        ? `Signed in as ${me.name} (${me.role})` : "Local mode: no token needed";
      return me;
    } catch (err) {
      $("field-who").textContent = err.status === 401 ? "A valid token is needed."
        : err.status === 404 ? "This service is not running in field mode." : err.message;
      throw err;
    }
  }

  async function loadCycle() {
    const dl = $("field-cycle");
    try {
      const c = await call("/api/v1/cycle", { headers: headers() });
      facts(dl, [
        ["Last cycle", c.at],
        ["Result", c.failed ? `FAILED: ${c.error}` : "ok"],
        ["Nodes reporting", c.nodes_reporting],
        ["New dispatches", c.new_dispatches],
        ["Background", c.background && c.background.available
          ? `through ${c.background.end}` : "unavailable"],
        ["Warnings", (c.warnings || []).join("; ") || "none"],
        ["Duration", c.duration_s == null ? null : `${c.duration_s} s`],
      ]);
    } catch (err) {
      facts(dl, [["Cycle", err.status === 404 ? "none has run yet" : err.message]]);
    }
  }

  async function loadFleet() {
    const body = $("field-fleet").tBodies[0];
    body.textContent = "";
    const fleet = await call("/api/v1/fleet", { headers: headers() });
    $("field-fleet-count").textContent = `${fleet.online} of ${fleet.total} online`;
    if (!fleet.nodes.length) {
      const tr = document.createElement("tr");
      const td = cell("No node has reported yet.");
      td.colSpan = 9; tr.append(td); body.append(tr);
      return;
    }
    for (const n of fleet.nodes) {
      const tr = document.createElement("tr");
      const faults = n.faults || [];
      const faultCell = cell(faults.map((f) => f.fault).join(", ") || "none",
        faults.length ? "bad" : "");
      if (faults.length) faultCell.title = faults.map((f) => f.detail).join("; ");
      tr.append(cell(n.node), cell(n.online ? "online" : "offline", n.online ? "ok" : "bad"),
        cell(age(n.age_seconds)),
        cell(n.battery_mv == null ? null : `${(n.battery_mv / 1000).toFixed(2)} V`),
        cell(n.frames_24h), cell(n.missing_24h), cell(n.flagged_24h),
        cell((n.last_flags || []).join(", ") || "none"), faultCell);
      body.append(tr);
    }
  }

  const NEXT = {
    pending: [["approved", "Approve"], ["rejected", "Reject"], ["cancelled", "Cancel"]],
    approved: [["completed", "Mark done"], ["cancelled", "Cancel"]],
  };

  async function decide(id, decision) {
    const note = decision === "rejected" || decision === "cancelled"
      ? (window.prompt("Reason (kept in the audit trail):") || "") : "";
    if ((decision === "rejected" || decision === "cancelled") && !note.trim()) return;
    try {
      clearError();
      await call(`/api/v1/dispatches/${encodeURIComponent(id)}/signoff`, {
        method: "POST", headers: headers(true),
        body: JSON.stringify({ decision, note }),
      });
      await loadDispatches();
    } catch (err) { showError(err); }
  }

  async function loadDispatches() {
    const status = $("field-status").value;
    const q = status ? `?status=${encodeURIComponent(status)}` : "";
    const body = $("field-dispatches").tBodies[0];
    body.textContent = "";
    const out = await call(`/api/v1/dispatches${q}`, { headers: headers() });
    if (!out.dispatches.length) {
      const tr = document.createElement("tr");
      const td = cell(`No ${status || ""} dispatches.`.replace("  ", " "));
      td.colSpan = 8; tr.append(td); body.append(tr);
      return;
    }
    for (const d of out.dispatches) {
      const ev = d.evidence || {};
      const tr = document.createElement("tr");
      const act = document.createElement("td");
      for (const [decision, label] of NEXT[d.status] || []) {
        const b = document.createElement("button");
        b.type = "button"; b.className = "btn"; b.textContent = label;
        b.addEventListener("click", () => decide(d.id, decision));
        act.append(b, document.createTextNode(" "));
      }
      if (!act.childNodes.length) {
        const last = (d.signoffs || []).slice(-1)[0];
        act.textContent = last ? `${last.decision} by ${last.actor}` : "";
      }
      tr.append(cell(d.id), cell(d.source), cell(d.lever), cell(d.owner),
        cell(Number(d.priority).toFixed(3)),
        cell(ev.trigger_value == null ? null
          : `${Number(ev.trigger_value).toFixed(1)} ± ${Number(ev.trigger_sigma).toFixed(1)}`),
        cell(d.status), act);
      body.append(tr);
    }
  }

  async function refresh() {
    clearError();
    try {
      await loadWho();
      await Promise.all([loadCycle(), loadFleet(), loadDispatches()]);
    } catch (err) {
      if (err.status !== 401 && err.status !== 404) showError(err);
    }
  }

  $("field-auth").addEventListener("submit", (event) => {
    event.preventDefault();
    const v = $("field-token").value.trim();
    if (v) sessionStorage.setItem(KEY, v);
    $("field-token").value = "";
    refresh();
  });
  $("field-forget").addEventListener("click", () => {
    sessionStorage.removeItem(KEY);
    $("field-who").textContent = "Token forgotten.";
  });
  $("field-status").addEventListener("change", () => loadDispatches().catch(showError));
  document.getElementById("tab-field").addEventListener("click", refresh);
  if ((location.hash || "") === "#field") refresh();
  setInterval(() => { if (!document.hidden && !$("panel-field").hidden) refresh(); }, 30000);
})();
