# Deployment

How to run SETU as a service that nodes report to and officers use. The research
pipeline (`setu run`) needs none of this; this is the path for real frames.

**What a deployment is, honestly.** One server process, one SQLite file, one
reverse proxy. It is sized for tens of nodes reporting every five minutes
(about 12,000 frames a day per 40 nodes), not for a national network. Its
attribution model is trained on the digital twin until a field campaign says
otherwise, and every node is calibrated *provisionally* until a co-located
reference series is supplied. [`LIMITATIONS.md`](LIMITATIONS.md) says what that
means for the numbers; the console says it on every dispatch.

## 1. Decide the three secrets

| Secret | What it protects | How to make it |
| --- | --- | --- |
| Device secret | Derives every node's token. Anyone who has it can speak for any node. | `openssl rand -hex 32` |
| Operator tokens | One per person, with a role (`viewer`, `dispatcher`, `admin`). | `setu token create --name asha --role dispatcher` |
| Webhook secret | Lets the receiver of dispatch notices verify they came from you. | `openssl rand -hex 32` |

Operator tokens are shown once and stored only as a hash. Lose one, revoke it
(`setu token revoke --name asha`) and issue another.

## 2. Containers (recommended)

```bash
cd deploy
mkdir -p secrets && openssl rand -hex 32 > secrets/device_secret
$EDITOR Caddyfile                      # your host name
docker compose build
docker compose run --rm setu token create --name you --role admin   # copy the token
docker compose up -d
docker compose exec setu python -m setu doctor
```

The service refuses to start on a routable address with no operator tokens, so
create the first admin before `up`. State (database, models, reference series,
cache) lives in the `setu-state` volume; back that up.

## 3. Without containers

```bash
git clone <this repository> /opt/setu/src
python -m venv /opt/setu/venv
/opt/setu/venv/bin/pip install -r /opt/setu/src/requirements.txt
/opt/setu/venv/bin/pip install --no-deps -e /opt/setu/src   # editable: the service reads configs/ and dashboard/ from the checkout
install -d -o setu -g setu /var/lib/setu /etc/setu
cp deploy/setu.env.example /etc/setu/setu.env     # fill in SETU_DEVICE_SECRET
cp deploy/setu.service /etc/systemd/system/ && systemctl enable --now setu
```

Put any TLS-terminating proxy in front; `deploy/Caddyfile` is the shortest.

## 4. Configuration

All of it is environment variables. Numbers are validated at startup, and a bad
one stops the service with a message instead of failing at the first request.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SETU_SITE` | `rajkot` | Config under `configs/` |
| `SETU_CONFIG_DIR` / `SETU_DASHBOARD_DIR` | the checkout | Keep site configuration or the console elsewhere |
| `SETU_STATE_DIR` | `var` | Database, models, reference series |
| `SETU_DB` | `<state>/setu.db` | Override the database path |
| `SETU_OPERATOR_TOKENS` | `<state>/operators.json` | Operator token file |
| `SETU_DEVICE_SECRET` / `_FILE` | unset | Without it, node ingest is disabled |
| `SETU_ACTION_LEVEL` | `15` | PM2.5 µg/m³ at which a node is armed (WHO 2021 24 h). The Indian 24 h standard is 60; at that level a monsoon window produces no dispatches, which is a finding rather than a fault |
| `SETU_CYCLE_MINUTES` | `15` | How often the live cycle runs |
| `SETU_RETENTION_DAYS` | `90` | Frames older than this are pruned |
| `SETU_WEBHOOK_URL` | unset | https (or loopback) endpoint for dispatch notices |
| `SETU_WEBHOOK_SECRET` / `_FILE` | unset | Required with the URL; 16+ characters |

## 5. Provision a node

```bash
SETU_DEVICE_SECRET=... setu provision-node rajkot-07
```

Put the printed token and the node id in that node's `secrets.h`
([`firmware/README.md`](../firmware/README.md) has the bring-up). The token is a
function of the id, so a captured node cannot report as another. To retire one,
rotate its generation in `DeviceAuth` or rotate the fleet secret.

## 6. Supply a reference

This is the step that turns a provisional number into a calibrated one. Place a
co-located monitor's hourly PM2.5 at `<state>/reference/<node id>.csv`:

```csv
time,pm25
2026-11-01T00:00:00Z,41.2
2026-11-01T01:00:00Z,38.9
```

Times are UTC. After 240 usable overlapping hours the next cycle fits a
calibration model for that node, scores its drift, and the node's dispatches
stop saying `provisional`. Until then, intervals are ±25% (floor 3 µg/m³) and
the uncertainty gate suppresses most borderline triggers, by design.

## 7. Check it

```bash
setu doctor           # Python, dependencies, disk, database, secrets, cycle freshness
curl -s localhost:8090/readyz
```

`setu seed` then `setu cycle --at <instant it prints>` fills a scratch store
with simulated frames so a new install can be exercised before any node exists.
