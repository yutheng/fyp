# Running the self-healing controller in containers

## What runs where

```
 ┌──────────────────────────── VM (host) ─────────────────────────────┐
 │                                                                     │
 │  Mininet (NSFNET)  ── OpenFlow ──►  ONOS  (on the VM, or the        │
 │  stays on the host                  optional "onos" container)      │
 │                                       ▲ REST :8181                  │
 │                    ┌──────────────────┴─────────────────┐           │
 │                    │                                    │           │
 │        [fyp-controller container]          [fyp-dashboard container]│
 │         python3 deploy.py                   python3 dashboard.py    │
 │         (frozen GNN + RL agent)             http://localhost:8050   │
 │                    │                                    ▲           │
 │                    └──► ~/fyp/knowledge  ◄──────────────┘           │
 │                         ~/fyp/models  ~/fyp/results  (volumes)      │
 └─────────────────────────────────────────────────────────────────────┘
```

* **One image** (`fyp-controller`) holds Python, PyTorch (CPU), PyTorch
  Geometric and the project code. It runs as two containers: the AI
  controller and the dashboard.
* **Host networking**: the containers share the VM's network, so the code
  reaches ONOS at `localhost:8181` with no code changes.
* **Volumes**: `models/` (trained model), `knowledge/` (reliability memory,
  decision log, live state, incident recordings, logs) and `results/` stay
  on the VM and are plugged into the containers. Retraining or new runs
  need no rebuild; nothing is lost when a container stops.
* **Mininet stays on the host**: it needs direct access to the kernel's
  networking. In a real deployment it is replaced by physical switches.

## Files (put them in `~/fyp`)

| File | Purpose |
|---|---|
| `Dockerfile` | builds the image (Python 3.10, CPU PyTorch, code) |
| `requirements.txt` | Python packages (pin to your VM's versions) |
| `.dockerignore` | keeps models / knowledge / results out of the image |
| `docker-compose.yml` | the `controller`, `dashboard` (and optional `onos`) services |

## One-time setup on the VM

1. Install Docker and the compose plugin:
   ```bash
   sudo apt update && sudo apt install -y docker.io docker-compose-v2
   sudo usermod -aG docker $USER      # then log out and back in
   ```
2. **Pin the versions to match your training environment** (so the saved
   models load identically):
   ```bash
   pip show torch torch_geometric | grep -E "Name|Version"
   ```
   * put the torch_geometric version in `requirements.txt` (set: 2.7.0)
   * the torch version is the Dockerfile default (set: 2.11.0); pass
     another with `--build-arg TORCH_VERSION=…` (without any `+cu…` part)
   * use the same Python: `python3 --version`, then
     `--build-arg PYTHON_VERSION=3.12` (or 3.10, …)
3. Check your user id (the containers write files as you, not root):
   ```bash
   id -u; id -g          # usually 1000 and 1000
   ```
   If not 1000, export `HOST_UID` / `HOST_GID` before using compose.
4. Build the image (from `~/fyp`):
   ```bash
   docker compose build --build-arg PYTHON_VERSION=3.12   # your Python
   ```

## Running the demos with containers

Same order as before — Mininet first, then the controller:

```bash
# 1. ONOS as usual (or:  docker compose --profile onos up -d onos)
# 2. Mininet as usual (on the host)
# 3. dashboard (background, keeps running between demos)
docker compose up -d dashboard
# 4. AI controller for one demo (Ctrl-C to stop — it saves cleanly)
RUN_LABEL=demo1 docker compose up controller
```

Then run the demo in the Mininet CLI exactly as before
(`py exec(open('./fyp/demo1.py').read(), globals())` …). The demos read the
decision log from `~/fyp/knowledge`, which is the same folder the container
writes to.

Useful commands:

| Task | Command |
|---|---|
| controller in the background | `RUN_LABEL=demo2 docker compose up -d controller` |
| follow its output | `docker compose logs -f controller` |
| stop it (clean shutdown) | `docker compose stop controller` |
| evaluation | dashboard → Evaluate → Run evaluation, or `docker compose run --rm controller python3 evaluate.py precision` |
| rebuild after code changes | `docker compose build` |
| stop everything | `docker compose down` |

## Notes for the report

* The controller integrates with ONOS **only** through its northbound REST
  API, so containerising it needed no code change — the same pattern as
  third-party analytics/AI applications deployed beside an SDN controller.
* Production extensions (future work): ONOS as a 3-node cluster, the AI
  container behind a health check with automatic restart (e.g. Kubernetes),
  streaming telemetry instead of REST polling, and the topology/capacities
  discovered from ONOS instead of `nsfnet.py`.
