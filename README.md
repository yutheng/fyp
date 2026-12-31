# Self-Healing SDN Controller (FYP)

AI-assisted SDN traffic controller and web dashboard for ONOS + Mininet (NSFNET 14-switch topology).

See [containers.md](containers.md) for architecture details.

## Prerequisites

- Docker & Docker Compose
- ONOS running on the host (REST API on port `8181`, with `org.onosproject.fwd` configured with `matchIpv4Address=true` and `matchTcpUdpPorts=true` when `PORT_AWARE = True`)
- Mininet running on the host with the NSFNET topology (`nsfnet.py`)

## Quick Start

1. Clone the repository and configure ONOS credentials:
   ```bash
   git clone https://github.com/yutheng/fyp.git
   cd fyp
   cp .env.example .env
   # Edit .env and set ONOS_URL, ONOS_USER, ONOS_PASS
   chmod 600 .env
   ```

2. Get the Docker image (choose one):
   - **Pull prebuilt image from GHCR (fastest):**
     ```bash
     docker compose pull
     ```
   - **Or build locally from `Dockerfile`:**
     ```bash
     docker compose build
     ```

3. Start the dashboard (`http://localhost:8050`):
   ```bash
   docker compose up -d dashboard
   ```

4. Start the AI controller (inference-only):
   ```bash
   RUN_LABEL=demo1 docker compose up controller
   ```

## Notes

- `.env` is intentionally excluded from Git and Docker builds; copy `.env.example` locally.
- The Docker image uses `network_mode: host` so it reaches ONOS at `localhost:8181`.
- `models/`, `knowledge/`, and `results/` are bind-mounted at runtime so retraining and new logs persist on the host.
- Non-core lab scripts (`start.py`, `eval_traffic.py`, `demo*.py`) still use ONOS's default lab credentials directly; the core controller and dashboard read credentials via `onos_config.py` and `.env`.
