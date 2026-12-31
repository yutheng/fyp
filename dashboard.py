#!/usr/bin/env python3
# dashboard.py — web dashboard for the self-healing SDN controller
#
#   python3 dashboard.py            then open  http://localhost:8050
#
# Pages (one page, three tabs):
#   Topology  — live NSFNET map: link load / alarms, down links, flow paths
#   Warnings  — live feed: plan, reroute (fault/degraded/reactive/proactive),
#               hold, quiet, link down/up
#   Incidents — replay saved recordings of reroutes / link failures
#   Evaluate  — runs `evaluate.py precision` and shows the main result,
#               plus the LOG EVIDENCE behind each decision (show_evidence.py)
# plus a connection panel (ONOS reachable? deploy running? model loaded?)
#
# It only READS: knowledge/live/ (written by deploy.py every poll),
# results/precision.csv (evaluate.py) and ONOS's REST API. It never
# changes routing, so it can be started/stopped at any time.
#
# No extra packages needed (Python standard library only).
# Settings via environment variables:
#   ONOS_URL   (default http://localhost:8181)
#   ONOS_USER / ONOS_PASS (required; via env or .env)
#   DASH_PORT  (default 8050)

import base64
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from onos_config import get_onos_auth, get_onos_url

HERE      = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR  = os.path.join(HERE, 'knowledge', 'live')
INC_DIR   = os.path.join(HERE, 'knowledge', 'incidents')
RESULTS   = os.path.join(HERE, 'results', 'precision.csv')
PAGE      = os.path.join(HERE, 'dashboard.html')
ONOS_URL  = get_onos_url()
ONOS_AUTH = get_onos_auth()
PORT      = int(os.environ.get('DASH_PORT', '8050'))
STALE_S   = 10      # deploy counts as "running" if state.json is newer


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _onos(path):
    tok = base64.b64encode(f"{ONOS_AUTH[0]}:{ONOS_AUTH[1]}".encode()).decode()
    req = urllib.request.Request(f"{ONOS_URL}/onos/v1/{path}",
                                 headers={"Authorization": f"Basic {tok}"})
    with urllib.request.urlopen(req, timeout=3) as r:
        return json.load(r)


# ----------------------------------------------------------------------
# API
# ----------------------------------------------------------------------

def api_state():
    st = _read_json(os.path.join(LIVE_DIR, 'state.json'))
    if st is None:
        return {'available': False}
    st['available'] = True
    st['age_s'] = round(time.time() - st.get('t', 0), 1)
    st['live'] = st['age_s'] < STALE_S
    return st


def api_events(after):
    out = []
    try:
        with open(os.path.join(LIVE_DIR, 'events.jsonl')) as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get('seq', 0) > after:
                    out.append(ev)
    except OSError:
        pass
    return {'events': out[-500:]}


def api_connection():
    info = {'onos_url': ONOS_URL, 'onos_ok': False, 'devices': None,
            'devices_up': None, 'links': None, 'links_up': None,
            'onos_error': None}
    try:
        devs = _onos('devices').get('devices', [])
        lks  = _onos('links').get('links', [])
        info['devices'] = len(devs)
        info['devices_up'] = sum(1 for d in devs if d.get('available'))
        info['links'] = len(lks)
        info['links_up'] = sum(1 for l in lks
                               if l.get('state', 'ACTIVE') == 'ACTIVE')
        info['onos_ok'] = True
    except Exception as e:
        info['onos_error'] = str(e)
    st = api_state()
    info['deploy_live'] = bool(st.get('live'))
    info['deploy_age_s'] = st.get('age_s')
    info['run'] = st.get('run')
    info['settings'] = st.get('settings', {})
    models = os.path.join(HERE, 'models')
    try:
        info['models'] = sorted(f for f in os.listdir(models)
                                if f.endswith('.pth'))
    except OSError:
        info['models'] = []
    try:
        sys.path.insert(0, HERE)
        from nsfnet import LINK_CAPACITY_MAP
        info['topology'] = {
            'name': 'NSFNET (nsfnet.py)',
            'switches': len({d for e in LINK_CAPACITY_MAP for d in e}),
            'links': len(LINK_CAPACITY_MAP) // 2,
        }
    except Exception:
        info['topology'] = None
    return info


_inc_cache = {}


def api_incidents():
    """Saved incident recordings (newest first), metadata only."""
    out = []
    try:
        names = [n for n in os.listdir(INC_DIR) if n.endswith('.json')]
    except OSError:
        return {'incidents': []}
    for n in names:
        p = os.path.join(INC_DIR, n)
        try:
            mt = os.path.getmtime(p)
        except OSError:
            continue
        meta = _inc_cache.get(n)
        if not meta or meta[0] != mt:
            d = _read_json(p)
            if not d:
                continue
            ev = d.get('event', {})
            meta = (mt, {'id': d.get('id', n[:-5]), 'run': d.get('run'),
                         'event': ev, 'frames': len(d.get('frames', [])),
                         'at': d.get('at', 0)})
            _inc_cache[n] = meta
        out.append(meta[1])
    out.sort(key=lambda m: m['event'].get('t', 0), reverse=True)
    return {'incidents': out}


def api_incident(iid):
    safe = os.path.basename(iid)
    d = _read_json(os.path.join(INC_DIR, safe + '.json'))
    return d or {'error': 'not found'}


def _read_results():
    rows = []
    try:
        with open(RESULTS) as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return None
    return {'rows': rows,
            'mtime': os.path.getmtime(RESULTS)}


def api_eval(run=False, only=''):
    out = {'output': None}
    if run:
        cmd = [sys.executable, os.path.join(HERE, 'evaluate.py'), 'precision']
        cmd += [p for p in only.split(',') if p]
        try:
            res = subprocess.run(cmd, cwd=HERE, capture_output=True,
                                 text=True, timeout=120)
            out['output'] = res.stdout + (res.stderr or '')
            out['returncode'] = res.returncode
        except Exception as e:
            out['output'] = f"could not run evaluate.py: {e}"
            out['returncode'] = -1
    out['results'] = _read_results()
    return out


def api_evidence(runs=''):
    """Log evidence per decision (show_evidence.py --json). runs: comma-
    separated run names; '' = the presented runs; 'all' = every run."""
    cmd = [sys.executable, os.path.join(HERE, 'show_evidence.py'), '--json']
    cmd += [p for p in runs.split(',') if p]
    try:
        res = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                             timeout=60)
        return json.loads(res.stdout)
    except Exception as e:
        return {'runs': [], 'error': f"could not run show_evidence.py: {e}"}


# ----------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj):
        self._send(200, json.dumps(obj, ensure_ascii=False),
                   'application/json; charset=utf-8')

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ('/', '/index.html'):
                with open(PAGE, 'rb') as f:
                    self._send(200, f.read(), 'text/html; charset=utf-8')
            elif u.path == '/api/state':
                self._json(api_state())
            elif u.path == '/api/events':
                self._json(api_events(int(q.get('after', ['0'])[0])))
            elif u.path == '/api/connection':
                self._json(api_connection())
            elif u.path == '/api/incidents':
                self._json(api_incidents())
            elif u.path == '/api/incident':
                self._json(api_incident(q.get('id', [''])[0]))
            elif u.path == '/api/evidence':
                self._json(api_evidence(q.get('runs', [''])[0]))
            elif u.path == '/api/eval':
                self._json(api_eval(run=q.get('run', ['0'])[0] == '1',
                                    only=q.get('only', [''])[0]))
            else:
                self._send(404, 'not found', 'text/plain')
        except Exception as e:
            self._send(500, f"error: {e}", 'text/plain')

    def log_message(self, *args):
        pass                                   # keep the terminal quiet


def main():
    srv = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
    print(f"[Dashboard] http://localhost:{PORT}   (ONOS: {ONOS_URL})")
    print("[Dashboard] reading knowledge/live/ (start deploy.py for live "
          "data). Ctrl-C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[Dashboard] stopped")


if __name__ == '__main__':
    main()
