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
#   DASH_HOST  (default 127.0.0.1; non-loopback requires DASH_USER/DASH_PASS)
#   DASH_PORT  (default 8050)
#   DASH_USER / DASH_PASS (optional separate dashboard login; never ONOS_PASS)
#   DASH_COOKIE_SECURE=1  (set when served behind an HTTPS reverse proxy)

import base64
import csv
import hmac
import html
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
from http.cookies import SimpleCookie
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
HOST      = os.environ.get('DASH_HOST', '127.0.0.1').strip() or '127.0.0.1'
PORT      = int(os.environ.get('DASH_PORT', '8050'))
DASH_USER = os.environ.get('DASH_USER', '').strip()
DASH_PASS = os.environ.get('DASH_PASS', '')
COOKIE_SECURE = os.environ.get('DASH_COOKIE_SECURE', '0') == '1'
AUTH_ENABLED  = bool(DASH_USER or DASH_PASS)
SESSION_COOKIE = 'dash_session'
SESSION_TTL_S  = 2 * 3600   # 2 hours
FAIL_WINDOW_S  = 60
MAX_FAILS      = 5
STALE_S   = 10      # deploy counts as "running" if state.json is newer

_AUTH_LOCK = threading.Lock()
_SESSIONS  = {}     # token -> (username, expires_at)
_FAILS     = {}     # client_ip -> [timestamps]

_LOGIN_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sign in · Proactive Self-Healing SDN</title>
<style>
  :root{--bg:#f4f6fa;--panel:#fff;--line:#dfe4ec;--ink:#1b2430;--ink2:#5b6778;--accent:#2563eb;--err:#b91c1c}
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;
       background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:20px}
  .box{width:min(360px,100%);background:var(--panel);border:1px solid var(--line);border-radius:14px;
       padding:26px 24px;box-shadow:0 10px 30px rgba(15,23,42,.06)}
  h1{margin:0 0 6px;font-size:19px}
  .sub{margin:0 0 18px;color:var(--ink2);font-size:13px}
  label{display:block;font-size:12.5px;font-weight:600;margin:12px 0 5px}
  input{width:100%;padding:9px 11px;border:1px solid var(--line);border-radius:8px;font:inherit;outline:none}
  input:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(37,99,235,.12)}
  button{width:100%;margin-top:18px;padding:10px;border:0;border-radius:8px;background:var(--accent);
         color:#fff;font:inherit;font-weight:600;cursor:pointer}
  button:hover{filter:brightness(.95)}
  .err{margin:0 0 12px;padding:9px 11px;border-radius:8px;background:#fef2f2;border:1px solid #fecaca;
       color:var(--err);font-size:13px}
</style>
</head>
<body>
  <form class="box" method="POST" action="/login" autocomplete="on">
    <h1>Proactive Self-Healing SDN</h1>
    <p class="sub">Sign in to access the dashboard.</p>
    __ERR__
    <label for="u">Username</label>
    <input id="u" name="username" type="text" required autofocus autocomplete="username">
    <label for="p">Password</label>
    <input id="p" name="password" type="password" required autocomplete="current-password">
    <button type="submit">Sign in</button>
  </form>
</body>
</html>"""


def _validate_auth_config():
    """Fail closed on unsafe host/credential combinations."""
    is_loopback = HOST.lower() in ('127.0.0.1', 'localhost', '::1')
    if AUTH_ENABLED and not (DASH_USER and DASH_PASS):
        raise SystemExit(
            "[Dashboard] ERROR: Set BOTH DASH_USER and DASH_PASS (not just one)."
        )
    if AUTH_ENABLED and hmac.compare_digest(
            DASH_PASS.encode('utf-8'), ONOS_AUTH[1].encode('utf-8')):
        raise SystemExit(
            "[Dashboard] ERROR: DASH_PASS must NOT be the same as ONOS_PASS. "
            "Choose a separate dashboard password."
        )
    if not is_loopback and not AUTH_ENABLED:
        raise SystemExit(
            f"[Dashboard] ERROR: Refusing to bind to {HOST} without authentication. "
            "Keep DASH_HOST=127.0.0.1 for local-only use, or set separate "
            "DASH_USER and DASH_PASS in .env."
        )


def _check_creds(user, pw):
    u_ok = hmac.compare_digest(user.encode('utf-8'), DASH_USER.encode('utf-8'))
    p_ok = hmac.compare_digest(pw.encode('utf-8'), DASH_PASS.encode('utf-8'))
    return u_ok and p_ok


def _rate_limited(ip):
    now = time.time()
    with _AUTH_LOCK:
        hits = [t for t in _FAILS.get(ip, ()) if now - t < FAIL_WINDOW_S]
        if hits:
            _FAILS[ip] = hits
        else:
            _FAILS.pop(ip, None)
        return len(hits) >= MAX_FAILS


def _record_fail(ip):
    now = time.time()
    with _AUTH_LOCK:
        hits = [t for t in _FAILS.get(ip, ()) if now - t < FAIL_WINDOW_S]
        hits.append(now)
        _FAILS[ip] = hits


def _clear_fails(ip):
    with _AUTH_LOCK:
        _FAILS.pop(ip, None)


def _create_session(user):
    tok = secrets.token_urlsafe(32)
    exp = time.time() + SESSION_TTL_S
    with _AUTH_LOCK:
        _SESSIONS[tok] = (user, exp)
    return tok


def _get_session(cookie_header):
    if not cookie_header:
        return None, None
    c = SimpleCookie()
    try:
        c.load(cookie_header)
    except Exception:
        return None, None
    morsel = c.get(SESSION_COOKIE)
    if not morsel or not morsel.value:
        return None, None
    tok = morsel.value
    now = time.time()
    with _AUTH_LOCK:
        expired = [k for k, (_, e) in _SESSIONS.items() if e <= now]
        for k in expired:
            _SESSIONS.pop(k, None)
        rec = _SESSIONS.get(tok)
        if not rec:
            return None, None
        return tok, rec[0]


def _delete_session(tok):
    if tok:
        with _AUTH_LOCK:
            _SESSIONS.pop(tok, None)


def _cookie_str(tok, max_age=SESSION_TTL_S):
    parts = [
        f"{SESSION_COOKIE}={tok}",
        "Path=/",
        "HttpOnly",
        "SameSite=Strict",
        f"Max-Age={max_age}",
    ]
    if COOKIE_SECURE:
        parts.append("Secure")
    return "; ".join(parts)


def _render_login(err=''):
    block = f'<div class="err">{html.escape(err)}</div>' if err else ''
    return _LOGIN_HTML.replace('__ERR__', block)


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
    def _send(self, code, body, ctype, extra_headers=None):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _redirect(self, location, code=302, extra_headers=None):
        hdrs = [('Location', location)]
        if extra_headers:
            hdrs.extend(extra_headers)
        self._send(code, b'', 'text/plain', extra_headers=hdrs)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False),
                   'application/json; charset=utf-8')

    def _auth_user(self):
        if not AUTH_ENABLED:
            return None, None, True
        tok, user = _get_session(self.headers.get('Cookie'))
        return tok, user, user is not None

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            tok, user, ok = self._auth_user()
            if u.path == '/login':
                if not AUTH_ENABLED or ok:
                    self._redirect('/')
                else:
                    self._send(200, _render_login(), 'text/html; charset=utf-8')
                return
            if u.path in ('/', '/index.html'):
                if not ok:
                    self._redirect('/login')
                    return
                with open(PAGE, 'rb') as f:
                    self._send(200, f.read(), 'text/html; charset=utf-8')
            elif u.path.startswith('/api/'):
                if not ok:
                    self._json({'error': 'authentication required'}, code=401)
                    return
                if u.path == '/api/auth':
                    self._json({'enabled': AUTH_ENABLED, 'user': user})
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
            else:
                self._send(404, 'not found', 'text/plain')
        except Exception as e:
            self._send(500, f"error: {e}", 'text/plain')

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == '/logout':
            tok, _ = _get_session(self.headers.get('Cookie'))
            _delete_session(tok)
            self._redirect('/login', code=303,
                           extra_headers=[('Set-Cookie', _cookie_str('', max_age=0))])
            return
        if u.path != '/login':
            self._send(404, 'not found', 'text/plain')
            return
        if not AUTH_ENABLED:
            self._redirect('/', code=303)
            return
        ip = self.client_address[0] if self.client_address else 'unknown'
        if _rate_limited(ip):
            self._send(429, _render_login(
                'Too many failed attempts. Please wait a minute and try again.'),
                'text/html; charset=utf-8')
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            length = -1
        if length < 0 or length > 4096:
            self._send(400, 'bad request', 'text/plain')
            return
        raw = self.rfile.read(length).decode('utf-8', errors='replace')
        form = parse_qs(raw, keep_blank_values=True)
        username = (form.get('username', [''])[0]).strip()
        password = form.get('password', [''])[0]
        if _check_creds(username, password):
            _clear_fails(ip)
            tok = _create_session(username)
            self._redirect('/', code=303,
                           extra_headers=[('Set-Cookie', _cookie_str(tok))])
        else:
            _record_fail(ip)
            self._send(401, _render_login('Invalid username or password.'),
                       'text/html; charset=utf-8')

    def log_message(self, *args):
        pass                                   # keep the terminal quiet


def main():
    _validate_auth_config()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    mode = f"login ON ({DASH_USER}, {SESSION_TTL_S // 3600}h session)" if AUTH_ENABLED else "login OFF (local only)"
    print(f"[Dashboard] http://{HOST}:{PORT}   [{mode}]   (ONOS: {ONOS_URL})")
    print("[Dashboard] reading knowledge/live/ (start deploy.py for live "
          "data). Ctrl-C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[Dashboard] stopped")


if __name__ == '__main__':
    main()
