# onos_config.py — central ONOS URL and credential loader.
#
# Reads ONOS_URL, ONOS_USER, and ONOS_PASS from environment variables
# (or from a local .env file next to this script when running outside
# Docker). Process environment variables always take precedence.
#
# Fails loudly if ONOS_USER or ONOS_PASS is missing so no default
# password is ever hardcoded in source code.

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_ENV_PATH = os.path.join(_HERE, '.env')
_DOTENV_LOADED = False


def _load_dotenv(path=_ENV_PATH):
    """Minimal stdlib .env loader (no python-dotenv dependency)."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith('#'):
                    continue
                if line.startswith('export '):
                    line = line[7:].strip()
                if '=' not in line:
                    continue
                key, val = line.split('=', 1)
                key = key.strip()
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                    val = val[1:-1]
                if key:
                    os.environ.setdefault(key, val)
    except OSError:
        pass


def get_onos_url(onos_ip=None):
    """Base ONOS origin without trailing /onos/v1, e.g. http://localhost:8181."""
    _load_dotenv()
    if onos_ip:
        return f"http://{onos_ip}:8181"
    url = os.environ.get('ONOS_URL', 'http://localhost:8181').strip().rstrip('/')
    if url.endswith('/onos/v1'):
        url = url[:-len('/onos/v1')].rstrip('/')
    return url


def get_onos_api_url(onos_ip=None):
    """ONOS REST v1 base URL, e.g. http://localhost:8181/onos/v1."""
    return f"{get_onos_url(onos_ip)}/onos/v1"


def get_onos_auth():
    """Return (username, password) from env/.env or raise RuntimeError."""
    _load_dotenv()
    user = os.environ.get('ONOS_USER', '').strip()
    pw = os.environ.get('ONOS_PASS', '')
    if not user or not pw:
        missing = [
            name for name, val in (('ONOS_USER', user), ('ONOS_PASS', pw))
            if not val
        ]
        raise RuntimeError(
            f"Missing required ONOS credential(s): {', '.join(missing)}. "
            f"Copy .env.example to .env and fill in your credentials, or "
            f"export ONOS_USER and ONOS_PASS before starting."
        )
    return (user, pw)


def get_onos_config(onos_ip=None):
    """Return (api_base_url, (username, password))."""
    return get_onos_api_url(onos_ip), get_onos_auth()
