# start.py
#
# Strategy: keep org.onosproject.fwd ACTIVE
# -----------------------------------------
# fwd handles all traffic including ARP and
# unknown pairs. RL rules use priority=50000
# which beats fwd's 40001, so RL paths take
# precedence for specific src-dst pairs while
# fwd remains the fallback for everything else.
#
# This means:
# - iperf traffic flows immediately via fwd
# - RL overrides fwd for its specific pairs
# - No timing dependency between start.py
#   and train.py
# - ARP always works regardless of RL state
#
# HOW TO USE
# ----------
# Terminal 1:
#   sudo docker start onos
#
# Terminal 2:
#   sudo python3 start.py
#
# Terminal 3 (after "Now run train.py"):
#   python3 train.py

import time
import threading
import requests

from mininet.net   import Mininet
from mininet.node  import RemoteController, OVSSwitch
from mininet.link  import TCLink
from mininet.log   import setLogLevel
from mininet.cli   import CLI
from nsfnet        import nsfnet
from traffic       import TrafficGenerator

ONOS_URL  = "http://localhost:8181/onos/v1"
ONOS_AUTH = ("onos", "rocks")


def wait_for_onos(timeout=60):
    """Block until ONOS REST API is reachable."""
    print("[Start] Waiting for ONOS REST API...")
    start = time.time()
    while time.time() - start < timeout:
        try:
            resp = requests.get(
                f"{ONOS_URL}/devices",
                auth=ONOS_AUTH,
                timeout=3
            )
            if resp.status_code == 200:
                print("[Start] ONOS ready ✅")
                return True
        except Exception:
            pass
        time.sleep(2)
    print("[Start] ONOS not reachable ❌")
    return False


def discover_all_hosts(net):
    """
    Ping all host pairs so ONOS learns all 14
    host locations via ARP.

    fwd is active so ARP packets are forwarded
    and ONOS sees all hosts.
    """
    print("[Start] Discovering all hosts "
          "(ping sweep)...")
    for i in range(1, 15):
        src = net.get(f'h{i}')
        for j in range(1, 15):
            if i != j:
                src.cmd(
                    f'ping -c1 -W1 '
                    f'192.168.1.{j} '
                    f'> /dev/null 2>&1 &'
                )

    print("[Start] Waiting 15s for host "
          "discovery...")
    time.sleep(15)

    try:
        hosts = requests.get(
            f"{ONOS_URL}/hosts",
            auth=ONOS_AUTH,
            timeout=3
        ).json().get('hosts', [])
        print(f"[Start] ONOS discovered "
              f"{len(hosts)}/14 hosts ✅")
    except Exception:
        print("[Start] Could not verify hosts")


def start():
    setLogLevel('info')

    # ---- Step 1 — wait for ONOS ----
    if not wait_for_onos():
        print("[Start] Aborting — ONOS not ready")
        return

    # ---- Step 2 — build network ----
    topo = nsfnet()
    net  = Mininet(
        topo        = topo,
        controller  = RemoteController(
            'c0',
            ip   = '127.0.0.1',
            port = 6653
        ),
        switch      = OVSSwitch,
        link        = TCLink,
        autoSetMacs = False
    )

    net.start()
    print("[Start] Mininet started ✅")

    # ---- Step 3 — set OpenFlow13 ----
    for sw in net.switches:
        sw.cmd(
            f'ovs-vsctl set bridge {sw.name} '
            f'protocols=OpenFlow13'
        )
    print("[Start] OpenFlow13 set ✅")

    # ---- Step 4 — wait for switch discovery ----
    print("[Start] Waiting for switches (15s)...")
    time.sleep(15)

    try:
        devices = requests.get(
            f"{ONOS_URL}/devices",
            auth=ONOS_AUTH,
            timeout=3
        ).json().get('devices', [])
        switches = [
            d for d in devices
            if d.get('type') == 'SWITCH'
        ]
        print(f"[Start] {len(switches)}/14 "
              f"switches connected")
    except Exception:
        pass

    # ---- Step 5 — discover all hosts ----
    # fwd is active so ARP works
    discover_all_hosts(net)

    # NOTE: fwd stays active intentionally
    # RL rules use priority=50000 > fwd's 40001
    # so RL paths always win for specific pairs
    print("[Start] fwd app remains active — "
          "RL rules use priority=50000 to "
          "override ✅")

    # ---- Step 6 — start traffic ----
    gen = TrafficGenerator(net)
    t   = threading.Thread(
        target = gen.run,
        daemon = True
    )
    t.start()
    print("[Start] Traffic generator started ✅")
    print("\n[Start] Now run: python3 train.py\n")

    # ---- Step 7 — keep network alive ----
    try:
        CLI(net)
    finally:
        print("[Start] Stopping...")
        gen._stop_all()
        net.stop()
        print("[Start] Network stopped ✅")


if __name__ == '__main__':
    start()
