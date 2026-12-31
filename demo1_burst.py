#!/usr/bin/env python3
"""
demo1_burst.py  —  KNOWN BURSTY SERVICE (in the service TABLE)
                   -> the controller RECOGNISES it and HOLDS

Traffic: h2 -> h8 over ONE hop, the direct link s2->s8 (15 Mbps).
ONE persistent TCP connection to port 5002 sends a chunk that RAMPS UP
(1 Mbps 4 s -> 4 Mbps 4 s -> 9 Mbps 11 s = 19 s), then is silent 9 s,
repeating — like a video player fetching chunks. The ramp makes the link
RISE over several polls, which is what the proactive detector needs (a
short flat burst never builds the score and raises no warning at all).

Why it is "known": flow_monitor.py SERVICE_TABLE has
    ("192.168.1.8/32", "tcp", 5002, "video")
so the connection is classified by its SERVER ADDRESS + PORT as "video".
The table rule for video (CLASS_PATIENCE['video'] = 5) says: on a
PROACTIVE warning, wait up to 5 polls (~10 s) before rerouting — a video
chunk normally ends by itself within that time (the patience also covers
ONOS's ~5 s link-statistics delay).

EXPECTED (deploy terminal, deploy started with BEHAVIOUR_ACT=1):
    [Plan]  h2→h8 [tcp 4xxxx→5002] | s2→s8
    [Class] h2→h8 [tcp 4xxxx→5002] → service h2→h8 [tcp :5002] = video
    [Hold ⏸] h2→h8 [tcp ...→5002]: video service (service table) —
             warning is likely a burst, waiting instead of rerouting
             (1 of max 5 polls)
    ... the burst ends, the warning clears -> NO [Reroute] of h2→h8.

SETUP
  * flow_monitor.py: PORT_AWARE = True, and the h8 row in SERVICE_TABLE
  * start deploy with holds ON:   BEHAVIOUR_ACT=1 python3 deploy.py

RUN (Mininet CLI, started from your HOME folder, file in ~/fyp):
    mininet> py exec(open('./fyp/demo1_burst.py').read(), globals())
    mininet> py run_demo(net)
    ... watch deploy 1-2 min ...
    mininet> py stop_demo(net)

The hosts run THIS file (./fyp/demo1_burst.py) as the sender/receiver:
    python3 /home/<you>/fyp/demo1_burst.py sink  PORT
    python3 /home/<you>/fyp/demo1_burst.py burst DST_IP PORT OFF SECS PROFILE
If nothing appears in deploy, check  /tmp/burst5002.log  /tmp/sink5002.log

TUNING
  * a [Reroute ⚠️] (reactive) of h2→h8 / evaluate shows "MISSED" at
    ~0.85+  -> the chunk top is too high for this link: lower the top
    step (9 -> 8.5). Reactive is never held (the link is already full).
  * no warning at all -> lengthen the top step ((9, 11) -> (9, 13)) or
    restart deploy right before the demo (the FIRST chunks look most
    unusual to the detector). Keep the top step <= 9 Mbps.
"""

import os
import socket
import sys
import time

SRC, DST   = 2, 8     # one hop: s2 -> s8
PORT       = 5002     # IN the service table as "video"
# Each burst RAMPS UP (Mbps, seconds) so the link keeps RISING over
# several polls — the proactive score needs a sustained rise; a flat short
# burst looks like one high sample and never triggers a warning.
# s2->s8 is 15 Mbps and MEASURES ~16% above the iperf setting (headers):
# the old 12 Mbps top step read 0.93 — past the 0.85 line, so it was
# flagged REACTIVE, which is never held -> the video flow got rerouted and
# evaluate.py scored "missed". The top step must stay at/below ~0.70
# measured (above 0.70 a link with a low score is also reactive):
#     9 Mbps x 1.16 / 15 = ~0.70.
# Shape chosen by replaying parser.py's congestion score (ONOS ~5 s stats,
# x1.16 header factor), 20 different ONOS timings:
#     1/4/9 Mbps (4 s, 4 s, 11 s) + 9 s off: a warning in 20/20 timings
#     (2-6 warning polls per run), each at most 3 polls long (< video
#     patience 5 -> held), never reactive. The low start makes the jump
#     to 9 Mbps stand out more, and the longer top step lets ONOS's 5 s
#     average reach it — so the score passes 0.40 reliably.
#     (2/5/9 x 4/4/9 s: no warning in 3/20 timings — happened on the VM;
#      old 4/8/12: max 0.93, reactive in every timing)
RAMP       = [(1, 4), (4, 4), (9, 11)]     # a 19 s chunk
OFF_S      = 9        # seconds silent (keep < 10 = RL rule idle_timeout)
DURATION_S = 140      # 5 chunks (each chunk + silence = 28 s)

# where this file is, relative to the folder Mininet was started from
SCRIPT  = os.path.abspath('./fyp/demo1_burst.py')
# matches only the sender/receiver processes ("demo1_burst.py sink|burst")
PATTERN = r"demo1_burst\.py (sink|burst)"


# ---------------- host-side programs ----------------

def sink(port):
    """Accept connections and discard the data."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('0.0.0.0', port))
    srv.listen(4)
    while True:
        conn, _ = srv.accept()
        try:
            while conn.recv(65536):
                pass
        finally:
            conn.close()


def burst(dst_ip, port, off_s, duration, profile):
    """
    ONE TCP connection, repeating: send each (mbps, seconds) step of
    `profile` in turn (the rising chunk), then stay silent off_s seconds.
    """
    sock = socket.create_connection((dst_ip, port))
    chunk = b'x' * 16384
    end = time.time() + duration
    while time.time() < end:
        for mbps, secs in profile:
            bytes_per_s = mbps * 1e6 / 8
            t0, sent = time.time(), 0
            while time.time() - t0 < secs:
                sock.sendall(chunk)
                sent += len(chunk)
                ahead = sent / bytes_per_s - (time.time() - t0)
                if ahead > 0:
                    time.sleep(ahead)
        time.sleep(off_s)
    sock.close()


def _profile_str(profile):
    return ','.join(f"{m}:{s}" for m, s in profile)


def _parse_profile(spec):
    """'3:3,6:3,9:3,12:3' -> [(3.0, 3.0), ...]"""
    return [tuple(float(x) for x in step.split(':'))
            for step in spec.split(',')]


# ---------------- mininet driver ----------------

def _ip(h):
    return f"192.168.1.{h}"


def run_demo(net):
    if not os.path.exists(SCRIPT):
        print(f">>> ⚠️  {SCRIPT} not found. Start Mininet from the folder "
              f"that contains fyp/, or edit SCRIPT at the top of this file.")
        return
    hs, hd = net.get(f"h{SRC}"), net.get(f"h{DST}")
    print("\n===== KNOWN BURSTY SERVICE (table: video) =====")
    on_s = sum(sec for _, sec in RAMP)
    print(f">>> h{SRC} -> h{DST}:{PORT} over s{SRC}->s{DST}  chunk ramps "
          f"{' -> '.join(str(m) for m, _ in RAMP)} Mbps over {on_s}s, "
          f"then {OFF_S}s silent, repeating")
    print(">>> expected: [Class] ... = video, then [Hold ⏸] ... video "
          "service (service table) ... waiting instead of rerouting — and "
          "NO reroute of this flow")
    hd.cmd(f"python3 {SCRIPT} sink {PORT} > /tmp/sink{PORT}.log 2>&1 &")
    time.sleep(1)
    hs.cmd(f"python3 {SCRIPT} burst {_ip(DST)} {PORT} {OFF_S} "
           f"{DURATION_S} {_profile_str(RAMP)} > /tmp/burst{PORT}.log 2>&1 &")
    time.sleep(2)
    if hs.cmd(f"pgrep -f '{PATTERN}'").strip():
        print(">>> sender running ✅")
    else:
        print(f">>> ⚠️  sender NOT running — see /tmp/burst{PORT}.log:")
        print(hs.cmd(f"cat /tmp/burst{PORT}.log"))
    print(">>> stop with: py stop_demo(net)")


def stop_demo(net):
    for h in (SRC, DST):
        net.get(f"h{h}").cmd(f"pkill -f '{PATTERN}'")
    print(">>> stopped. Wait ~30 s before the next demo (old rules expire).")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == 'sink':
        sink(int(sys.argv[2]))
    elif len(sys.argv) >= 7 and sys.argv[1] == 'burst':
        burst(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]),
              float(sys.argv[5]), _parse_profile(sys.argv[6]))
    else:
        print(__doc__)
