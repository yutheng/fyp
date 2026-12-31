# live_state.py
#
# Writes what deploy.py is doing RIGHT NOW to files the web dashboard
# (dashboard.py) reads. Output only — it never changes a routing decision,
# and every write is wrapped so a dashboard problem can't stop deploy.
#
#   knowledge/live/state.json   — replaced every poll: links (load, alarm,
#                                 up/down), active flows and their paths
#   knowledge/live/events.jsonl — one line per event, appended as they
#                                 happen: plan, reroute, hold, quiet,
#                                 link down / up. Cleared when deploy starts.
#   knowledge/logs/<run>.log    — everything deploy.py printed (LogTee),
#                                 with times, kept for documentation
#   knowledge/incidents/*.json  — INCIDENT RECORDINGS, kept permanently:
#                                 for every reroute / link down, the map a
#                                 few polls BEFORE, at, and AFTER it, so the
#                                 dashboard can replay it later (e.g. show a
#                                 successful demo in the presentation).

import collections
import copy
import json
import os
import time

PRE_POLLS  = 4      # polls recorded before an incident (~8 s)
POST_POLLS = 6      # polls recorded from the incident on (~12 s)
RECORD     = ('reroute', 'link_down')


class LiveState:
    def __init__(self, path='./knowledge/live/', run='', settings=None):
        self.path = path
        self.run = run
        self.settings = settings or {}
        self.seq = 0
        self._down = set()          # links reported down last poll
        self._frames = collections.deque(maxlen=PRE_POLLS)  # recent states
        self._recording = []        # incidents still collecting frames
        self.inc_dir = os.path.join(os.path.dirname(path.rstrip('/')),
                                    'incidents')
        self.log_source = None      # callable(t_from, t_to) -> log lines
        try:
            os.makedirs(path, exist_ok=True)
            os.makedirs(self.inc_dir, exist_ok=True)
            open(os.path.join(path, 'events.jsonl'), 'w').close()
        except OSError:
            pass

    # ------------------------------------------------------------------
    def event(self, kind, step, text, **extra):
        """kind: plan | reroute | hold | quiet | link_down | link_up |
        decision. text: the same one-line message deploy prints."""
        self.seq += 1
        rec = {'seq': self.seq, 't': round(time.time(), 2), 'step': step,
               'kind': kind, 'text': text}
        rec.update(extra)
        try:
            with open(os.path.join(self.path, 'events.jsonl'), 'a') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        except OSError:
            pass
        if kind in RECORD:
            # start an incident recording: the frames we already have are
            # "before"; the next snapshot (this poll, after the action) is
            # the incident frame, then POST_POLLS-1 more "after" frames
            self._recording.append({'event': rec,
                                    'frames': list(self._frames),
                                    'at': len(self._frames),
                                    'left': POST_POLLS})

    # ------------------------------------------------------------------
    def snapshot(self, step, num_nodes, edge_index, raw_edge, reasons,
                 capacity, flows, flow_mbps):
        """reasons: {edge_idx: reason} as logged (incl. 'quiet');
        flows: {FlowKey: path (node indices)}; flow_mbps: {FlowKey: Mbps}."""
        try:
            links, down_now = [], set()
            for i in range(edge_index.shape[1]):
                u = int(edge_index[0][i]) + 1
                v = int(edge_index[1][i]) + 1
                down = float(raw_edge[i, 5]) > 0.5
                if down:
                    down_now.add((u, v))
                links.append({
                    'u': u, 'v': v,
                    'util': round(float(raw_edge[i, 2]), 3),
                    'tp': round(float(raw_edge[i, 0]), 2),
                    'score': round(float(raw_edge[i, 4]), 3),
                    'cap': round(float(capacity[i]), 1),
                    'reason': 'fault' if down else reasons.get(i, 'none'),
                    'down': down,
                })
            # link up / down events (one per cable, not per direction)
            for kind, changed in (('link_down', down_now - self._down),
                                  ('link_up', self._down - down_now)):
                seen = set()
                for (u, v) in sorted(changed):
                    cable = tuple(sorted((u, v)))
                    if cable in seen:
                        continue
                    seen.add(cable)
                    word = 'DOWN' if kind == 'link_down' else 'UP'
                    self.event(kind, step, f"Link {word}: s{cable[0]}–"
                               f"s{cable[1]}", link=list(cable))
            self._down = down_now

            fl = []
            for key, path in flows.items():
                fl.append({'label': key.label(),
                           'path': [int(n) + 1 for n in path],
                           'mbps': round(float(flow_mbps.get(key, 0.0)), 2)})
            state = {
                'run': self.run, 'step': step, 't': round(time.time(), 2),
                'switches': num_nodes, 'links': links, 'flows': fl,
                'settings': self.settings, 'events_seq': self.seq,
            }
            tmp = os.path.join(self.path, 'state.json.tmp')
            with open(tmp, 'w') as f:
                json.dump(state, f, ensure_ascii=False)
            os.replace(tmp, os.path.join(self.path, 'state.json'))
            self._record(state)
        except Exception as e:                 # never break deploy
            print(f"[Live] snapshot skipped: {e}")

    # ------------------------------------------------------------------
    def _record(self, state):
        """Feed this poll's state to the incident recordings; save the ones
        that are complete to knowledge/incidents/<run>-<seq>.json."""
        frame = copy.deepcopy(state)
        frame.pop('settings', None)
        still = []
        for inc in self._recording:
            inc['frames'].append(frame)
            inc['left'] -= 1
            if inc['left'] > 0:
                still.append(inc)
                continue
            self._save(inc)
        self._recording = still
        self._frames.append(frame)

    def _save(self, inc):
        ev = inc['event']
        name = f"{self.run or 'run'}-{ev['seq']:04d}.json"
        log = []
        if self.log_source and inc['frames']:
            t_from = inc['frames'][0].get('t', ev['t']) - 1
            t_to = inc['frames'][-1].get('t', ev['t']) + 1
            try:
                log = self.log_source(t_from, t_to)
            except Exception:
                log = []
        try:
            with open(os.path.join(self.inc_dir, name), 'w') as f:
                json.dump({'id': name[:-5], 'run': self.run, 'event': ev,
                           'at': inc['at'], 'frames': inc['frames'],
                           'log': log}, f, ensure_ascii=False)
        except OSError:
            pass

    def flush(self):
        """Save incidents still recording (deploy stopping)."""
        for inc in self._recording:
            if inc['frames'][inc['at']:]:
                self._save(inc)
        self._recording = []


class LogTee:
    """Wraps sys.stdout: everything deploy.py prints still goes to the
    terminal, AND is saved with a timestamp to knowledge/logs/<run>.log,
    AND the recent lines are kept in memory so incident recordings can
    include the log lines from their own time window."""

    def __init__(self, stream, keep=600):
        self.stream = stream
        self.lines = collections.deque(maxlen=keep)   # (time, text)
        self._buf = ''
        self._file = None
        self._pending = []
        self.path = None

    def write(self, s):
        self.stream.write(s)
        self._buf += s
        while '\n' in self._buf:
            line, self._buf = self._buf.split('\n', 1)
            self._line(line)
        return len(s)

    def _line(self, line):
        t = time.time()
        self.lines.append((t, line))
        rec = f"{time.strftime('%H:%M:%S', time.localtime(t))}  {line}\n"
        if self._file:
            try:
                self._file.write(rec)
                self._file.flush()
            except OSError:
                pass
        else:
            self._pending.append(rec)

    def open(self, path):
        """Start saving to `path` (lines printed before are written too)."""
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._file = open(path, 'a')
            self._file.writelines(self._pending)
            self._file.flush()
            self.path = path
        except OSError:
            self._file = None
        self._pending = []

    def between(self, t_from, t_to):
        return [f"{time.strftime('%H:%M:%S', time.localtime(t))}  {l}"
                for t, l in list(self.lines) if t_from <= t <= t_to]

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return self.stream.isatty()

    def __getattr__(self, name):          # encoding, fileno, ...
        return getattr(self.stream, name)
