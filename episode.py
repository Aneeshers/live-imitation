"""Episode recording (actor) and reading (learner).

One row per control tick: the observation at the tick, the action executed over the following tick, and who acted.
Human rows have no position command, so their action is the next measured position. Policy and replay rows store the
command that was sent. A takeover or hand-back starts a new segment; training windows never cross segments.
Policy decisions (one per inference that was executed) are stored with the exact observation the learner saw; a
policy row's `plan` is the id of the decision whose command it executed.
"""
import io
import os
from pathlib import Path

import h5py
import numpy as np

SOURCES = ('policy', 'human', 'replay')


class Episode:
    def __init__(self, number, rate):
        self.number, self.rate = number, rate
        self.rows, self.decisions, self.events = [], [], []
        self.segment = 0
        self.pending = None

    def begin(self, sample, source, command=None, base=None, plan=-1):
        self.pending = dict(sample=sample, source=source, command=command, base=base, plan=plan)

    def finish(self, sample, interrupted=False):
        if self.pending is None:
            return
        p, self.pending = self.pending, None
        s = p['sample']
        dt = sample['time'] - s['time']
        action = sample['qpos'] if p['source'] == 'human' else p['command']
        nan = np.full_like(s['qpos'], np.nan)
        self.rows.append(dict(
            time=s['time'], image=s['image'], qpos=s['qpos'], qvel=s['qvel'], action=np.asarray(action, np.float32),
            source=SOURCES.index(p['source']), segment=self.segment, plan=p['plan'],
            complete=not interrupted and .75 / self.rate <= dt <= 1.25 / self.rate,
            base=nan if p['base'] is None else np.asarray(p['base'], np.float32)))
        self.last = sample

    def boundary(self, sample, event):
        self.finish(sample, interrupted=True)
        self.events.append((sample['time'], event))
        self.segment += 1

    def decision(self, sample, delay, committed, ident, smoothing, goal):
        self.decisions.append(dict(id=ident, row=len(self.rows), delay=delay, image=sample['image'], qpos=sample['qpos'],
                                   committed=np.asarray(committed, np.float32), smoothing=smoothing, goal=goal))

    def executed(self, ident, commands, latency, wire):
        for d in self.decisions:
            if d['id'] == ident:
                d.update(actions=np.asarray(commands, np.float32), latency=latency, wire=wire)

    def human_fraction(self):
        return np.mean([r['source'] != 0 for r in self.rows]) if self.rows else 0.

    def to_bytes(self, outcome, replay_of=-1):
        buf = io.BytesIO()
        with h5py.File(buf, 'w') as f:
            f.attrs.update(number=self.number, outcome=outcome, rate=self.rate, replay_of=replay_of)
            for k in self.rows[0]:
                v = np.asarray([r[k] for r in self.rows])
                f.create_dataset('rows/' + k, data=v, **({'compression': 'lzf'} if k == 'image' else {}))
            f['final/image'] = self.last['image']
            f['final/qpos'] = self.last['qpos']
            plans = {r['plan'] for r in self.rows}
            done = [d for d in self.decisions if d['id'] in plans]
            f.attrs['decisions'] = len(done)
            for k in ('id', 'row', 'delay', 'image', 'qpos', 'committed', 'actions', 'latency', 'wire', 'smoothing', 'goal'):
                if done:
                    f.create_dataset('decisions/' + k, data=np.asarray([d[k] for d in done]))
            f['events'] = np.asarray([t for t, _ in self.events], np.float64)
            f.attrs['event_names'] = [e for _, e in self.events]
        return buf.getvalue()


def save_bytes(path, data):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def load(path):
    with h5py.File(path, 'r') as f:
        ep = {k: f['rows/' + k][:] for k in f['rows']}
        ep.update(final_image=f['final/image'][:], final_qpos=f['final/qpos'][:], attrs=dict(f.attrs))
        ep['decisions'] = {k: f['decisions/' + k][:] for k in f['decisions']} if 'decisions' in f else {}
    ep['human'] = ep['source'] != SOURCES.index('policy')
    ep['segment_end'] = segment_ends(ep['segment'])
    return ep


def segment_ends(segment):
    """end[i] = one past the last row of row i's segment."""
    n = len(segment)
    end = np.empty(n, np.int64)
    for i in reversed(range(n)):
        end[i] = i + 1 if i == n - 1 or segment[i] != segment[i + 1] else end[i + 1]
    return end


def action_windows(ep, starts, H):
    """(len(starts), H, D) action chunks from each start row, padded with the segment's last action, and a valid mask
    that is 0 on padding and on rows with an irregular tick."""
    end = ep['segment_end']
    idx = np.minimum(starts[:, None] + np.arange(H)[None], end[starts, None] - 1)
    valid = (starts[:, None] + np.arange(H)[None] < end[starts, None]) & ep['complete'][idx]
    return ep['action'][idx], valid.astype(np.float32)
