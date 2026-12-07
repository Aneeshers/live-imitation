"""Learner server shared by every method: robot connections, the episode store, automatic normalization, checkpoints.

A method file defines an Algorithm with:
  Algorithm(spec, norm, args)           spec: the actor's hello (rate, chunk, execute, bounds, ...); norm: statistics
  .add(name, ep)                        a committed episode (episode.load output)
  .infer(request, arrays) -> (actions, reply)
  .train_block() -> metrics or None     one block of updates (None: not enough data yet)
  .state() / .restore(state)            pytrees for flax.serialization
  .freeze / .residual(request, arrays)  optional requests (learner/residual.py) -> (reply, arrays); the hello lists
                                        the ones the method has
and calls server.main(Algorithm, parser).

Nothing is trained or served from a trained model before the normalization exists: it is computed once from the
human rows of the first --autonorm successful episodes, and until then the actor keeps every episode human.
"""
import argparse
import gc
import json
import sys
import os
import socket
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from flax import serialization

import wire
from episode import load, save_bytes
from safety import per_arm

ROOT = Path(__file__).resolve().parents[1]
METHOD_OPS = ('freeze', 'residual')


def statistics(episodes):
    """Mean/std of the joint positions and actions of complete human rows.

    The std is floored at 0.1 rad / 5 mm: a joint that hardly moved in these demos but moves later would otherwise be
    hundreds of std away, far outside what the sampler can produce (+-8 std), and the policy for that arm breaks."""
    q = np.concatenate([e['qpos'][e['human'] & e['complete']] for e in episodes]).astype(np.float64)
    a = np.concatenate([e['action'][e['human'] & e['complete']] for e in episodes]).astype(np.float64)
    floor = per_arm(.1, .005, q.shape[1])
    for j in np.flatnonzero(a.std(0) < floor):
        print('autonorm: joint %d moved little in these demos (std %.4f): using %.3f' % (j, a.std(0)[j], floor[j]),
              flush=True)
    return {k: dict(mean=x.mean(0).tolist(), std=np.maximum(x.std(0), floor).tolist())
            for k, x in (('qpos', q), ('action', a))}


class Server:
    def __init__(self, Algorithm, args):
        self.Algorithm, self.args = Algorithm, args
        self.run = Path(args.run)
        (self.run / 'episodes').mkdir(parents=True, exist_ok=True)
        self.token = os.environ['LI_TOKEN']
        assert self.token, 'empty LI_TOKEN'
        self.algo, self.starting = None, False
        self.spec = json.loads((self.run / 'spec.json').read_text()) if (self.run / 'spec.json').exists() else None
        self.ledger = [json.loads(l) for l in open(self.run / 'episodes.jsonl')] if (self.run / 'episodes.jsonl').exists() else []
        self.lock, self.save_lock = threading.Lock(), threading.Lock()
        self.status = dict(blocks=0)
        self.last_infer = 0.

    def hello(self, h):
        spec = {k: h[k] for k in ('rate', 'chunk', 'execute', 'prefetch', 'dim', 'image_shape', 'bounds', 'step',
                                  'accel_limits', 'cameras')}
        with self.lock:
            if self.spec is None:
                self.spec = spec
                (self.run / 'spec.json').write_text(json.dumps(spec, indent=1))
            if spec != self.spec:
                raise ValueError('robot settings differ from this run: ' + str(self.run / 'spec.json'))
            if not self.starting and (self.run / 'norm.json').exists():
                self.starting = True
                threading.Thread(target=self.start, args=(json.loads((self.run / 'norm.json').read_text()),)).start()
            else:
                self.autonorm()   # a run started from copied episodes
        return self.state()

    def state(self):
        return dict(ready=self.algo is not None, episodes=len(self.ledger), autonorm=self.args.autonorm,
                    status=self.status, ops=[op for op in METHOD_OPS if hasattr(self.Algorithm, op)])

    def start(self, norm):
        """Build (and compile) the learner while episodes keep arriving; it takes over once it has all of them."""
        algo = self.Algorithm(self.spec, norm, self.args)
        if (self.run / 'checkpoint.msgpack').exists():
            algo.restore(serialization.msgpack_restore((self.run / 'checkpoint.msgpack').read_bytes()))
            print('restored', self.run / 'checkpoint.msgpack', flush=True)
        with self.lock:
            for e in self.ledger:
                algo.add(e['file'], load(self.run / 'episodes' / e['file']))
            self.algo = algo
        # a full collection scans the whole startup heap and stalls every thread, inference too, for ~300 ms
        gc.collect()
        gc.freeze()
        print('training', flush=True)
        self.train()

    def episode(self, h, arrays):
        with self.lock:
            name = '%06d.hdf5' % len(self.ledger)
            save_bytes(self.run / 'episodes' / name, arrays['file'].tobytes())
            ep = load(self.run / 'episodes' / name)
            entry = dict(file=name, outcome=h['outcome'], replay_of=h['replay_of'], rows=len(ep['qpos']),
                         human=float(ep['human'].mean()))
            self.ledger.append(entry)
            with open(self.run / 'episodes.jsonl', 'a') as f:
                f.write(json.dumps(entry) + '\n')
            if self.algo is not None:
                self.algo.add(name, ep)
            else:
                self.autonorm()
        return self.state()

    def autonorm(self):
        if self.starting:
            return
        # human demonstrations only: an accepted replay repeats its demonstration's trajectory
        usable = [load(self.run / 'episodes' / e['file']) for e in self.ledger
                  if e['outcome'] == 'success' and e['replay_of'] < 0]
        usable = [e for e in usable if (e['human'] & e['complete']).sum() >= 10]
        if len(usable) >= self.args.autonorm:
            norm = statistics(usable[:self.args.autonorm])
            (self.run / 'norm.json').write_text(json.dumps(norm, indent=1))
            print('automatic normalization from %d episodes' % self.args.autonorm, flush=True)
            self.starting = True
            threading.Thread(target=self.start, args=(norm,)).start()

    def train(self):
        last_save = time.time()
        while True:
            metrics = self.algo.train_block()
            if metrics is None:
                time.sleep(.2)
                continue
            self.status = dict(metrics, blocks=self.status['blocks'] + 1)
            if self.status['blocks'] % 50 == 0:
                print(' '.join('%s=%.4g' % kv for kv in sorted(self.status.items())), flush=True)
            # checkpoints hold the GIL for seconds: only while the robot is not waiting for chunks
            if time.time() - last_save > self.args.save_every and time.monotonic() - self.last_infer > 2:
                self.save()
                last_save = time.time()

    def save(self):
        with self.save_lock:
            tmp = self.run / 'checkpoint.tmp'
            tmp.write_bytes(serialization.msgpack_serialize(self.algo.state()))
            os.replace(tmp, self.run / 'checkpoint.msgpack')

    def handle(self, sock):
        h, _ = wire.recv(sock)
        if h.get('token') != self.token:
            return
        wire.send(sock, self.hello(h))
        while True:
            h, arrays = wire.recv(sock)
            op = h['op']
            if op == 'infer':
                self.last_infer = time.monotonic()
                if self.algo is None:
                    wire.send(sock, dict(error='no normalization yet'))
                    continue
                t = time.monotonic()
                actions, reply = self.algo.infer(h, arrays)
                wire.send(sock, dict(reply, id=h['id'], status=self.status, learner_ms=1000 * (time.monotonic() - t)),
                          dict(actions=actions))
            elif op == 'episode':
                wire.send(sock, self.episode(h, arrays))
            elif op in METHOD_OPS:
                wire.send(sock, *getattr(self.algo, op)(h, arrays))
            elif op == 'status':
                wire.send(sock, self.state())
            elif op in ('save', 'quit'):
                if self.algo is not None:
                    self.save()
                wire.send(sock, dict(saved=self.algo is not None))
                if op == 'quit':
                    print('the robot quit: checkpoint saved, learner exits', flush=True)
                    os._exit(0)

    def serve(self):
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', self.args.port))
        listener.listen()
        print('listening on 127.0.0.1:%d, run %s' % (self.args.port, self.run), flush=True)
        while True:
            sock, _ = listener.accept()
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.connection, args=(sock,), daemon=True).start()

    def connection(self, sock):
        try:
            self.handle(sock)
        except ConnectionError:
            print('robot disconnected', flush=True)
            sock.close()


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='run directory (episodes, normalization, checkpoint)')
    p.add_argument('--port', type=int, default=8299)
    p.add_argument('--autonorm', type=int, default=10, help='successful demos that set the normalization')
    p.add_argument('--save-every', type=float, default=300., help='seconds between checkpoints')
    p.add_argument('--seed', type=int, default=0)
    return p


def main(Algorithm, p):
    def crash(a):
        # a failed training or connection thread must take the learner down, so the robot sees it
        traceback.print_exception(a.exc_type, a.exc_value, a.exc_traceback)
        os._exit(1)
    threading.excepthook = crash
    sys.setswitchinterval(5e-4)   # the connection threads get the GIL back from the training threads sooner
    Server(Algorithm, p.parse_args()).serve()
