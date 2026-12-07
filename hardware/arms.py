"""Trossen WidowX-AI arms. One thread per arm owns its controller connection, reads telemetry and runs the watchdogs.

Joint vector: per arm (rig order, left first) 6 joint angles (rad) and the jaw opening (m). Any error in an arm thread,
and close(), idles that arm (motors off); the next call on Arms then idles the other arms too and raises.
"""
import queue
import threading
import time

import numpy as np
import trossen_arm as ta

STALE = .25                  # s without a new telemetry frame
STREAM_TIMEOUT = .3          # s without a target while streaming
HEARTBEAT = dict(idle=np.inf, float=.3, stream=.3, move=.3, hold=5.)
HOLD_TOLERANCE = np.array([.05] * 6 + [.01])   # a hold target must already be (nearly) reached: hold() never moves
RAD_PER_S, ARRIVED, ALREADY_THERE = .22, .05, .02


def vector(q):
    return ta.VectorDouble(np.asarray(q, float).tolist())


class Arm:
    def __init__(self, name, ip):
        self.name, self.ip = name, ip
        self.error, self.mode, self.beat, self.frame = None, 'idle', time.monotonic(), None
        self.commands, self.stop, self.ready = queue.Queue(), threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        if not self.ready.wait(10):
            raise RuntimeError(name + ' arm: no connection in 10 s')
        if self.error:
            raise RuntimeError(self.error)

    def send(self, command, *args):
        done = threading.Event()
        self.commands.put((command, args, done))
        return done

    def _run(self):
        d = ta.TrossenArmDriver()
        try:
            # False: a controller fault from an earlier session is reported, not cleared.
            d.configure(ta.Model.wxai_v0, ta.StandardEndEffector.wxai_v0_base, self.ip, False, 5.)
            d.set_all_modes(ta.Mode.idle)
            self.bounds = np.array([[l.position_min, l.position_max] for l in d.get_joint_limits()])
            self._poll(d)
            self.ready.set()
            while not self.stop.is_set():
                self._poll(d)
                try:
                    command, args, done = self.commands.get_nowait()
                except queue.Empty:
                    time.sleep(.002)
                    continue
                getattr(self, '_' + command)(d, *args)
                done.set()   # a failed command never sets it: the caller sees self.error instead
        except Exception as e:
            self.error = '%s arm: %s' % (self.name, e)
        finally:
            self.mode = 'idle'
            self.ready.set()
            if d.get_is_configured():
                d.set_all_modes(ta.Mode.idle)
                d.cleanup()

    def _poll(self, d):
        out, now = d.get_robot_output(), time.monotonic()
        frame = (out.header.id, out.header.timestamp)
        if frame != self.frame:
            q = np.array(out.joint.all.positions, np.float32)
            v = np.array(out.joint.all.velocities, np.float32)
            if not (np.isfinite(q).all() and np.isfinite(v).all()):
                raise RuntimeError('invalid telemetry')
            self.frame, self.latest = frame, (q, v, now)
        if now - self.latest[2] > STALE:
            raise RuntimeError('telemetry stale for %.2f s' % (now - self.latest[2]))
        if now - self.beat > HEARTBEAT[self.mode]:
            raise RuntimeError('no heartbeat for %.2f s while %s' % (now - self.beat, self.mode))
        if self.mode == 'stream' and now > self.deadline:
            raise RuntimeError('no target for %.2f s while streaming' % STREAM_TIMEOUT)
        if self.mode == 'move' and self.stop.is_set():
            raise RuntimeError('closed during a move')

    def _wait(self, d, duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            self._poll(d)
            time.sleep(.005)

    def _enter(self, mode):
        self.mode, self.beat = mode, time.monotonic()

    def _check(self, q):
        if not (np.isfinite(q).all() and (q >= self.bounds[:, 0]).all() and (q <= self.bounds[:, 1]).all()):
            raise RuntimeError('target outside the joint limits: %s' % np.round(q, 4).tolist())

    def _float(self, d):
        d.set_all_modes(ta.Mode.external_effort)
        d.set_all_external_efforts(vector(np.zeros(7)), 0., False)
        self._enter('float')

    def _hold(self, d, q):
        self._poll(d)
        # a hand-guided arm can rest just past a limit (jaw pushed open): hold the nearest pose inside the limits
        q = np.clip(self.latest[0], self.bounds[:, 0], self.bounds[:, 1]) if q is None else q
        self._check(q)
        if (np.abs(q - self.latest[0]) > HOLD_TOLERANCE).any():
            raise RuntimeError('hold target %s is not the measured pose' % np.round(q, 4).tolist())
        d.set_all_modes(ta.Mode.position)
        d.set_all_positions(vector(q), .3, False)
        self._enter('hold')

    def _target(self, d, q, goal_time):
        self._check(q)
        if self.mode == 'idle':
            raise RuntimeError('target while idle')
        if self.mode != 'stream':
            d.set_all_modes(ta.Mode.position)
            self._enter('stream')
        d.set_all_positions(vector(q), goal_time, False)
        self.deadline = time.monotonic() + STREAM_TIMEOUT

    def _move(self, d, q, speed):
        """Latch the current pose, then one distance-scaled move (and one retry with a fresh time if it falls short)."""
        self._check(q)
        self._poll(d)
        d.set_all_modes(ta.Mode.position)
        self._enter('move')
        for _ in range(2):
            now = self.latest[0].astype(float)
            delta = np.abs(q - now).max()
            if delta < ALREADY_THERE:
                break
            d.set_all_positions(vector(now), 1., False)
            self._wait(d, 1.)
            duration = max(3., delta / RAD_PER_S) / speed
            d.set_all_positions(vector(q), duration, False)
            self._wait(d, duration + .3)
            if np.abs(self.latest[0] - q).max() < ARRIVED:
                break
        else:
            raise RuntimeError('move ended %.3f from the target' % np.abs(self.latest[0] - q).max())
        d.set_all_positions(vector(q), 1., False)
        self._enter('hold')

    def _brake(self, d):
        d.set_all_modes(ta.Mode.idle)
        self._enter('idle')


class Arms:
    def __init__(self, arms):
        self.arms = []
        try:
            for name, cfg in arms.items():
                self.arms.append(Arm(name, cfg['ip']))
        except BaseException:
            self.close()
            raise
        self.dim = 7 * len(self.arms)
        self.bounds = np.concatenate([a.bounds for a in self.arms])

    def _raise(self):
        errors = [a.error for a in self.arms if a.error]
        if errors:
            for a in self.arms:
                a.stop.set()   # the healthy arms idle too (their threads end)
            raise RuntimeError('; '.join(errors))

    def _call(self, command, args, timeout=2.):
        braking = command == 'brake'
        if not braking:
            self._raise()
        done = [a.send(command, *x) for a, x in zip(self.arms, args)]
        end = time.monotonic() + timeout
        while not all(e.is_set() or not a.thread.is_alive() for e, a in zip(done, self.arms)):
            if time.monotonic() > end:
                for a in self.arms:
                    a.stop.set()
                raise RuntimeError(command + ': the arms did not respond')
            time.sleep(.002)
        if not braking:
            self._raise()

    def _split(self, q):
        return np.asarray(q, float).reshape(len(self.arms), 7)

    def read(self):
        self._raise()
        rows = [a.latest for a in self.arms]
        if time.monotonic() - min(r[2] for r in rows) > STALE:
            raise RuntimeError('arm telemetry stale')
        return dict(qpos=np.concatenate([r[0] for r in rows]), qvel=np.concatenate([r[1] for r in rows]),
                    time=min(r[2] for r in rows))

    def heartbeat(self):
        self._raise()
        now = time.monotonic()
        for a in self.arms:
            a.beat = now

    def float(self):
        self._call('float', [()] * len(self.arms))

    def hold(self, q=None):
        self._call('hold', [(None,)] * len(self.arms) if q is None else [(x,) for x in self._split(q)])

    def target(self, q, goal_time):
        self._call('target', [(x, goal_time) for x in self._split(q)])

    def move(self, q, speed=1.):
        """Blocks until the arms arrive; call it from a thread while the caller keeps sending heartbeats."""
        self._call('move', [(x, speed) for x in self._split(q)], timeout=np.inf)

    def brake(self):
        self._call('brake', [()] * len(self.arms))

    def close(self):
        for a in self.arms:
            a.stop.set()
        for a in self.arms:
            a.thread.join(3)
            if a.thread.is_alive():
                print('%s arm: shutdown unconfirmed, support the arm' % a.name, flush=True)
