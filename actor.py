"""Robot side of live imitation: control loop, takeovers, episode recording, hands-free replay of human demos.

  LI_TOKEN=... python actor.py --rig configs/rig.json --task configs/tasks/NAME.json --learner 127.0.0.1:8299

Pedals LEFT / MIDDLE / RIGHT (keyboard 1 / 2 / 3):
  IDLE     support the arms. LEFT: move to the reset pose
  READY    LEFT: start an episode | RIGHT: next start HUMAN <-> POLICY | double MIDDLE: discard the last episode
  HUMAN    hand-guide the arms | RIGHT: hand over to the policy | LEFT: success | MIDDLE: failure
  POLICY   RIGHT: take over (the arms float) | LEFT: success | MIDDLE: failure
  OFFER    after a successful human demo. LEFT: replay it hands-free (put the scene back first) | RIGHT: skip
  REPLAY   any pedal stops it. REVIEW: LEFT keeps the replay as a demo | MIDDLE: rejects it
  Q quits from READY or IDLE (the arms are released: support them). The learner saves a checkpoint and exits too.
  Ctrl-C in the terminal stops only the actor: run it again and it continues with the same learner.
  X twice at READY (learner.residual): freeze the base policy; every episode so far is the residual's offline data.
An episode goes to the learner when the next one starts, so a double MIDDLE at READY can still discard it.
"""
import argparse
import collections
import gc
import json
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
import pygame

import wire
from episode import Episode
from hardware.arms import Arms
from hardware.cameras import CameraLost, Cameras
from hardware.pedals import PedalLost, Pedals
from safety import acceleration_ratio, constrain, far_outside, per_arm

KEYS = {pygame.K_1: 'left', pygame.K_2: 'middle', pygame.K_3: 'right'}
SMOOTHING = ('poly3', 'poly2', 'c1')   # stored per decision by index
HELP = dict(
    IDLE='LEFT: move to the reset pose (support the arms first)  |  Q: quit',
    MOVING='moving to the reset pose',
    READY='LEFT: start  |  RIGHT: next start HUMAN / POLICY  |  double MIDDLE: discard last episode  |  Q: quit',
    HUMAN='LEFT: success  |  MIDDLE: failure  |  RIGHT: hand over to the policy',
    PRIMING='waiting for the first chunk  |  RIGHT: take over  |  LEFT: success  |  MIDDLE: failure',
    POLICY='RIGHT: take over  |  LEFT: success  |  MIDDLE: failure',
    SETTLE='holding until the arms are still, then they float  |  LEFT: success  |  MIDDLE: failure',
    STOPPED='holding, then back to the reset pose',
    OFFER='match the scene to the overlay  |  LEFT: replay hands-free  |  RIGHT: skip  |  double MIDDLE: discard',
    REPLAY='any pedal: stop',
    REVIEW='LEFT: keep the replay as a demo  |  MIDDLE: reject',
    FAULT='reconnect the camera or pedal (the arms hold)  |  then LEFT (or 1): move to the reset pose')


class Learner:
    """Inference on one connection (one request in flight, replies read on a thread), episodes on another, per-tick
    residuals (learner.residual) on a third, through its own tunnel."""
    def __init__(self, address, hello, residual_address):
        token = os.environ['LI_TOKEN']
        self.sock = wire.connect(address, timeout=10)
        self.info, _ = wire.call(self.sock, dict(hello, token=token))
        self.upload = wire.connect(address, timeout=None)
        wire.call(self.upload, dict(hello, token=token))
        self.residual_sock = wire.connect(residual_address, timeout=10)
        wire.call(self.residual_sock, dict(hello, token=token))
        self.residual, self.delta = False, (None, None)
        self.requests, self.replies = queue.Queue(), queue.Queue()
        self.uploads, self.residuals = queue.Queue(), queue.Queue()
        self.status = {}
        self.busy = lambda: False   # set by Actor: True while the policy runs
        self.uploading = False
        threading.Thread(target=self.serve_requests, daemon=True).start()
        threading.Thread(target=self.serve_uploads, daemon=True).start()
        threading.Thread(target=self.serve_residuals, daemon=True).start()

    def serve_requests(self):
        while True:
            header, arrays = self.requests.get()
            t = time.monotonic()
            reply, out = wire.call(self.sock, header, arrays)
            self.replies.put((reply, out, time.monotonic() - t, time.monotonic()))

    def serve_uploads(self):
        while True:
            try:
                header, ep = self.uploads.get(timeout=1)
            except queue.Empty:
                # readiness and training progress (loss) for the status line, also before the policy has run
                reply = wire.call(self.upload, dict(op='status'))[0]
                self.status = reply.pop('status')
                self.info.update(reply)
                continue
            if ep is None:   # an op without an episode (freeze)
                wire.call(self.upload, header)
                self.uploads.task_done()
                continue
            # an upload shares the ssh tunnel with inference and would hold its requests back for a second or more
            while self.busy():
                time.sleep(.05)
            # serialized here, not in the control loop: compressing the images takes ~0.5 s (h5py releases the GIL)
            data = ep.to_bytes(header['outcome'], header['replay_of'])
            t, self.uploading = time.monotonic(), True
            try:
                reply, _ = wire.call(self.upload, header, dict(file=np.frombuffer(data, np.uint8)))
            finally:   # a failed upload must not leave PRIMING or the quit waiting on it
                self.uploading = False
                self.uploads.task_done()
            print('[actor] episode uploaded: %.1f MB in %.1f s' % (len(data) / 1e6, time.monotonic() - t), flush=True)
            self.status = reply.pop('status')
            self.info.update(reply)

    def serve_residuals(self):
        while True:
            header, arrays = self.residuals.get()
            while not self.residuals.empty():   # only the newest request is still in time
                header, arrays = self.residuals.get()
            reply, out = wire.call(self.residual_sock, header, arrays)
            self.delta = (reply['tick'], out['delta'])


class Actor:
    def __init__(self, arms, cameras, pedals, learner, cfg, reset, smoothing, goal):
        self.arms, self.cameras, self.pedals, self.learner, self.cfg = arms, cameras, pedals, learner, cfg
        self.reset_pose = reset
        D = arms.dim
        self.rate, self.prefetch = cfg['rate'], cfg['prefetch']
        self.step = per_arm(cfg['speed'], cfg['gripper_speed'], D) / self.rate
        self.accel = np.tile(cfg['accel_limits'], D // 7)
        self.cap = per_arm(.05, 0., D)   # largest residual per tick (rad); none on the jaws
        self.phase, self.since = 'IDLE', time.monotonic()
        self.start_human, self.message = True, ''
        self.episode, self.pending, self.number = None, None, 0
        self.queue, self.request, self.last = [], None, None
        self.last_middle, self.last_x, self.mover, self.replay = 0., 0., None, None
        self.held = set()
        self.smoothing, self.goal = smoothing, goal
        learner.busy = lambda: self.phase in ('PRIMING', 'POLICY', 'SETTLE')
        self.late, self.latency = 0, collections.deque(maxlen=200)   # grace ticks used; request -> reply seconds

    def enter(self, phase, message=None):
        self.phase, self.since = phase, time.monotonic()
        if message is not None:
            self.message = message
        print('[%s] %s' % (phase, self.message), flush=True)

    def sample(self):
        s = self.arms.read()
        c = self.cameras.read()
        return dict(s, image=c['image'], views=c['views'])

    def move_to(self, q, then):
        self.mover = threading.Thread(target=self.arms.move, args=(q, self.cfg['reset_speed']), daemon=True)
        self.mover.start()
        self.enter('MOVING')
        self.after_move = then

    def double_middle(self, now):
        double = now - self.last_middle < .5
        self.last_middle = 0. if double else now
        return double

    def freeze(self, now):
        double = now - self.last_x < .5
        self.last_x = 0. if double else now
        if double and 'freeze' in self.learner.info['ops'] and self.learner.info['ready']:
            self.commit()
            self.learner.uploads.put((dict(op='freeze'), None))
            self.message = 'base policy frozen: the residual learns after the warm-up episodes'

    def commit(self):
        if self.pending is not None:
            ep, outcome, replay_of = self.pending
            self.learner.uploads.put((dict(op='episode', outcome=outcome, replay_of=replay_of), ep))
            self.pending = None

    def new_episode(self, sample, source):
        self.number += 1
        self.episode = Episode(self.number, self.rate)
        self.next_tick = sample['time']
        self.first_views = sample['views']
        if source == 'human':
            self.arms.float()
            self.enter('HUMAN', 'episode %d: human' % self.number)
        else:
            self.prime(sample)

    def prime(self, sample):
        """Hold, then ask for the first chunk (in PRIMING, once no episode upload is using the tunnel)."""
        self.arms.hold()
        self.queue, self.last, self.request = [], None, None
        self.final, self.final_v = sample['qpos'], np.zeros_like(sample['qpos'])
        self.enter('PRIMING')

    def submit(self, sample, delay, anchor, start, velocity, committed=None):
        ident = self.number * 100000 + len(self.episode.rows) + 1
        self.episode.decision(sample, delay, anchor, ident, SMOOTHING.index(self.smoothing), self.goal)
        self.request = dict(id=ident, start=start, velocity=velocity, sent=time.monotonic())
        self.learner.requests.put((dict(op='infer', id=ident, delay=delay, smoothing=self.smoothing),
                                   dict(images=sample['image'], qpos=sample['qpos'], anchor=np.asarray(anchor, np.float32),
                                        start=start, velocity=velocity,
                                        **({} if committed is None else dict(committed=np.asarray(committed, np.float32))))))

    def receive(self):
        """The reply to the request in flight, checked exactly as the learner's chunk filter does; None if not back.
        Replies to requests abandoned by a takeover are dropped."""
        while not self.learner.replies.empty():
            reply, out, wire_s, back = self.learner.replies.get()
            self.learner.status = reply['status']
            self.learner.residual = reply.get('residual', False)   # learner.residual only
            if self.request is None or reply['id'] != self.request['id']:
                print('[actor] reply %d dropped, it came after the takeover (wire %.0f ms, learner %.0f ms %s)' % (
                    reply['id'], 1000 * wire_s, reply['learner_ms'], reply.get('timing', '')), flush=True)
                continue
            r, self.request = self.request, None
            self.latency.append(back - r['sent'])
            if back - r['sent'] > .5 / self.rate:
                print('[actor] slow inference %d: %.0f ms (wire %.0f ms, learner %.0f ms %s)' % (
                    r['id'], 1000 * (back - r['sent']), 1000 * wire_s, reply['learner_ms'], reply.get('timing', '')),
                    flush=True)
            actions = out['actions'].astype(float)
            if far_outside(actions, self.arms.bounds).any():
                return 'outside the joint limits'
            commands = constrain(actions, r['start'], self.arms.bounds, self.step)
            ratio = acceleration_ratio(commands, r['start'], r['velocity'], self.rate, self.accel)
            if ratio > 1 + 1e-6:
                return 'acceleration %.2fx the limit' % ratio
            self.episode.executed(r['id'], commands, back - r['sent'], wire_s)
            self.queue.extend((c, r['id']) for c in commands)
            if 'delta' in reply:
                self.learner.delta = (r['id'], np.asarray(reply['delta']))
            return 'ok'
        return None

    def stop(self, sample, outcome):
        self.episode.finish(sample)
        self.request = None
        self.arms.hold()
        rows = self.episode.rows
        self.pending = (self.episode, outcome, -1) if rows else None
        human = all(r['source'] == 1 for r in rows)
        self.offer = self.episode if outcome == 'success' and human and len(rows) > 10 else None
        self.overlay = self.first_views if self.offer is not None else None
        self.enter('STOPPED', 'episode %d: %s' % (self.number, outcome))

    def fault(self, why):
        """A camera or the pedal dropped out: the episode in progress is discarded and the arms hold until it is back."""
        if self.phase == 'FAULT':
            return
        if self.phase in ('HUMAN', 'POLICY', 'PRIMING', 'SETTLE', 'REPLAY'):
            self.episode, self.request, self.queue = None, None, []
            why += ': episode discarded'
        if self.phase != 'MOVING':   # a reset move finishes first
            self.arms.hold()
        self.enter('FAULT', why + '. Waiting for the robot to be fixed.')

    def tick(self, presses, now):
        p = self.phase
        if p == 'FAULT':
            self.cameras.read()
            if self.pedals.fd is not None and not (self.mover is not None and self.mover.is_alive()):
                self.message = 'The cameras and the pedal are back. LEFT: move to the reset pose.'
                if presses == {'left'}:
                    self.move_to(self.reset_pose, 'READY')
            return
        if p == 'IDLE':
            if presses == {'left'}:
                self.move_to(self.reset_pose, 'READY')
            return
        if p == 'MOVING':
            if not self.mover.is_alive():
                self.enter(self.after_move, '')
            return
        if p == 'READY':
            if presses == {'middle'} and self.double_middle(now) and self.pending is not None:
                self.message = 'episode %d discarded' % self.pending[0].number
                self.pending = None
            elif presses == {'right'}:
                if self.learner.info['ready']:
                    self.start_human = not self.start_human
                else:
                    self.message = 'the policy starts after %d successful demos' % self.learner.info['autonorm']
            elif presses == {'left'}:
                self.new_episode(self.sample(), 'human' if self.start_human else 'policy')
                self.commit()   # after the phase change: a policy start keeps it until the policy stops
            return
        if p == 'OFFER':
            if presses == {'left'}:
                self.start_replay()
            elif presses == {'right'}:
                self.enter('READY', '')
            elif presses == {'middle'} and self.double_middle(now):
                self.pending = None
                self.enter('READY', 'episode discarded')
            return
        if p == 'STOPPED':
            if now - self.since >= self.cfg['stop_hold_seconds']:
                self.move_to(self.reset_pose, 'OFFER' if self.offer is not None else 'READY')
            return
        if p in ('REPLAY', 'REVIEW'):
            self.replay_tick(presses, now)
            return
        if p == 'SETTLE':
            if presses & {'left', 'middle'}:
                self.stop(self.sample(), 'success' if 'left' in presses else 'truncated')
            elif np.all(np.abs(self.arms.read()['qvel']) < per_arm(.1, .005, self.arms.dim)):
                self.arms.float()
                self.next_tick = now
                self.enter('HUMAN')
            return
        self.held |= presses
        if now < self.next_tick:
            return
        presses, self.held = self.held, set()
        # never two commands closer than half a tick, however late this one is
        self.next_tick = max(self.next_tick + 1 / self.rate, now + .5 / self.rate)
        sample = self.sample()
        if presses & {'left', 'middle'} and p in ('HUMAN', 'POLICY', 'PRIMING'):
            self.stop(sample, 'success' if 'left' in presses else 'truncated')
        elif p == 'HUMAN':
            if presses == {'right'} and self.learner.info['ready']:
                self.episode.boundary(sample, 'hand_back')
                self.prime(sample)
            else:
                self.episode.finish(sample)
                self.episode.begin(sample, 'human')
        elif p == 'PRIMING':
            if self.request is None and presses != {'right'}:
                if not self.learner.uploading:
                    self.submit(sample, 0, sample['qpos'], sample['qpos'], np.zeros_like(sample['qpos']))
                    self.since = now
                return
            verdict = self.receive()
            if presses == {'right'}:
                self.takeover(sample, 'takeover')
            elif verdict == 'ok':
                self.enter('POLICY')
                self.policy_tick(sample)
            elif verdict is not None or now - self.since > 2:
                self.takeover(sample, 'first chunk rejected: %s' % (verdict or 'no reply in 2 s'))
        elif p == 'POLICY':
            if presses == {'right'}:
                self.takeover(sample, 'takeover')
            else:
                self.policy_tick(sample)

    def policy_tick(self, sample):
        self.episode.finish(sample)
        verdict = self.receive()
        if verdict not in (None, 'ok'):
            self.takeover(sample, 'chunk rejected: ' + verdict)
            return
        if not self.queue:
            if self.request is None or self.late == self.cfg['prefetch_grace']:
                self.takeover(sample, 'inference late: no chunk %.0f ms after the request' %
                              (1000 * (time.monotonic() - self.request['sent']) if self.request else 0))
                return
            # a late chunk: hold the last command for up to prefetch_grace ticks; the chunk then continues from it
            self.late += 1
            self.arms.target(self.final, self.goal / self.rate)
            self.episode.begin(sample, 'policy', self.final, base=self.last, plan=self.plan)
            self.final_v = np.zeros_like(self.final)
            return
        self.late = 0
        final = self.final_command(self.queue[0][0])
        if len(self.queue) == self.prefetch and self.request is None:
            end = self.queue[-1][0]
            prev = self.queue[-2][0] if len(self.queue) > 1 else (self.last if self.last is not None else sample['qpos'])
            self.submit(sample, len(self.queue), end, end, (end - prev) * self.rate, final)
        command, self.plan = self.queue.pop(0)
        self.arms.target(final, self.goal / self.rate)
        self.episode.begin(sample, 'policy', final, base=command, plan=self.plan)
        self.last = command
        if self.learner.residual and self.queue:
            # the next tick's residual, from this tick's observation; a chunk request in flight carries its own
            base, ident = self.queue[0]
            phase = self.cfg['execute'] - sum(i == ident for _, i in self.queue)
            self.learner.residuals.put((dict(op='residual', tick=self.number * 100000 + len(self.episode.rows) + 1, phase=phase),
                                        dict(images=sample['image'], qpos=sample['qpos'], committed=np.asarray(final, np.float32),
                                             base=np.asarray(base, np.float32))))

    def final_command(self, base):
        """base + the learner's delta for this tick (computed one tick early) through the same limits; the base if the
        delta is not back or fails them."""
        tick, delta = self.learner.delta
        final = base
        if tick == self.number * 100000 + len(self.episode.rows):
            c = constrain([base + np.clip(delta, -self.cap, self.cap)], self.final, self.arms.bounds, self.step)
            if acceleration_ratio(c, self.final, self.final_v, self.rate, self.accel) <= 1 + 1e-6:
                final = c[0]
        self.final, self.final_v = final, (final - self.final) * self.rate
        return final

    def takeover(self, sample, why):
        self.episode.boundary(sample, 'takeover')
        self.request, self.queue = None, []
        self.arms.hold()
        self.enter('SETTLE', why)

    def start_replay(self):
        demo = self.offer
        self.offer = None
        q = self.arms.read()['qpos']
        commands = constrain([r['action'] for r in demo.rows], q, self.arms.bounds, self.step)
        ratio = acceleration_ratio(commands, q, np.zeros_like(q), self.rate, self.accel)
        if ratio > 1 + 1e-6:
            self.enter('READY', 'replay refused: acceleration %.2fx the limit' % ratio)
            return
        self.commit()
        self.number += 1
        self.replay = dict(demo=demo, actions=commands, i=0)
        self.episode = Episode(self.number, self.rate)
        self.next_tick = time.monotonic()
        self.enter('REPLAY', 'hands-free replay of episode %d' % demo.number)

    def replay_tick(self, presses, now):
        r = self.replay
        if self.phase == 'REVIEW':
            if presses == {'left'} and r['i'] == len(r['actions']):
                self.pending = (self.episode, 'success', r['demo'].number)
                self.move_to(self.reset_pose, 'READY')
            elif presses == {'middle'} or presses and r['i'] < len(r['actions']):
                self.move_to(self.reset_pose, 'READY')
                self.message = 'replay not kept'
            return
        self.held |= presses
        if now < self.next_tick:
            return
        presses, self.held = self.held, set()
        self.next_tick = max(self.next_tick + 1 / self.rate, now + .5 / self.rate)
        sample = self.sample()
        self.episode.finish(sample)
        if presses or r['i'] == len(r['actions']):
            self.arms.hold()
            self.enter('REVIEW', 'replay done. LEFT: keep it as a demo | MIDDLE: reject' if not presses else
                       'replay stopped: not kept. Any pedal: reset')
            return
        command = r['actions'][r['i']]
        self.arms.target(command, self.goal / self.rate)
        self.episode.begin(sample, 'replay', command)
        self.last = command
        r['i'] += 1


def draw(screen, font, actor, sample):
    screen.fill((20, 20, 20))
    x = 0
    overlay = actor.phase in ('OFFER', 'REPLAY', 'REVIEW')
    for name, view in (sample['views'] if sample else {}).items():
        if overlay:   # the demo's first frame over the live view, to put the scene back as it was
            view = cv2.addWeighted(view, .5, actor.overlay[name], .5, 0)
        v = cv2.resize(view, (320, 240), interpolation=cv2.INTER_AREA)
        screen.blit(pygame.image.frombuffer(v.tobytes(), (320, 240), 'RGB'), (x, 0))
        x += 330
    n = sample['image'].shape[-1] // 3 if sample else 0
    for i in range(n):
        crop = cv2.resize(sample['image'][..., 3 * i:3 * i + 3], (192, 192), interpolation=cv2.INTER_NEAREST)
        screen.blit(pygame.image.frombuffer(crop.tobytes(), (192, 192), 'RGB'), (200 * i, 250))
    info, status = actor.learner.info, actor.learner.status
    lines = ['%s   next start: %s' % (actor.phase, 'HUMAN' if actor.start_human else 'POLICY'), actor.message,
             'learner: %s | episodes %d' % ('training' if info['ready'] else 'waiting for %d successful demos' % info['autonorm'],
                                           info['episodes']),
             'updates %s  loss %s  |  inference %s' % (
                 status.get('updates', '-'), '%.4f' % status['loss'] if 'loss' in status else '-',
                 'p50 %.0f / max %.0f ms' % (1000 * np.median(actor.latency), 1000 * max(actor.latency))
                 if actor.latency else '-')]
    screen.blit(font.render(HELP[actor.phase], True, (255, 210, 80)), (10, 455))
    for i, line in enumerate(lines):
        screen.blit(font.render(line, True, (230, 230, 230)), (10, 495 + 32 * i))
    pygame.display.flip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rig', default='configs/rig.json')
    p.add_argument('--task', required=True)
    p.add_argument('--policy', default='configs/policy.json')
    p.add_argument('--learner', default='127.0.0.1:8299')
    p.add_argument('--residual-learner', help='address for the per-tick residual requests (default: --learner)')
    p.add_argument('--smoothing', choices=SMOOTHING, default='poly2',
                   help='each chunk is fit with a polynomial from the last command; c1 also matches its velocity')
    p.add_argument('--goal-time', type=float, default=2.,
                   help='control ticks the arm controller takes to reach each target (more: smoother, more lag)')
    a = p.parse_args()
    rig, task, cfg = (json.load(open(f)) for f in (a.rig, a.task, a.policy))
    arms = Arms(rig['arms'])
    cameras = Cameras(rig['cameras'], task['cameras'])
    pedals = Pedals(rig['pedals'])
    reset = np.concatenate([task['reset'][name] for name in rig['arms']]).astype(np.float32)
    D = arms.dim
    hello = dict(rate=cfg['rate'], chunk=cfg['chunk'], execute=cfg['execute'], prefetch=cfg['prefetch'], dim=D,
                 image_shape=[128, 128, 3 * len(cameras.names)], bounds=arms.bounds.tolist(),
                 step=(per_arm(cfg['speed'], cfg['gripper_speed'], D) / cfg['rate']).tolist(),
                 accel_limits=np.tile(cfg['accel_limits'], D // 7).tolist(), cameras=cameras.names)
    failed = []
    threading.excepthook = lambda e: failed.append(e.exc_value)
    learner = Learner(a.learner, hello, a.residual_learner or a.learner)
    actor = Actor(arms, cameras, pedals, learner, cfg, reset, a.smoothing, a.goal_time)
    pygame.init()
    screen = pygame.display.set_mode((1000, 630))
    pygame.display.set_caption('live imitation')
    font = pygame.font.SysFont(None, 30)
    sys.setswitchinterval(5e-4)   # the request thread gets the GIL back from the camera threads and the GUI sooner
    gc.collect()
    gc.freeze()
    last_draw, quit_learner = 0., False
    try:
        while True:
            try:
                presses = pedals.poll()
            except PedalLost as e:
                actor.fault(str(e))
                presses = set()
            for e in pygame.event.get():
                if e.type == pygame.KEYDOWN and e.key in KEYS:
                    presses.add(KEYS[e.key])
                if e.type == pygame.KEYDOWN and e.key == pygame.K_q and actor.phase in ('READY', 'IDLE'):
                    quit_learner = True
                    raise KeyboardInterrupt
                if e.type == pygame.KEYDOWN and e.key == pygame.K_x and actor.phase == 'READY':
                    actor.freeze(time.monotonic())
            if failed:
                raise RuntimeError('a background thread failed') from failed[0]
            arms.heartbeat()
            now = time.monotonic()
            sample = None
            try:
                actor.tick(presses, now)
                if now - last_draw > .1:
                    sample = actor.sample()
            except CameraLost as e:
                actor.fault(str(e))
            if now - last_draw > .1:
                draw(screen, font, actor, sample)
                last_draw = now
            time.sleep(.002)
    except KeyboardInterrupt:
        arms.close()
        actor.commit()
        learner.uploads.join()
        # Q: the learner saves a checkpoint and exits. Ctrl-C: only the actor stops (restart it; the learner trains on)
        wire.call(learner.upload, dict(op='quit' if quit_learner else 'save'))
    finally:
        arms.close()
        cameras.close()
        pedals.close()


if __name__ == '__main__':
    main()
