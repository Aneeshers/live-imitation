"""Task setup on the robot: capture the reset pose by hand guiding, then tune each camera's crop and image controls.

python setup_task.py --rig configs/rig.json --task configs/tasks/NAME.json [reset|cameras]   (none: reset, then cameras)

reset    the arms float (gravity compensated, jaws free): hand-guide them into the task's reset pose, LEFT pedal (or 1)
         captures that pose: the arms hold it, and it is saved as "reset" in the task json once they settle there.
cameras  one camera at a time: TAB next camera, arrows move the crop (SHIFT x5), + / - resize it, R rotates the frame
         90 degrees clockwise, E / D exposure, G / F gain, W / Q white balance, X / Z focus up / down (autofocus is
         switched off on cameras that have it), S saves every camera's crop,
         rotation and controls as "cameras" in the task json.
ESC quits. The arms then go idle (motors off): support them first. The task json is created if missing; other keys stay.
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pygame

from hardware.arms import Arms
from hardware.cameras import Cameras, get_controls, set_controls
from hardware.pedals import Pedals
from safety import per_arm

MANUAL = dict(exposure_auto=1, white_balance_temperature_auto=0)
TUNED = {pygame.K_e: ('exposure_absolute', 1), pygame.K_d: ('exposure_absolute', -1), pygame.K_g: ('gain', 1),
         pygame.K_f: ('gain', -1), pygame.K_w: ('white_balance_temperature', 1),
         pygame.K_q: ('white_balance_temperature', -1), pygame.K_x: ('focus_absolute', 1), pygame.K_z: ('focus_absolute', -1)}
STEP = dict(gain=2, white_balance_temperature=100, focus_absolute=5)   # exposure steps by a factor of 1.25
MOVES = {pygame.K_LEFT: (-4, 0), pygame.K_RIGHT: (4, 0), pygame.K_UP: (0, -4), pygame.K_DOWN: (0, 4)}
GROW = {pygame.K_PLUS: 8, pygame.K_EQUALS: 8, pygame.K_KP_PLUS: 8, pygame.K_MINUS: -8, pygame.K_KP_MINUS: -8}
SIZE, TEXT_Y = (1152, 780), 650


def save(path, key, value):
    task = json.loads(path.read_text()) if path.exists() else {}
    task[key] = value
    # Number lists on one line.
    text = re.sub(r'\[\s+([^\[\]{}]*?)\s+\]', lambda m: '[%s]' % ' '.join(m.group(1).split()),
                  json.dumps(task, indent=2))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + '\n')


def control_ranges(device):
    out = subprocess.run(['v4l2-ctl', '-d', device, '-l'], check=True, capture_output=True, text=True).stdout
    pattern = r'^\s*(\w+) 0x\w+ \(int\)\s*: min=(-?\d+) max=(-?\d+)'
    return {m[1]: (int(m[2]), int(m[3])) for m in re.finditer(pattern, out, re.M)}


def fit(rgb, w, h):
    k = min(w / rgb.shape[1], h / rgb.shape[0])
    return cv2.resize(rgb, (int(rgb.shape[1] * k), int(rgb.shape[0] * k)), interpolation=cv2.INTER_AREA)


def show(screen, font, panels, lines):
    screen.fill((0, 0, 0))
    for rgb, xy in panels:
        screen.blit(pygame.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1))), xy)
    for i, line in enumerate(lines):
        screen.blit(font.render(line, True, (255, 230, 0)), (10, TEXT_Y + 26 * i))
    pygame.display.flip()


def key_presses():
    presses = []
    for e in pygame.event.get():
        if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
            raise SystemExit
        if e.type == pygame.KEYDOWN:
            presses.append(e)
    return presses


def capture_reset(screen, font, rig, path, arms, pedals, cameras, then_cameras):
    arms.float()
    message, saved = 'Hand-guide both arms into the reset pose, then LEFT pedal (or 1) captures it.', False
    while not (saved and then_cameras):
        arms.heartbeat()
        capture = 'left' in pedals.poll()
        capture |= any(e.key == pygame.K_1 for e in key_presses())
        if capture and not saved:
            # floating arms never stand perfectly still: hold the pose at the press, then save once they settle there
            q = np.clip(arms.read()['qpos'], arms.bounds[:, 0], arms.bounds[:, 1])
            arms.hold(q)
            start, still = time.monotonic(), None
            while still is None or time.monotonic() - still < .2:
                arms.heartbeat()
                s = arms.read()
                if ((np.abs(s['qvel']) > per_arm(.03, .002, arms.dim)).any()
                        or (np.abs(s['qpos'] - q) > per_arm(.025, .002, arms.dim)).any()):
                    still = None
                elif still is None:
                    still = time.monotonic()
                if time.monotonic() - start > 8:
                    break
                time.sleep(.01)
            if still is None or time.monotonic() - still < .2:
                arms.float()
                message = 'The arms did not settle at the captured pose in 8 s: guide them again and capture again.'
            else:
                save(path, 'reset', {n: q[7 * i:7 * i + 7].tolist() for i, n in enumerate(rig['arms'])})
                saved = True
                message = 'Saved the reset pose to %s. The arms hold it: let go.' % path
        views = cameras.read()['views']
        w = SIZE[0] // len(cameras.names)
        show(screen, font, [(fit(views[n], w, TEXT_Y - 10), (w * i, 0)) for i, n in enumerate(cameras.names)],
             [message, 'ESC quits: the arms go idle (motors off), support them first.'])
        time.sleep(1 / 30)


def tune_cameras(screen, font, rig, path, cams, cameras, arms):
    devices = {n: rig['cameras'][n]['device'] for n in cameras.names}
    ranges = {n: control_ranges(d) for n, d in devices.items()}
    for n, d in devices.items():
        # autofocus off too where the camera has it (webcams): the policy needs a fixed image
        manual = dict(MANUAL, focus_auto=0) if 'focus_absolute' in ranges[n] else MANUAL
        set_controls(d, manual)
        tuned = get_controls(d, [k for k in sorted(STEP) + ['exposure_absolute'] if k in ranges[n]])
        cams[n] = dict(cams[n], controls=dict(cams[n]['controls'], **manual, **tuned))
    i, status = 0, 'not saved'
    while True:
        if arms is not None:
            arms.heartbeat()
        for e in key_presses():
            n = cameras.names[i]
            cam, fast = cams[n], 5 if e.mod & pygame.KMOD_SHIFT else 1
            h, w = cameras.read()['views'][n].shape[:2]
            (x, y, side), rotate = cam['crop'], cam['rotate']
            if e.key == pygame.K_TAB:
                i = (i + 1) % len(cameras.names)
            elif e.key in MOVES:
                x, y = x + MOVES[e.key][0] * fast, y + MOVES[e.key][1] * fast
            elif e.key in GROW:
                side += GROW[e.key] * fast
                x, y = x - GROW[e.key] * fast // 2, y - GROW[e.key] * fast // 2
            elif e.key == pygame.K_r:
                rotate, w, h = (rotate + 90) % 360, h, w
            elif e.key in TUNED and TUNED[e.key][0] in cam['controls']:
                key, sign = TUNED[e.key]
                old = cam['controls'][key]
                new = round(old * 1.25 ** sign) if key == 'exposure_absolute' else old + STEP[key] * sign
                new = int(np.clip(new if new != old else old + sign, *ranges[n][key]))
                set_controls(devices[n], {key: new})
                cam['controls'][key] = new
            elif e.key == pygame.K_s:
                save(path, 'cameras', cams)
                status = 'saved to %s' % path
                continue
            else:
                continue
            side = int(np.clip(side, 64, min(w, h)))
            # One new dict: the camera thread reads crop and rotation together.
            cams[n] = dict(cam, crop=[int(np.clip(x, 0, w - side)), int(np.clip(y, 0, h - side)), side], rotate=rotate)
            status = 'not saved'
        n = cameras.names[i]
        c = cameras.read()
        full = c['views'][n].copy()
        x, y, side = cams[n]['crop']
        cv2.rectangle(full, (x, y), (x + side - 1, y + side - 1), (0, 255, 0), 3)
        policy = cv2.resize(c['image'][..., 3 * i:3 * i + 3], (512, 512), interpolation=cv2.INTER_NEAREST)
        ctl = cams[n]['controls']
        show(screen, font, [(fit(full, 640, 640), (0, 0)), (policy, (640, 64))], [
            '%s (%d of %d)   crop x %d  y %d  side %d   rotate %d   policy view 128 x 128 (right)'
            % (n, i + 1, len(cameras.names), x, y, side, cams[n]['rotate']),
            'exposure %d   gain %d   white balance %d   %s(%s)'
            % (ctl['exposure_absolute'], ctl['gain'], ctl['white_balance_temperature'],
               'focus %d   ' % ctl['focus_absolute'] if 'focus_absolute' in ctl else '', status),
            'TAB camera  arrows move (SHIFT x5)  + - size  R rotate  E D exposure  G F gain  W Q white balance'
            '  X Z focus  S save',
            'ESC quits' + (': the arms go idle (motors off), support them first.' if arms is not None else '.')])
        time.sleep(1 / 30)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rig', default='configs/rig.json')
    p.add_argument('--task', required=True)
    p.add_argument('step', nargs='?', choices=('reset', 'cameras'))
    a = p.parse_args()
    rig, path = json.loads(Path(a.rig).read_text()), Path(a.task)
    cams = json.loads(path.read_text()).get('cameras', {}) if path.exists() else {}
    for n, r in rig['cameras'].items():
        side = min(r['width'], r['height'])
        crop = [(r['width'] - side) // 2, (r['height'] - side) // 2, side]
        cams.setdefault(n, dict(crop=crop, rotate=0, controls={}))
    steps = [a.step] if a.step else ['reset', 'cameras']
    pygame.init()
    screen = pygame.display.set_mode(SIZE)
    pygame.display.set_caption('setup_task ' + path.name)
    font = pygame.font.SysFont(None, 26)
    cameras, arms = Cameras(rig['cameras'], cams), None
    try:
        if 'reset' in steps:
            arms = Arms(rig['arms'])
            capture_reset(screen, font, rig, path, arms, Pedals(rig['pedals']), cameras, 'cameras' in steps)
        if 'cameras' in steps:
            tune_cameras(screen, font, rig, path, cams, cameras, arms)
    finally:
        if arms is not None:
            arms.brake()
            arms.close()
        cameras.close()


if __name__ == '__main__':
    main()
