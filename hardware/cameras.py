"""USB cameras (V4L2, MJPG), a latest-frame thread each, and the policy's 128 x 128 view of each.

Frames are rotated clockwise by the task's `rotate`; the crop [x, y, side] is a square in the rotated frame.
"""
import subprocess
import threading
import time

import cv2
import numpy as np

MAX_AGE = .2


def policy_crop(rgb, crop):
    x, y, side = crop
    if x < 0 or y < 0 or x + side > rgb.shape[1] or y + side > rgb.shape[0]:
        raise ValueError('crop %s outside the %dx%d frame' % (crop, rgb.shape[1], rgb.shape[0]))
    square = cv2.resize(rgb[y:y + side, x:x + side], (512, 512), interpolation=cv2.INTER_AREA)
    # The 4 x 4 mean pool truncated to uint8, computed as integer sums: identical values, 5x faster than a float mean.
    sums = square.reshape(128, 4, 512 * 3).sum(1, dtype=np.uint16).reshape(128, 128, 4, 3).sum(2, dtype=np.uint16)
    return (sums // 16).astype(np.uint8)


def get_controls(device, names):
    out = subprocess.run(['v4l2-ctl', '-d', device, '--get-ctrl=' + ','.join(names)], check=True, capture_output=True,
                         text=True).stdout
    return {k.strip(): int(v) for k, v in (line.split(':') for line in out.splitlines())}


def set_controls(device, controls):
    # One control per call, auto switches first: a manual value is not writable while its auto mode is on.
    for k in sorted(controls, key=lambda k: 'auto' not in k):
        subprocess.run(['v4l2-ctl', '-d', device, '--set-ctrl=%s=%d' % (k, controls[k])], check=True,
                       capture_output=True)
    actual = get_controls(device, controls) if controls else {}
    if actual != controls:
        raise RuntimeError('%s: controls %s did not apply, the camera reports %s' % (device, controls, actual))


class CameraLost(RuntimeError):
    pass


class Cameras:
    """A camera that stops delivering frames (unplugged, USB reset) is reopened in the background with its controls;
    meanwhile read() raises CameraLost."""
    def __init__(self, rig_cameras, task_cameras):
        self.names, self.rig, self.task = list(rig_cameras), rig_cameras, task_cameras
        self.latest, self.stop, self.threads = {}, threading.Event(), []
        for name in self.names:
            self.threads.append(threading.Thread(target=self._run, args=(name, self._open(name)), daemon=True))
            self.threads[-1].start()

    def _open(self, name):
        r = self.rig[name]
        cap = cv2.VideoCapture(r['device'], cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError('cannot open camera %s (%s)' % (name, r['device']))
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, r['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, r['height'])
        cap.set(cv2.CAP_PROP_FPS, r['fps'])
        if (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != (r['width'], r['height']):
            raise RuntimeError('camera %s does not stream %dx%d' % (name, r['width'], r['height']))
        if not self._grab(name, cap):
            raise RuntimeError('camera %s: no frame' % name)
        # After the stream starts: some UVC cameras reset exposure and gain when streaming begins.
        set_controls(r['device'], self.task[name]['controls'])
        return cap

    def _grab(self, name, cap):
        ok, bgr = cap.read()
        stamp = time.monotonic()
        if ok:
            cfg = self.task[name]   # one dict per frame: setup_task replaces it whole when crop and rotate change together
            rgb = np.ascontiguousarray(np.rot90(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), -(cfg['rotate'] // 90)))
            self.latest[name] = (rgb, policy_crop(rgb, cfg['crop']), stamp)
        return ok

    def _run(self, name, cap):
        while not self.stop.is_set():
            if cap is None:
                time.sleep(1)
                try:
                    cap = self._open(name)
                except (RuntimeError, subprocess.CalledProcessError):   # still gone: try again
                    continue
            elif not self._grab(name, cap):
                cap.release()
                cap = None
        if cap is not None:
            cap.release()

    def read(self):
        frames = [self.latest[n] for n in self.names]
        now = time.monotonic()
        for n, f in zip(self.names, frames):
            if now - f[2] > MAX_AGE:
                raise CameraLost('camera %s: no frame for %.1f s' % (n, now - f[2]))
        return dict(image=np.concatenate([f[1] for f in frames], -1),
                    views={n: f[0] for n, f in zip(self.names, frames)}, time=min(f[2] for f in frames))

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(2)
