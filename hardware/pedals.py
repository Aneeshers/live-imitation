"""USB foot pedal read as raw evdev key events. The device is grabbed, so its keys reach no other program.
A pedal that disappears (USB reset) is reopened in the background of poll(); meanwhile poll() raises PedalLost."""
import fcntl
import os
import struct
import time

EVENT = struct.Struct('llHHi')   # struct input_event: time (s, us), type, code, value
EV_SYN, EV_KEY, SYN_DROPPED = 0, 1, 3
EVIOCGRAB = 0x40044590
DEBOUNCE = .1


class PedalLost(RuntimeError):
    pass


class Pedals:
    def __init__(self, cfg):
        self.keys = {int(code): name for code, name in cfg['keys'].items()}
        self.device, self.retry = cfg['device'], 0.
        self.open()
        self.last = dict.fromkeys(self.keys, -DEBOUNCE)
        self.poll()

    def open(self):
        self.fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
        fcntl.ioctl(self.fd, EVIOCGRAB, 1)

    def poll(self):
        if self.fd is None:
            if time.monotonic() < self.retry:
                raise PedalLost('foot pedal disconnected')
            self.retry = time.monotonic() + .5
            try:
                self.open()
            except OSError:
                self.fd = None
                raise PedalLost('foot pedal disconnected')
        pressed = set()
        while True:
            try:
                data = os.read(self.fd, EVENT.size * 64)
            except BlockingIOError:
                return pressed
            except OSError:   # the device is gone (ENODEV)
                data = b''
            if not data:
                os.close(self.fd)
                self.fd = None
                raise PedalLost('foot pedal disconnected')
            for _, _, kind, code, value in EVENT.iter_unpack(data):
                if kind == EV_SYN and code == SYN_DROPPED:   # the kernel buffer overflowed: a press may be lost
                    raise PedalLost('foot pedal events dropped')
                now = time.monotonic()
                if kind == EV_KEY and value == 1 and code in self.keys and now - self.last[code] > DEBOUNCE:
                    pressed.add(self.keys[code])
                    self.last[code] = now

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
