"""Actor <-> learner messages: a JSON header followed by raw numpy buffers, over one TCP socket.

Frame: 8-byte big-endian header length, JSON header, then each array's bytes in the order listed in header['arrays'].
"""
import json
import socket
import struct

import numpy as np


def send(sock, header, arrays=None):
    arrays = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items()}
    header = dict(header, arrays=[[k, v.dtype.str, v.shape] for k, v in arrays.items()])
    body = json.dumps(header).encode()
    # one write per message: separate small writes stall up to 40 ms in the ssh tunnel (Nagle + delayed ACK)
    sock.sendall(b''.join([struct.pack('>Q', len(body)), body] + [v.tobytes() for v in arrays.values()]))


def _read(sock, n):
    # one blocking MSG_WAITALL call per read: a chunked read loop retakes the GIL per chunk, which adds tens of ms
    # while training threads are busy
    buf = bytearray(n)
    view = memoryview(buf)
    while n:
        k = sock.recv_into(view, n, socket.MSG_WAITALL)
        if not k:
            raise ConnectionError('peer closed the connection')
        view = view[k:]
        n -= k
    return buf


def recv(sock):
    n, = struct.unpack('>Q', _read(sock, 8))
    header = json.loads(_read(sock, n))
    arrays = {}
    for k, dtype, shape in header.pop('arrays'):
        dtype = np.dtype(dtype)
        arrays[k] = np.frombuffer(_read(sock, dtype.itemsize * int(np.prod(shape))), dtype).reshape(shape)
    return header, arrays


def connect(address, timeout):
    """timeout (s) or None; kept by the kernel (SO_RCVTIMEO), so reads stay single blocking calls."""
    host, port = address.rsplit(':', 1)
    sock = socket.create_connection((host, int(port)), timeout=timeout or 30)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(None)
    if timeout:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, struct.pack('ll', int(timeout), 0))
    return sock


def call(sock, header, arrays=None):
    send(sock, header, arrays)
    reply, out = recv(sock)
    if 'error' in reply:
        raise RuntimeError('learner: ' + reply['error'])
    return reply, out
