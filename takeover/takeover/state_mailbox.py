"""One-writer latest-state mailbox. The renderer never locks the physics process."""
import mmap
import struct
import time
from pathlib import Path
import numpy as np

MAGIC = b'G1STATE1'
HEADER = struct.Struct('<8sQddIII')
DATA_OFFSET = 64
SEQ_OFFSET = 8


class StateWriter:
    def __init__(self, path, nq, nv, nu):
        self.shape = (nq, nv, nu)
        self.file = Path(path).open('w+b')
        self.file.truncate(DATA_OFFSET + 8 * sum(self.shape))
        self.buffer = mmap.mmap(self.file.fileno(), 0)
        HEADER.pack_into(self.buffer, 0, MAGIC, 0, 0., 0., nq, nv, nu)
        self.sequence = 0

    def publish(self, qpos, qvel, ctrl, sim_time):
        arrays = [np.asarray(a, dtype='<f8') for a in (qpos, qvel, ctrl)]
        if tuple(a.size for a in arrays) != self.shape:
            raise ValueError('Simulation state dimensions changed')
        # Mark in-progress, copy an immutable snapshot, then commit. No viewer ACK.
        struct.pack_into('<Q', self.buffer, SEQ_OFFSET, self.sequence + 1)
        struct.pack_into('<dd', self.buffer, 16, time.monotonic(), sim_time)
        self.buffer[DATA_OFFSET:] = b''.join(a.tobytes() for a in arrays)
        self.sequence += 2
        struct.pack_into('<Q', self.buffer, SEQ_OFFSET, self.sequence)

    def close(self):
        self.buffer.close()
        self.file.close()


class StateReader:
    def __init__(self, path):
        self.file = Path(path).open('rb')
        self.buffer = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        magic, _, _, _, *shape = HEADER.unpack_from(self.buffer)
        if magic != MAGIC or len(self.buffer) != DATA_OFFSET + 8 * sum(shape):
            self.close()
            raise ValueError('Invalid simulation state mailbox')
        self.shape = tuple(shape)

    def read(self):
        first = struct.unpack_from('<Q', self.buffer, SEQ_OFFSET)[0]
        if first == 0 or first % 2:
            return None
        _, _, timestamp, sim_time, *_ = HEADER.unpack_from(self.buffer)
        payload = self.buffer[DATA_OFFSET:]
        second = struct.unpack_from('<Q', self.buffer, SEQ_OFFSET)[0]
        if first != second or second % 2:
            return None  # Skip a racing frame; physics never waits for the viewer.
        values = np.frombuffer(payload, dtype='<f8')
        nq, nv, nu = self.shape
        return dict(sequence=first, t=timestamp, sim_time=sim_time,
                    qpos=values[:nq].copy(), qvel=values[nq:nq+nv].copy(),
                    ctrl=values[nq+nv:nq+nv+nu].copy())

    def close(self):
        self.buffer.close()
        self.file.close()
