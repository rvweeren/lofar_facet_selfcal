"""
Read-ahead of the MS columns for a pass over the solution intervals.

A storage manager without random access (msio.SEQUENTIAL_STMANS: Sisco model columns) decodes a
column from its first row up to the rows that are asked for. A worker process that opens the MS and
reads its own interval then pays for the whole column before it, for every model column: the read
time grows with the square of the number of intervals and takes many times longer than the solve,
with a few GB of decoder memory per column in every worker.

Here every column is read once, in row order, by its own reader process (the data, flags, weights
and UVW by one more), a few intervals ahead of the solve. The readers write what msio.read_main and
msio.read_model return into shared memory, a ring of `cap` intervals per reader, and the worker
process of an interval gives its columns there (SlotFeed.take, not copied) to msio.read_slots,
which then computes the same numbers as from its own read, and frees the ring slot (SlotFeed.done).

The shared memory is anonymous (inherited by the forked readers and workers, no name in the file
system): it goes when the processes end, however they end. A reader waits while the ring is full,
i.e. until the workers have converted the oldest intervals, so the read-ahead holds at most `cap`
intervals. If a reader fails the feed is marked dead and every take returns None: the workers then
read the MS themselves.
"""
import mmap
import os
import time
import traceback

import numpy as np
from casacore.tables import table

from submods.treemf.msio import main_fields, model_fields, read_main, read_model

# read-ahead in intervals: at most CAP_MAX and at most CAP_FRACTION of the available memory
CAP_MAX, CAP_FRACTION = 16, 0.05
POLL = 0.005  # s: a reader's wait for room in the ring
MEMORY_EVERY = 5.0  # s: how often memory() reads the readers' private memory (slow to read)


def private_memory(pid="self"):
    """
    Memory (bytes) of process pid that no other process maps: Private_Clean + Private_Dirty of
    /proc/<pid>/smaps_rollup. A forked process maps the pages of its parent until one of the two
    writes to them, so its resident memory counts the parent's memory again, its private memory
    does not. Includes the pages of the parent that it still holds after the parent wrote to them
    (copy on write). None where smaps_rollup cannot be read (process ended, kernel before 4.14).
    """
    tot, seen = 0, False
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                if line.startswith(("Private_Clean:", "Private_Dirty:")):
                    tot += int(line.split()[1]) * 1024
                    seen = True
    except (OSError, ValueError):
        return None
    return tot if seen else None


def _shared(dtype, shape):
    """A zero-filled array in anonymous shared memory (shared with processes forked later)."""
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    buf = mmap.mmap(-1, max(n, 1))
    return np.frombuffer(buf, dtype=dtype, count=int(np.prod(shape))).reshape(shape)


def interval_bytes(info, solint, nmodel, reduce):
    """Bytes of one interval in the ring (the largest interval of the MS)."""
    sl = info.slot[(info.slot >= 0) & (info.slot < info.nslot)]
    nrow = int(np.bincount(sl // solint).max()) if len(sl) else 0

    def size(fields):
        return sum(np.dtype(dt).itemsize * int(np.prod(sh)) for _, dt, sh in fields)

    return nrow * (size(main_fields(info, reduce)) + nmodel * size(model_fields(info, reduce)))


class SlotFeed:
    """
    The read-ahead of one pass (see the module docstring).

    Parameters
    ----------
    info : msio.MsInfo
        The MS (rows in time order).
    solint : int
        Time slots per interval.
    intervals : list of int
        The solution intervals in the order the pass needs them (increasing: one sequential read).
    datacolumn, weightcolumn : str
    modelcolumns : list of str
        The model columns, as read_slots gets them.
    reduce : bool
        msio.raw_reduced of the pass.
    cap : int
        Intervals in the ring.
    """

    def __init__(self, info, solint, intervals, datacolumn, modelcolumns, weightcolumn, reduce, cap):
        self.info, self.solint, self.reduce = info, solint, reduce
        self.datacolumn, self.weightcolumn = datacolumn, weightcolumn
        self.modelcolumns = list(modelcolumns)
        self.intervals = [int(i) for i in intervals]
        self.index = {i: j for j, i in enumerate(self.intervals)}
        self.n, self.cap = len(self.intervals), max(1, int(cap))
        self.r0, self.nr = np.zeros(self.n, int), np.zeros(self.n, int)
        for j, i in enumerate(self.intervals):
            rows = info.rows(i * solint, min((i + 1) * solint, info.nslot))
            if len(rows):
                self.r0[j], self.nr[j] = rows[0], len(rows)
        maxrows = int(self.nr.max()) if self.n else 0
        # streams: 0 = the data, flags, weights and UVW; 1.. = the model columns
        self.fields = [main_fields(info, reduce)] + [model_fields(info, reduce)] * len(self.modelcolumns)
        self.nstream = len(self.fields)
        self.ring = [{name: _shared(dt, (self.cap, maxrows) + tuple(sh)) for name, dt, sh in fl}
                     for fl in self.fields]
        self.owner = _shared(np.int64, (self.nstream, self.cap))  # feed index held by a ring slot
        self.owner[:] = -1
        self.taken = _shared(np.uint8, (max(self.n, 1),))  # 1: converted by a worker (or not needed)
        self.flags = _shared(np.int64, (2,))  # stop, dead
        self.count = np.zeros(self.n, int)  # parent: readers that have delivered an interval
        self.readers, self.q, self.parent, self.warned = [], None, os.getpid(), False
        self._mem_own, self._mem_time = 0, -MEMORY_EVERY
        self.nbytes = sum(a.nbytes for r in self.ring for a in r.values())

    # ---- parent ----
    def start(self, q, ctx, tag=0):
        """Start the readers; they report every interval they have written on q as
        ('feed', stream, index, tag), and a failure as ('feederror', text, tag)."""
        self.q, self.tag = q, tag
        for k in range(self.nstream):
            p = ctx.Process(target=self._read, args=(k,), daemon=True)
            p.start()
            self.readers.append(p)

    def delivered(self, k, j):
        self.count[j] += 1

    def ready(self, ivals):
        """Whether the data of all these intervals have been read (or the feed is dead: the
        workers then read for themselves)."""
        if self.flags[1]:
            return True
        return all(self.count[self.index[i]] >= self.nstream for i in ivals if i in self.index)

    def release(self, ivals):
        """The jobs that read these intervals have ended: their ring slots are free (also when a
        job did not take its data)."""
        for i in ivals:
            if i in self.index:
                self.taken[self.index[i]] = 1

    def dead(self):
        return bool(self.flags[1])

    def reading(self):
        """Whether the readers have still to deliver intervals."""
        return not self.flags[1] and bool(np.any(self.count < self.nstream))

    def all_taken(self):
        """Whether the ring is not needed any more: every interval has been taken or released."""
        return bool(np.all(self.taken[:self.n]))

    def fail(self, text):
        """Mark the feed dead (a reader failed); the warning is printed once."""
        self.flags[1] = 1
        if not self.warned:
            self.warned = True
            print("WARNING: read-ahead of the MS columns failed; the worker processes read the MS "
                  "themselves (slow for columns without random access):\n" + text, flush=True)

    def check(self):
        """A reader that ended without having read everything (killed): the feed is dead."""
        for k, p in enumerate(self.readers):
            if p.exitcode not in (None, 0) and not self.warned:
                self.fail(f"reader {k} ended with exit code {p.exitcode}")

    def memory(self):
        """Bytes of the ring and of the readers' own memory now: their private memory
        (private_memory; without it their anonymous resident memory, which also counts what they
        share with the main process), read at most every MEMORY_EVERY seconds."""
        now = time.time()
        if now - self._mem_time >= MEMORY_EVERY:
            own = 0
            for p in self.readers:
                v = private_memory(p.pid)
                if v is None:
                    try:
                        with open(f"/proc/{p.pid}/status") as f:
                            for line in f:
                                if line.startswith("RssAnon:"):
                                    v = int(line.split()[1]) * 1024
                    except (OSError, ValueError):
                        pass
                own += v or 0
            self._mem_own, self._mem_time = own, now
        return self.nbytes + self._mem_own

    def close(self):
        self.flags[0] = 1
        for p in self.readers:
            p.join(timeout=2.0)
            if p.exitcode is None:
                p.terminate()
                p.join()
        self.readers = []

    def free(self):
        """
        close, and give the memory of the ring back to the system at once: the worker processes
        that run have inherited its mapping, which would otherwise keep it until the last of them
        ends. Only when no worker can still copy from the ring.
        """
        self.close()
        self._advise("MADV_REMOVE")  # not supported: the memory goes with the last process

    def _advise(self, advice):
        """madvise on the whole ring; nothing where the system does not support it."""
        for r in self.ring:
            for a in r.values():
                while isinstance(a, np.ndarray):
                    a = a.base
                try:
                    getattr(a, "obj", a).madvise(getattr(mmap, advice))
                except (AttributeError, OSError, ValueError):
                    pass

    # ---- reader process ----
    def _read(self, k):
        try:
            t = table(self.info.ms, ack=False)
            lo = 0
            for j in range(self.n):
                while True:  # room in the ring: all intervals up to j - cap are done
                    while lo < self.n and self.taken[lo]:
                        lo += 1
                    if j < lo + self.cap:
                        break
                    if self.flags[0] or self.flags[1] or os.getppid() != self.parent:
                        return
                    time.sleep(POLL)
                if self.flags[0] or self.flags[1]:
                    return
                r0, nr = int(self.r0[j]), int(self.nr[j])
                s = j % self.cap
                self.owner[k, s] = -1
                if nr:
                    if k == 0:
                        raw = read_main(t, r0, nr, self.info, self.datacolumn, self.weightcolumn,
                                        self.reduce)
                    else:
                        raw = read_model(t, r0, nr, self.info, self.modelcolumns[k - 1], self.reduce)
                    for name, dt, sh in self.fields[k]:
                        x = raw[name]
                        if x.dtype != np.dtype(dt) or x.shape != (nr,) + tuple(sh):
                            raise TypeError(f"column data {name}: {x.dtype} {x.shape}, expected "
                                            f"{np.dtype(dt)} {(nr,) + tuple(sh)}")
                        self.ring[k][name][s, :nr] = x
                    del raw
                self.owner[k, s] = j
                self.q.put(("feed", k, j, self.tag))
            t.close()
        except BaseException:
            self.flags[1] = 1
            try:
                self.q.put(("feederror", traceback.format_exc(), self.tag))
            except Exception:
                pass

    # ---- worker process ----
    def done(self, i):
        """The worker has converted the columns of interval i that take returned: its ring slot is
        free, and the arrays of take must not be used any more. The pages of the ring are
        dropped from this process (not from the ring, which the other processes still use)."""
        self._advise("MADV_DONTNEED")
        j = self.index.get(i)
        if j is not None:
            self.taken[j] = 1

    def take(self, i, datacolumn, modelcolumns, weightcolumn, reduce):
        """
        The columns of solution interval i as msio.read_raw returns them, or None when
        the feed does not hold them: other columns, an interval that is not part of the pass or
        that is done already (a job that runs again), or a dead feed. The arrays are views of the
        ring, not to be written to; they stay valid until done(i).
        """
        j = self.index.get(i)
        if (j is None or self.flags[1] or self.taken[j] or reduce != self.reduce
                or datacolumn != self.datacolumn or weightcolumn != self.weightcolumn
                or list(modelcolumns) != self.modelcolumns):
            return None
        s, nr = j % self.cap, int(self.nr[j])
        if nr == 0:
            self.taken[j] = 1
            return None
        if np.any(self.owner[:, s] != j):
            return None
        # the reader does not overwrite slot s before taken[j] is set (done)
        parts = [{name: self.ring[k][name][s, :nr] for name, _, _ in self.fields[k]}
                 for k in range(self.nstream)]
        raw = parts[0]
        raw["models"] = parts[1:]
        return raw
