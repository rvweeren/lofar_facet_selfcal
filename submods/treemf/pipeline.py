"""
The jobs that the scheduler of the worker processes (DP3_Python_treeMF._scheduled_map) starts, and
their read-ahead (feed.SlotFeed).

JobList: the jobs of one pass, in a fixed order, with at most one read-ahead.

PassPipeline: several passes over the same solution intervals in one pool. The intervals are divided
into blocks, and pass p + 1 of a block needs only the results of pass p of the same block (the slow
RM of a tied Faraday rotation fit). The blocks go through the passes independently: the processes
that a pass leaves idle while its last intervals are solved work on the next pass of the blocks that
are ready. The state a job is solved with (whatever the caller derives from the previous pass) is
handed to the job itself, so the results do not depend on the order in which jobs run or finish.

Every pass reads the columns once, in time order, with its own read-ahead. At most MAX_STREAMS of
them hold memory at the same time. Passes open theirs in order, and the oldest one that is open
belongs to the first unfinished pass, whose blocks can all run: its ring always empties, so a
later read-ahead that is full of intervals whose block is not ready yet only waits.
"""
import bisect

# passes with an open read-ahead at the same time
MAX_STREAMS = 2


class JobList:
    """
    Jobs in a fixed order. feed: a SlotFeed that is not started, or None; needs: the solution
    intervals that each job reads (with a feed): a job can start when they have been read.
    """

    passes_done = 0  # finished passes (PassPipeline)

    def __init__(self, jobs, feed=None, needs=None):
        self.jobs, self.needs = jobs, needs
        self.feeds = [feed]
        self.pending = list(range(len(jobs)))[::-1]  # the last element is the next job

    # ---- the scheduler ----
    def start(self, q, ctx):
        """Start the read-ahead that exists; its readers report on q."""
        self.q, self.ctx = q, ctx
        for tag, f in enumerate(self.feeds):
            if f is not None:
                f.start(q, ctx, tag)

    def left(self):
        """Whether jobs have still to be started."""
        return bool(self.pending)

    def open_feeds(self, room):
        """Open and close read-aheads as the progress allows; room(bytes): whether that much more
        memory fits next to the running jobs."""

    def next(self):
        """Index of the job to start now, or None when none can start yet."""
        if not self.pending:
            return None
        idx, f = self.pending[-1], self.feeds[0]
        return idx if f is None or f.ready(self.needs[idx]) else None

    def take(self, idx):
        """Job idx (from next) is started: what the worker process gets."""
        self.pending.remove(idx)
        return self.jobs[idx]

    def again(self, idx):
        """Job idx was stopped or killed and has to run again."""
        self.pending.append(idx)

    def finished(self, idx):
        """Job idx has delivered its result (or failed)."""
        if self.feeds[0] is not None:
            self.feeds[0].release(self.needs[idx])

    def stuck(self):
        """Whether no job that is left can ever start (nothing is running)."""
        return False

    # ---- the read-ahead ----
    def feed_message(self, msg):
        """A message of a reader process: ('feed', stream, index, tag) or ('feederror', text, tag)."""
        f = self.feeds[msg[-1]]
        if f is None:
            return
        if msg[0] == "feed":
            f.delivered(msg[1], msg[2])
        else:
            f.fail(msg[1])

    def check(self):
        for f in self.feeds:
            if f is not None:
                f.check()

    def dead(self):
        """Whether a read-ahead has failed: worker processes read the MS themselves."""
        return any(f is not None and f.dead() for f in self.feeds)

    def feed_memory(self):
        """Bytes of the read-aheads and their readers."""
        return sum(f.memory() for f in self.feeds if f is not None)

    def close(self):
        for f in self.feeds:
            if f is not None:
                f.close()


class PassPipeline(JobList):
    """
    npass passes over the solution intervals (see the module docstring).

    Parameters
    ----------
    npass : int
        Number of passes.
    intervals : list of int
        The solution intervals in time order.
    block_of : sequence of int
        Block of each interval (non-decreasing).
    make_feed : callable
        make_feed() -> SlotFeed over all intervals (not started), or None without read-ahead.

    The caller releases pass p of block b with open_block(p, b, state). A worker process gets
    (feed, p, interval, state). Of the jobs that can start, the earliest pass goes first, and within
    a pass the time order.
    """

    def __init__(self, npass, intervals, block_of, make_feed):
        self.npass, self.make_feed = npass, make_feed
        self.intervals = [int(i) for i in intervals]
        self.block = [int(b) for b in block_of]
        self.n = len(self.intervals)
        self.pending = [list(range(self.n)) for _ in range(npass)]  # positions, in time order
        self.unfinished = [self.n] * npass
        self.state = {}
        self.feeds = [make_feed()] + [None] * (npass - 1)
        self.opened = [True] + [False] * (npass - 1)
        self.feed_peak = 0  # largest memory of a read-ahead with its readers so far

    def open_block(self, p, b, state):
        """Pass p of block b can run, with this state."""
        self.state[p, int(b)] = state

    def left(self):
        return any(self.pending)

    def open_feeds(self, room):
        for p, f in enumerate(self.feeds):
            # all intervals copied by a worker (a job that runs again then reads for itself), or a
            # failed read-ahead without jobs that may still copy from it
            if f is not None and (self.unfinished[p] == 0 or (f.all_taken() and not f.dead())):
                f.free()
                self.feeds[p] = None
        for p in range(self.npass):
            if self.opened[p]:
                continue
            if (p, self.block[0]) not in self.state:
                return
            nopen = sum(f is not None and not f.dead() for f in self.feeds)
            self.feed_memory()  # updates feed_peak
            if nopen >= MAX_STREAMS or (nopen and not room(self.feed_peak)):
                return
            self.opened[p] = True
            self.feeds[p] = self.make_feed()
            if self.feeds[p] is not None:
                self.feeds[p].start(self.q, self.ctx, p)

    def next(self):
        for p in range(self.npass):
            if not self.opened[p]:
                return None
            f = self.feeds[p]
            for k in self.pending[p]:
                if (p, self.block[k]) in self.state and (f is None or f.ready([self.intervals[k]])):
                    return p * self.n + k
        return None

    def take(self, idx):
        p, k = divmod(idx, self.n)
        self.pending[p].remove(k)
        return self.feeds[p], p, self.intervals[k], self.state[p, self.block[k]]

    def again(self, idx):
        p, k = divmod(idx, self.n)
        bisect.insort(self.pending[p], k)

    def finished(self, idx):
        p, k = divmod(idx, self.n)
        if self.feeds[p] is not None:
            self.feeds[p].release([self.intervals[k]])
        self.unfinished[p] -= 1
        self.passes_done = sum(u == 0 for u in self.unfinished)

    def stuck(self):
        return not any((p, self.block[k]) in self.state
                       for p in range(self.npass) for k in self.pending[p])

    def feed_memory(self):
        """As JobList; a read-ahead that is still reading counts with the largest memory seen, as
        the memory of its readers grows after their start."""
        tot = 0
        for f in self.feeds:
            if f is not None:
                m = f.memory()
                self.feed_peak = max(self.feed_peak, m)
                tot += self.feed_peak if f.reading() else m
        return tot
