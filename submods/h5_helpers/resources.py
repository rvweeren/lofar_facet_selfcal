"""
CPU and memory available to this process, on a single node or inside a SLURM job.

Limits are taken as the minimum of everything that applies:
- CPUs: the CPU affinity mask (which SLURM/cgroup cpusets also set), SLURM_CPUS_PER_TASK,
  the cgroup CPU quota, and the H5_MERGER_NCPU environment variable (explicit override).
- Memory: available system memory, the cgroup memory limit minus current usage, the SLURM
  job memory (SLURM_MEM_PER_NODE, or SLURM_MEM_PER_CPU x CPUs), and H5_MERGER_MAX_MEMORY_GB.
"""

import os


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _cgroup_cpu_quota():
    """CPU quota of the cgroup (v2 or v1) in number of CPUs, or None."""
    v2 = _read('/sys/fs/cgroup/cpu.max')
    if v2:
        quota, period = v2.split()[:2]
        if quota != 'max':
            return max(1, int(int(quota) / int(period)))
    quota, period = _read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us'), _read('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
    if quota and period and int(quota) > 0:
        return max(1, int(int(quota) / int(period)))
    return None


def available_cpus():
    """Number of CPUs this process may use."""
    try:
        ncpu = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        ncpu = os.cpu_count() or 1
    limits = [ncpu]
    if os.environ.get('SLURM_CPUS_PER_TASK', '').isdigit():
        limits.append(int(os.environ['SLURM_CPUS_PER_TASK']))
    quota = _cgroup_cpu_quota()
    if quota:
        limits.append(quota)
    if os.environ.get('H5_MERGER_NCPU', '').isdigit():
        return max(1, int(os.environ['H5_MERGER_NCPU']))
    return max(1, min(limits))


def _meminfo_available():
    """MemAvailable from /proc/meminfo in bytes, or None."""
    info = _read('/proc/meminfo')
    if info:
        for line in info.splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    return None


def _cgroup_memory_free():
    """Memory left under the cgroup (v2 or v1) limit in bytes, or None."""
    for limit_file, usage_file in (('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
                                   ('/sys/fs/cgroup/memory/memory.limit_in_bytes',
                                    '/sys/fs/cgroup/memory/memory.usage_in_bytes')):
        limit, usage = _read(limit_file), _read(usage_file)
        if limit and limit.isdigit() and int(limit) < 2 ** 60:
            return max(0, int(limit) - int(usage or 0))
    return None


def _slurm_memory():
    """Memory of the SLURM job allocation in bytes, or None."""
    if os.environ.get('SLURM_MEM_PER_NODE', '').isdigit():
        return int(os.environ['SLURM_MEM_PER_NODE']) * 1024 ** 2
    if os.environ.get('SLURM_MEM_PER_CPU', '').isdigit():
        return int(os.environ['SLURM_MEM_PER_CPU']) * 1024 ** 2 * available_cpus()
    return None


def available_memory():
    """Memory in bytes this process can still use."""
    override = os.environ.get('H5_MERGER_MAX_MEMORY_GB')
    if override:
        return int(float(override) * 1024 ** 3)
    limits = [m for m in (_meminfo_available(), _cgroup_memory_free(), _slurm_memory()) if m]
    return min(limits) if limits else 4 * 1024 ** 3


def release_freed_memory_to_os(threshold_bytes=1024 ** 2):
    """
    Make glibc return large freed blocks to the operating system (Linux only, no-op elsewhere).

    By default glibc raises its mmap threshold (up to 32 MB) after large blocks are freed; worker
    threads then allocate their temporary arrays from per-thread heaps that are kept after use,
    so a long-running process (e.g. facetselfcal) would keep hundreds of MB after each merge.
    A fixed threshold keeps allocations above it in mmap, which is returned on free.
    """
    import ctypes
    import ctypes.util
    try:
        libc = ctypes.CDLL(ctypes.util.find_library('c') or 'libc.so.6')
        M_MMAP_THRESHOLD = -3
        return bool(libc.mallopt(M_MMAP_THRESHOLD, int(threshold_bytes)))
    except (OSError, AttributeError):
        return False
