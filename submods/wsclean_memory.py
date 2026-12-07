"""Decide whether WSClean can keep the visibilities in memory (``-in-memory``).

With ``-in-memory`` (WSClean newer than 3.8) WSClean reads the Measurement Sets into RAM instead of writing
reordered copies to disk. This module estimates how much memory that takes and compares it with the
memory available to this process on the node where facetselfcal runs. On HPC systems the memory
reserved for the job (cgroup limit, SLURM allocation) is used, not the node total.

WSClean keeps, for every visibility it reads, the data (complex float), a model (complex float) and a
weight (float) per correlation it grids, so 20 bytes per value. While reading a Measurement Set it also
holds the raw rows with all correlations (complex float + float weight, 12 bytes per correlation) until
that Measurement Set has been split per output channel. Up to ``-parallel-reordering`` Measurement Sets
are read at the same time.
"""
import os
import resource

import numpy as np

# bytes per gridded correlation: data (8) + model (8) + weight (4)
BYTES_PER_VALUE = 20
# bytes per correlation of the raw rows while reading: data (8) + weight (4)
BYTES_PER_RAW_VALUE = 12
# metadata per row (antennas, uvw, time, ...) and overhead per row per output part
BYTES_PER_ROW = 104
BYTES_PER_ROW_PART = 64
# fraction of the available memory that WSClean (data + working memory) may use
SAFETY_FRACTION = 0.7
# First WSClean version for which --wsclean-in-memory auto uses -in-memory; None = none, so auto never
# uses it. In 3.8 the command-line option has no effect (it is overwritten in
# CommandLine::ParseWithoutValidation). Later WSClean versions give the same images in memory as from
# reordered files on disk, with and without a primary beam, but reading into memory is slower than
# reordering, so on nodes where the reordered files fit in the page cache -in-memory is not faster.
# Set this only for a WSClean version for which -in-memory is shown to be faster.
INMEMORY_MIN_WSCLEAN_VERSION = None


def in_memory_verified(version):
    """True if WSClean ``version`` (tuple) is at least the verified version for -in-memory."""
    return INMEMORY_MIN_WSCLEAN_VERSION is not None and tuple(version) >= INMEMORY_MIN_WSCLEAN_VERSION

CGROUP_ROOT = '/sys/fs/cgroup'
UNLIMITED = 2 ** 60


def format_bytes(nbytes):
    """Human readable size, e.g. '12.3 GB'."""
    return '{:.1f} GB'.format(nbytes / 1e9)


def _read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _read_limit(path):
    """Integer from a cgroup file; None for 'max', a huge value or a missing file."""
    text = _read_text(path)
    if text is None or text == 'max':
        return None
    try:
        value = int(text.split()[0])
    except (ValueError, IndexError):
        return None
    return None if value >= UNLIMITED else value


def _page_cache(path, keys):
    """Reclaimable page cache charged to a cgroup (active + inactive file pages in memory.stat)."""
    text = _read_text(os.path.join(path, 'memory.stat'))
    if text is None:
        return 0
    total = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in keys:
            try:
                total += int(parts[1])
            except ValueError:
                pass
    return total


def _cgroup_dirs(proc_cgroup='/proc/self/cgroup', root=CGROUP_ROOT):
    """
    The cgroup directories of this process, innermost first, with their cgroup version.

    The job cgroup is usually nested (SLURM, PBS, systemd), so the hierarchy is walked up to the root.
    In a container with its own cgroup namespace the path is '/', and only the root is checked.
    """
    text = _read_text(proc_cgroup)
    if text is None:
        return []
    dirs = []
    for line in text.splitlines():
        parts = line.split(':', 2)
        if len(parts) != 3:
            continue
        _, controllers, path = parts
        if controllers == '':  # cgroup v2
            base, version = root, 2
        elif 'memory' in controllers.split(','):  # cgroup v1
            base, version = os.path.join(root, 'memory'), 1
        else:
            continue
        current = os.path.normpath(os.path.join(base, path.lstrip('/')))
        if not os.path.isdir(current):
            current = base  # path not visible (other namespace): use the root
        while True:
            dirs.append((current, version))
            if current == base or not current.startswith(base):
                break
            current = os.path.dirname(current)
    return dirs


def cgroup_headroom(proc_cgroup='/proc/self/cgroup', root=CGROUP_ROOT, mem_total=None):
    """
    Memory still available under the tightest cgroup limit, or None if there is no limit.

    Limits at or above the node's physical memory (``mem_total``) are skipped: the node's MemAvailable
    already covers them. Page cache charged to the cgroup counts as free (the kernel reclaims it).

    Returns
    -------
    tuple or None
        (headroom in bytes, limit in bytes, cgroup file that sets the limit)
    """
    best = None
    for path, version in _cgroup_dirs(proc_cgroup, root):
        if version == 2:
            limits = [_read_limit(os.path.join(path, 'memory.max')),
                      _read_limit(os.path.join(path, 'memory.high'))]
            usage = _read_limit(os.path.join(path, 'memory.current'))
            cache = _page_cache(path, ('active_file', 'inactive_file'))
            name = 'memory.max'
        else:
            limits = [_read_limit(os.path.join(path, 'memory.limit_in_bytes'))]
            usage = _read_limit(os.path.join(path, 'memory.usage_in_bytes'))
            cache = _page_cache(path, ('total_active_file', 'total_inactive_file'))
            name = 'memory.limit_in_bytes'
        limits = [lim for lim in limits if lim is not None and (mem_total is None or lim < mem_total)]
        if not limits:
            continue
        limit = min(limits)
        headroom = max(0, limit - max(0, (usage or 0) - cache))
        if best is None or headroom < best[0]:
            best = (headroom, limit, os.path.join(path, name))
    return best


def _slurm_megabytes(value):
    """SLURM memory value (MB by default, K/M/G/T suffix allowed) in bytes."""
    value = value.strip().upper()
    factor = {'K': 1e3, 'M': 1e6, 'G': 1e9, 'T': 1e12}
    try:
        if value and value[-1] in factor:
            return int(float(value[:-1]) * factor[value[-1]])
        return int(float(value) * 1e6)
    except ValueError:
        return None


def slurm_limit(environ=None):
    """Memory allocated to the SLURM job on this node in bytes, or None."""
    env = os.environ if environ is None else environ
    if env.get('SLURM_MEM_PER_NODE'):
        return _slurm_megabytes(env['SLURM_MEM_PER_NODE'])
    if env.get('SLURM_MEM_PER_CPU'):
        per_cpu = _slurm_megabytes(env['SLURM_MEM_PER_CPU'])
        cpus = env.get('SLURM_CPUS_ON_NODE') or env.get('SLURM_CPUS_PER_TASK')
        try:
            ncpu = int(cpus.split('(')[0].split(',')[0]) if cpus else 1
        except ValueError:
            ncpu = 1
        if per_cpu is not None:
            return per_cpu * ncpu
    return None


def _own_rss():
    """Resident memory of this process in bytes."""
    text = _read_text('/proc/self/status') or ''
    for line in text.splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024
    return 0


def _meminfo_value(key, meminfo='/proc/meminfo'):
    text = _read_text(meminfo)
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith(key + ':'):
            return int(line.split()[1]) * 1024
    return None


def mem_available(meminfo='/proc/meminfo'):
    """MemAvailable of the node in bytes (free memory plus reclaimable page cache), or None."""
    return _meminfo_value('MemAvailable', meminfo)


def available_memory(user_limit_gb=None, environ=None, meminfo='/proc/meminfo',
                     proc_cgroup='/proc/self/cgroup', cgroup_root=CGROUP_ROOT):
    """
    Memory available to this process (and the programs it starts) on this node.

    The smallest of: the node's MemAvailable, the headroom under the job's cgroup limit, the SLURM
    allocation minus what this process uses, the address-space limit (ulimit -v) and the user cap
    (--max-memory-GB). Evaluated at each call, so it follows what the node has at that moment.

    Returns
    -------
    tuple
        (available bytes or None if nothing could be read, description of all sources found,
        name of the limiting source)
    """
    candidates = []
    node = mem_available(meminfo)
    if node is not None:
        candidates.append((node, 'node MemAvailable ' + format_bytes(node)))
    cgroup = cgroup_headroom(proc_cgroup, cgroup_root, _meminfo_value('MemTotal', meminfo))
    if cgroup is not None:
        headroom, limit, path = cgroup
        candidates.append((headroom, 'cgroup ' + path + ' limit ' + format_bytes(limit)
                           + ', ' + format_bytes(headroom) + ' free'))
    slurm = slurm_limit(environ)
    if slurm is not None:
        candidates.append((max(0, slurm - _own_rss()), 'SLURM allocation ' + format_bytes(slurm)))
    soft, _ = resource.getrlimit(resource.RLIMIT_AS)
    if soft not in (resource.RLIM_INFINITY, -1) and soft < UNLIMITED:
        candidates.append((soft, 'ulimit -v ' + format_bytes(soft)))
    if user_limit_gb is not None:
        user = int(float(user_limit_gb) * 1e9)
        candidates.append((max(0, user - _own_rss()), '--max-memory-GB ' + format_bytes(user)))
    if not candidates:
        return None, 'no memory information', None
    available, limiting = min(candidates, key=lambda c: c[0])
    return available, '; '.join(c[1] for c in candidates), limiting


def ms_visibility_count(ms):
    """
    Size of a Measurement Set in visibilities.

    Returns
    -------
    tuple
        (rows, visibilities = sum over rows of the channels of their spectral window, correlations)
        Baseline-dependent averaged data (one spectral window per averaging factor) are counted per row.
    """
    from casacore.tables import table  # type: ignore
    with table(ms, ack=False) as t:
        nrow = t.nrows()
        ddid = t.getcol('DATA_DESC_ID') if nrow > 0 else np.zeros(0, dtype=int)
    with table(ms + '/DATA_DESCRIPTION', ack=False) as t:
        spw_of_ddid = t.getcol('SPECTRAL_WINDOW_ID')
        pol_of_ddid = t.getcol('POLARIZATION_ID')
    with table(ms + '/SPECTRAL_WINDOW', ack=False) as t:
        nchan_spw = t.getcol('NUM_CHAN')
    with table(ms + '/POLARIZATION', ack=False) as t:
        ncorr_pol = t.getcol('NUM_CORR')
    rows_per_ddid = np.bincount(ddid, minlength=len(spw_of_ddid))
    nchan = nchan_spw[spw_of_ddid]
    nvis = int(np.sum(rows_per_ddid * nchan))
    ncorr = int(np.max(ncorr_pol[pol_of_ddid])) if len(pol_of_ddid) else 4
    return nrow, nvis, ncorr


def gridded_correlations(cmd):
    """
    Number of correlations WSClean keeps per visibility for a WSClean command (string).

    1 for Stokes I (also with -scalar-visibilities), 2 with -diagonal-visibilities, 4 for full
    polarisation, IDG, or facet solutions without -diagonal/-scalar-visibilities (full Jones).
    """
    tokens = cmd.split()
    pol = tokens[tokens.index('-pol') + 1].lower() if '-pol' in tokens[:-1] else 'i'
    if '-diagonal-visibilities' in tokens:
        return 2
    if '-scalar-visibilities' in tokens:
        return 1
    if pol not in ('i', 'xx', 'yy', 'rr', 'll'):
        return 4
    if 'idg' in tokens or '-apply-facet-solutions' in tokens:
        return 4
    return 1


def estimate_inmemory_bytes(ms_sizes, ncorr_gridded, channels_out=1, parallel_reordering=4):
    """
    Peak memory WSClean uses to hold the visibilities with -in-memory.

    Parameters
    ----------
    ms_sizes : list of tuple
        (rows, visibilities, correlations) per Measurement Set, from :func:`ms_visibility_count`.
    ncorr_gridded : int
        Correlations kept per visibility (:func:`gridded_correlations`).
    channels_out : int
        Number of WSClean output channels (one stored part per output channel).
    parallel_reordering : int
        Measurement Sets read at the same time.

    Returns
    -------
    int
        Bytes: the reordered data of all Measurement Sets plus the raw rows of the largest
        Measurement Sets that are read at the same time. Data selections (uv range, intervals) are
        ignored, so this is an upper limit.
    """
    steady = 0
    raw = []
    for nrow, nvis, ncorr in ms_sizes:
        steady += nvis * ncorr_gridded * BYTES_PER_VALUE + nrow * (BYTES_PER_ROW
                                                                   + BYTES_PER_ROW_PART * channels_out)
        raw.append(nvis * ncorr * BYTES_PER_RAW_VALUE + nrow * BYTES_PER_ROW)
    transient = sum(sorted(raw, reverse=True)[:max(1, int(parallel_reordering))])
    return int(steady + transient)


def estimate_working_bytes(imsize, channels_out, parallel_gridding=1, ddpsf_count=1, padding=1.2):
    """
    Rough estimate of WSClean's own memory (images and gridding) in bytes, without the data.

    Per output channel WSClean keeps a few padded float images (dirty, PSF per dd-psf direction,
    model, residual and the deconvolution scratch images); each parallel gridder holds an oversampled
    complex grid.
    """
    npix = (float(imsize) * padding) ** 2
    images = channels_out * npix * 4 * (8 + ddpsf_count)
    grids = max(1, parallel_gridding) * npix * 4 * 8  # 2x oversampled complex float grid
    return int(images + grids)


def on_disk_options(cmd):
    """
    Options in a WSClean command for which facetselfcal does not use -in-memory.

    IDG (-gridder idg, with a beam -grid-with-beam) is not used with in-memory data. The primary beam
    options of the other gridders (-apply-primary-beam, -apply-facet-beam) can be combined with
    -in-memory: WSClean evaluates the beam from the Measurement Set on disk.
    """
    tokens = cmd.split()
    found = [opt for opt in ('-grid-with-beam',) if opt in tokens]
    if 'idg' in tokens:
        found.append('-gridder idg')
    return found


def decide_in_memory(mode, cmd, mslist, imsize, channels_out, parallel_gridding=1, ddpsf_count=1,
                     parallel_reordering=4, user_limit_gb=None):
    """
    Decide whether to add -in-memory to a WSClean imaging command.

    Parameters
    ----------
    mode : str
        'auto', 'True' or 'False' (--wsclean-in-memory).
    cmd : str
        The WSClean command (options only are enough) to find the gridded correlations.
    mslist : list of str
        Measurement Sets that WSClean images.

    Returns
    -------
    tuple
        (use it: bool, message for the log)
    """
    mode = str(mode)
    if mode == 'False':
        return False, 'WSClean -in-memory: off (--wsclean-in-memory False)'
    blocking = on_disk_options(cmd)
    if blocking:  # IDG imaging reads the reordered data from disk
        return False, 'WSClean -in-memory: no (not used with ' + ' '.join(blocking) + ')'
    if mode == 'True':
        return True, 'WSClean -in-memory: on (--wsclean-in-memory True)'
    try:
        sizes = [ms_visibility_count(str(ms)) for ms in mslist]
    except Exception as e:  # unreadable MS: let WSClean reorder on disk as before
        return False, 'WSClean -in-memory: no (could not read the MS sizes: ' + str(e) + ')'
    data = estimate_inmemory_bytes(sizes, gridded_correlations(cmd), channels_out, parallel_reordering)
    work = estimate_working_bytes(imsize, channels_out, parallel_gridding, ddpsf_count)
    available, sources, limiting = available_memory(user_limit_gb)
    if available is None:
        return False, 'WSClean -in-memory: no (available memory unknown)'
    use = data + work <= SAFETY_FRACTION * available
    msg = ('WSClean -in-memory: ' + ('yes' if use else 'no') + ' (data ' + format_bytes(data)
           + ' + imaging ' + format_bytes(work) + ' estimated; ' + format_bytes(available)
           + ' available, limited by ' + str(limiting) + '; uses at most '
           + '{:.0f}%'.format(100 * SAFETY_FRACTION) + ' of it. Found: ' + sources + ')')
    return use, msg
