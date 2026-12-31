"""Plotting: self-calibration images, uv-coverage, MS time coverage and
time-gap checks, A-team separation plots."""
import json
import os
import pickle
import subprocess
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.wcs import WCS  # noqa: E402
from casacore.tables import table  # type: ignore # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from submods.fits_utils import flatten  # noqa: E402
from submods.image_utils import findrms, get_image_size  # noqa: E402
from submods.runtime_utils import _track_resource_step, allocated_cpu_count, get_logger, run, terminal_print  # noqa: E402

# submods directory, same value as submodpath in main.py
submodpath = os.path.dirname(os.path.abspath(__file__))

# Image-centre plots at full resolution: "<plot>-zoom.png", ZOOM_PLOT_SIZE pixels wide
ZOOM_PLOT_SUFFIX = '-zoom.png'
ZOOM_PLOT_SIZE = 800
# Cutouts around the DDE directions per cycle, with a JSON manifest (read by the HTML overview)
DIRECTION_CUTOUT_DIR = os.path.join('plots', 'direction_cutouts')
DIRECTION_CUTOUT_BEAMS = 40.0
FACETDIRECTIONS_PICKLE = os.path.join('facet_regions', 'facetdirections.p')
# Difference images between selfcal cycles (cycle N minus cycle N - lag, and cycle N minus the first
# cycle), with a JSON manifest (read by the HTML overview). The display range is +-CYCLE_DIFFERENCE_SIGMA times the noise of the
# cycle-0 image, the same noise that sets the range of the image plots.
CYCLE_DIFFERENCE_DIR = os.path.join('plots', 'cycle_differences')
CYCLE_DIFFERENCE_LAGS = (1, 2, 5, 10)
CYCLE_DIFFERENCE_SIGMA = 3.0
CYCLE_DIFFERENCE_MAX_PIXELS = 1500
CYCLE_DIFFERENCE_CMAP = 'RdBu_r'
# second rendering of each difference with its own range: +-CYCLE_DIFFERENCE_PANEL_SIGMA times its robust rms
CYCLE_DIFFERENCE_PANEL_SIGMA = 5.0
# WR-NNLS region overlays per cycle (see plot_wrnnls_cycle)
WRNNLS_PLOT_DIR = os.path.join('plots', 'wrnnls')
WRNNLS_PLOT_MARGIN_BEAMS = 4.0
WRNNLS_PLOT_MAX_PIXELS = 800


def _get_ms_time_coverage(ms):
    """
    Return time slots, full-baseline slots, and the normal time step.

    Parameters
    ----------
    ms : str
        Path to the Measurement Set.

    Returns
    -------
    tuple
        Unique time slots, boolean mask of full-baseline slots, and normal step.
    """
    with table(ms, readonly=True, ack=False) as ms_table:
        if ms_table.nrows() == 0:
            return np.array([]), np.array([], dtype=bool), None
        times = np.asarray(ms_table.getcol('TIME'), dtype=float)

    unique_times, row_counts = np.unique(times, return_counts=True)
    if unique_times.size < 2:
        return unique_times, np.ones(unique_times.size, dtype=bool), None

    # A regular baseline grid has the same number of rows at every time.
    # The mode is robust to a small number of incomplete edge slots.
    normal_row_count = np.bincount(row_counts).argmax()
    full_baseline = row_counts == normal_row_count
    time_steps = np.diff(unique_times)
    positive_steps = time_steps[time_steps > 0]
    normal_step = float(np.median(positive_steps)) if positive_steps.size else None
    return unique_times, full_baseline, normal_step


def _find_ms_time_gaps(ms, timegap_threshold=1800, relative_threshold=0.5,
                       ignore_gap=60):
    """
    Find significant gaps longer than ``ignore_gap`` seconds in an MS.

    Parameters
    ----------
    ms : str
        Path to the Measurement Set.
    timegap_threshold : float, optional
        Threshold in seconds for significant gaps.
    relative_threshold : float, optional
        Relative threshold against neighboring observations.
    ignore_gap : float, optional
        Ignore gaps shorter than this value in seconds.

    Returns
    -------
    tuple
        Unique times, full-baseline mask, and list of significant gaps.
    """
    times, full_baseline, normal_step = _get_ms_time_coverage(ms)
    if normal_step is None or times.size < 2:
        return times, full_baseline, []

    gaps = []
    short_gap_duration = 0.0
    have_plotted_gap = False
    for index, time_delta in enumerate(np.diff(times)):
        if not (full_baseline[index] and full_baseline[index + 1]):
            short_gap_duration = 0.0
            have_plotted_gap = False
            continue
        missing_duration = float(time_delta - normal_step)
        if missing_duration < 0:
            continue
        if missing_duration < ignore_gap:
            if have_plotted_gap:
                short_gap_duration += missing_duration
            continue

        missing_duration += short_gap_duration
        short_gap_duration = 0.0

        left = index
        while (left > 0 and full_baseline[left - 1] and
               times[left] - times[left - 1] <= 1.5 * normal_step):
            left -= 1
        right = index + 1
        while (right < full_baseline.size - 1 and full_baseline[right + 1] and
               times[right + 1] - times[right] <= 1.5 * normal_step):
            right += 1
        left_duration = times[index] - times[left] + normal_step
        right_duration = times[right] - times[index + 1] + normal_step
        target_duration = left_duration + right_duration
        relative_limit = relative_threshold * target_duration
        exceeds_relative_limit = (target_duration > 0 and
                      missing_duration >= relative_limit)

        if missing_duration >= timegap_threshold or exceeds_relative_limit:
            gaps.append((times[index], times[index + 1], missing_duration))
        have_plotted_gap = True

    return times, full_baseline, gaps


def filled_time_fraction(times, step):
    """
    Fraction of the time slots that would be flagged data if the time gaps were filled.

    Parameters
    ----------
    times : numpy.ndarray
        Unique times of the data (s).
    step : float
        Normal time step (s).

    Returns
    -------
    float
        Time in gaps divided by the total time from start to end.
    """
    missing = np.diff(times) - step
    missing = float(np.sum(missing[missing > 0.5 * step]))
    return missing / (missing + len(times) * step)


def check_large_timegaps_ms(ms, max_filled=1. / 3., skip_time_coverage_plotting=False):
    """
    Return whether an MS should be split in time because of its time gaps.

    DP3 fills time gaps with flagged data. That is preferred, because the solves and the averaging then have one
    time axis, unless a large part of the MS would consist of these flagged data. The decision is about all gaps
    together: a few large gaps in a long observation are filled as well.

    Parameters
    ----------
    ms : str
        Path to the Measurement Set.
    max_filled : float, optional
        Split if more than this fraction of the MS would be filled.
    skip_time_coverage_plotting : bool, optional
        Do not generate a time-coverage plot.

    Returns
    -------
    bool
        True if the MS should be split.
    """
    times, _, step = _get_ms_time_coverage(ms)
    fraction = filled_time_fraction(times, step) if step else 0.
    if not skip_time_coverage_plotting:
        plot_ms_time_coverage(ms, os.path.join('plots', f'{os.path.basename(ms.rstrip(os.sep))}.time_coverage.png'))
    split = fraction > max_filled
    if fraction > 0.:
        terminal_print(f'{ms}: with filled time gaps {100 * fraction:.0f}% of the time slots would be empty: '
                       + (f'the MS is split at the gaps (limit {100 * max_filled:.0f}%, see --no-timesplitbefore)' if split
                          else 'the MS is not split'))
    return split


def plot_ms_time_coverage(ms, output_path=None, timegap_threshold=1200,
                          relative_threshold=0.5, ignore_gap=60):
    """
    Plot MS time coverage and annotate significant gaps.

    Parameters
    ----------
    ms : str
        Path to the Measurement Set.
    output_path : str, optional
        Output path for the plot.
    timegap_threshold : float, optional
        Threshold in seconds for significant gaps.
    relative_threshold : float, optional
        Relative threshold against neighboring observations.
    ignore_gap : float, optional
        Ignore gaps shorter than this value in seconds.

    Returns
    -------
    str or matplotlib.figure.Figure
        The output path when saved to disk, otherwise the Matplotlib figure.
    """
    times, full_baseline, gaps = _find_ms_time_gaps(
        ms, timegap_threshold, relative_threshold, ignore_gap)
    if times.size == 0:
        raise ValueError(f'Measurement Set has no TIME rows: {ms}')

    figure, axis = plt.subplots(figsize=(14, 4.5))
    time_hours = (times - times[0]) / 3600.0
    positive_steps = np.diff(times)
    positive_steps = positive_steps[positive_steps > 0]
    normal_step = float(np.median(positive_steps)) if positive_steps.size else 0.0
    significant_gap_keys = {(gap_start, gap_end) for gap_start, gap_end, _ in gaps}
    shorter_gaps = []
    for index, time_delta in enumerate(np.diff(times)):
        if (full_baseline[index] and full_baseline[index + 1] and
                time_delta > 1.5 * normal_step):
            missing_duration = time_delta - normal_step
            if missing_duration < ignore_gap:
                continue
            gap_key = (times[index], times[index + 1])
            if gap_key not in significant_gap_keys:
                shorter_gaps.append((times[index], times[index + 1],
                                     missing_duration))
    axis.plot(time_hours, full_baseline.astype(int), drawstyle='steps-mid',
              color='tab:blue', linewidth=1.5)

    # Label each continuous coverage segment so the relative threshold can be
    # compared directly with the duration of the adjacent observations. A label
    # sits horizontally above the coverage line when the segment is wide enough;
    # narrow segments get a rotated label hanging below the line, so it never
    # reaches into the title.
    total_hours = max(float(time_hours[-1]), 1e-9)

    def label_segment(segment_middle, segment_duration):
        x_hours = (segment_middle - times[0]) / 3600.0
        text = f'{segment_duration / 60:.1f} min'
        # about 4.5 pt per character at fontsize 7 against ~700 pt of axis width
        horizontal = (segment_duration / 3600.0) / total_hours * 700 > 4.5 * len(text) + 8
        axis.text(x_hours, 1.03 if horizontal else 0.96, text,
                  ha='center', va='bottom' if horizontal else 'top',
                  color='black', fontsize=7, rotation=0 if horizontal else 90,
                  bbox=dict(facecolor='white', alpha=0.75,
                            edgecolor='none', pad=1))

    segment_start = 0
    for index, time_delta in enumerate(np.diff(times)):
        if (not full_baseline[index] or not full_baseline[index + 1] or
                time_delta > 1.5 * normal_step):
            segment_end = index
            segment_duration = times[segment_end] - times[segment_start] + normal_step
            segment_middle = (times[segment_start] + times[segment_end]) / 2
            label_segment(segment_middle, segment_duration)
            segment_start = index + 1

    segment_end = len(times) - 1
    segment_duration = times[segment_end] - times[segment_start] + normal_step
    segment_middle = (times[segment_start] + times[segment_end]) / 2
    label_segment(segment_middle, segment_duration)

    for gap_start, gap_end, missing_duration in shorter_gaps:
        start_hours = (gap_start - times[0]) / 3600.0
        end_hours = (gap_end - times[0]) / 3600.0
        axis.axvspan(start_hours, end_hours, color='orange', alpha=0.25)
        axis.annotate(f'{missing_duration / 60:.1f} min',
                      xy=((start_hours + end_hours) / 2, 0.5),
                      ha='center', va='center', color='darkorange',
                      rotation=90, fontsize=7,
                      bbox=dict(facecolor='white', alpha=0.75,
                                edgecolor='none', pad=1))

    for gap_start, gap_end, missing_duration in gaps:
        start_hours = (gap_start - times[0]) / 3600.0
        end_hours = (gap_end - times[0]) / 3600.0
        axis.axvspan(start_hours, end_hours, color='tab:red', alpha=0.2)
        axis.annotate(f'{missing_duration / 60:.1f} min',
                      xy=((start_hours + end_hours) / 2, 0.5),
                      ha='center', va='center', color='tab:red',
                      rotation=90, fontsize=7,
                      bbox=dict(facecolor='white', alpha=0.75,
                                edgecolor='none', pad=1))

    axis.set_xlabel('Time since start (hours)')
    axis.set_ylabel('Complete baseline slot')
    axis.set_yticks([0, 1])
    axis.set_yticklabels(['incomplete', 'complete'])
    axis.set_ylim(-0.05, 1.2)
    axis.set_title(f'MS time coverage: {os.path.basename(ms.rstrip(os.sep))}')
    axis.legend(handles=[
        Patch(facecolor='tab:red', alpha=0.2,
              label='No visibility data (significant gap)'),
        Patch(facecolor='orange', alpha=0.25,
              label='No visibility data (shorter gap)')
    ], loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8,
        frameon=True)
    figure.tight_layout(rect=(0, 0, 0.8, 1))

    if output_path is not None:
        figure.savefig(output_path, dpi=150)
        plt.close(figure)
        return output_path
    return figure


def _shadems_environment():
    """Environment for shadems with a per-user Numba cache directory.

    datashader compiles Numba functions with cache=True. Numba names the cache
    subdirectory after the source path only, so with a shared NUMBA_CACHE_DIR
    (e.g. /tmp, as set in some containers) the directory created by the first
    user on a node is read-only for everyone else, and importing datashader
    fails with "cannot cache function ... no locator available".
    """
    env = os.environ.copy()
    cache_dir = os.path.join(tempfile.gettempdir(), f'numba_cache_{os.getuid()}')
    try:
        os.makedirs(cache_dir, exist_ok=True)
        env['NUMBA_CACHE_DIR'] = cache_dir
    except OSError as exc:
        get_logger().warning('Could not create Numba cache directory %s: %s', cache_dir, exc)
    return env


def _subprocess_error_summary(stderr):
    """Put the last non-empty stderr line (normally the exception) first, then the full text."""
    lines = [line for line in (stderr or '').strip().splitlines() if line.strip()]
    if not lines:
        return ''
    return lines[-1].strip() + '\n' + '\n'.join(lines)


@_track_resource_step("UV-coverage plots")
def plot_UV_coverage(mslist):
    """Create a shadeMS UV-coverage plot for each input Measurement Set."""
    try:
        os.makedirs('plots', exist_ok=True)
        # shadems always writes log-shadems.txt to its working directory: run it in logs/
        os.makedirs('logs', exist_ok=True)
    except OSError as exc:
        get_logger().error('Could not create plots/logs directory for UV-coverage plots: %s', exc)
        return

    shadems_env = _shadems_environment()
    for ms in mslist:
        ms_path = os.fspath(ms)
        ms_basename = os.path.basename(os.path.normpath(ms_path))
        ms_extension = os.path.splitext(ms_basename)[1]
        plot_path = os.path.join('plots', f'UVcoverage_{ms_basename}.png')
        command = [
            'shadems',
            '--xaxis', 'u',
            '--yaxis', 'v',
            '--cmap', 'kbc',
            '-j', str(max(1, allocated_cpu_count() // 2)),
            '--dir', os.path.abspath('plots'),
            '--png', f'UVcoverage_{{ms}}{ms_extension}.png',
            '--fontsize', '20',
            os.path.abspath(ms_path),
        ]
        get_logger().info('Generating UV-coverage plot for %s', ms_path)
        try:
            result = subprocess.run(
                command,
                stderr=subprocess.PIPE,
                text=True,
                cwd='logs',
                env=shadems_env,
            )
        except FileNotFoundError as exc:
            get_logger().error(
                'Cannot generate UV-coverage plots because shadems is unavailable: %s',
                exc,
            )
            return
        except OSError as exc:
            get_logger().error('Could not run shadems for %s: %s', ms_path, exc)
            continue

        if result.returncode != 0:
            error_detail = _subprocess_error_summary(result.stderr)
            get_logger().error(
                'shadems failed for %s with exit status %d%s',
                ms_path,
                result.returncode,
                ': ' + error_detail if error_detail else '',
            )
            continue
        if not os.path.isfile(plot_path):
            get_logger().error(
                'shadems completed for %s but did not create the expected plot %s',
                ms_path,
                plot_path,
            )
            continue
        get_logger().info('Saved UV-coverage plot for %s to %s', ms_path, plot_path)


def selfcal_animatedgif(fitsstr, outname):
    """
    Generates an animated GIF from a FITS file using the DS9 visualization tool.

    This function constructs a command to run DS9 with specific parameters to
    create an animated GIF from the provided FITS file. The GIF is saved to the
    specified output file.

    Parameters
    ----------
    fitsstr : str
        The path to the input FITS file.
    outname : str
        The name of the output GIF file.

    Returns
    -------
    None
    """
    limit_min = -250e-6
    limit_max = 2.5e-2
    cmd = 'ds9 ' + fitsstr + ' '
    cmd += '-single -view basic -frame first -geometry 800x800 -zoom to fit -sqrt -scale limits '
    cmd += str(limit_max) + ' ' + str(limit_max) + ' '
    cmd += '-cmap ch05m151008 -colorbar lock yes -frame lock wcs '
    cmd += '-lock scalelimits yes -movie frame gif 10 '
    cmd += outname + ' -quit'
    run(cmd)
    return


def _mjy_tick(value, _position=None):
    """Colour bar tick label in mJy for a value in Jy."""
    return f'{round(1e3 * value, 9):g}'.replace('-', '\N{MINUS SIGN}')


def plotimage_astropy(fitsimagename, outplotname, mask=None, regionfile=None, \
                      cmap='bone', regioncolor='yellow', minmax=None, regionalpha=0.6):
    """
    Plot a FITS image with Astropy-aware coordinates and regions.

    Parameters
    ----------
    fitsimagename : str
        FITS image path.
    outplotname : str
        Output plot path.
    mask : str, optional
        FITS mask path.
    regionfile : str, optional
        Region file to overlay.
    cmap : str, optional
        Matplotlib colormap.
    regioncolor : str, optional
        Region overlay color.
    minmax : tuple, optional
        Display minimum and maximum.
    regionalpha : float, optional
        Region overlay transparency.

    Returns
    -------
    None
        The plot is written to disk.
    """

    # image noise info
    hdulist = fits.open(fitsimagename)
    imagenoiseinfo = findrms(np.ndarray.flatten(hdulist[0].data))
    
    try:
        get_logger().info(fitsimagename + ' Max image: ' + str(np.max(np.ndarray.flatten(hdulist[0].data))))
        get_logger().info(fitsimagename + ' Min image: ' + str(np.min(np.ndarray.flatten(hdulist[0].data))))
        get_logger().info(fitsimagename + ' RMS noise: ' + str(imagenoiseinfo))
    except Exception:
        pass # so we can also use the function without a logger open

    hdulist = flatten(fits.open(fitsimagename))

    data = fits.getdata(fitsimagename)
    head = fits.getheader(fitsimagename)
    f = plt.figure()
    ax = f.add_subplot(111, projection=WCS(hdulist.header) ) #, slices=('x', 'y', 0, 0))
    if minmax is None:
        img = ax.imshow(data[0, 0, :, :], cmap=cmap, vmax=16 * imagenoiseinfo, vmin=-6 * imagenoiseinfo)
        ax.set_title(fitsimagename + ' (noise = {:.3g} mJy/beam)'.format(imagenoiseinfo * 1e3),fontsize=6)
    else:
        img = ax.imshow(data[0, 0, :, :], cmap=cmap, vmax=minmax[1], vmin=minmax[0])
        #ax.set_title(fitsimagename, fontsize=6)
        ax.set_title(fitsimagename + ' (noise = {:.3g} mJy/beam)'.format(imagenoiseinfo * 1e3),fontsize=6)
    
    ax.grid(True)
    ax.coords[0].set_axislabel_position('b') # for some reason this needs to be hardcoded, otherwise RA gets on top axis
    ax.coords[0].set_ticks_position('bt')
    ax.coords[0].set_ticklabel_position('b') # for some reason this needs to be hardcoded, otherwise RA gets on top axis
    
    ax.set_xlabel('Right Ascension (J2000)')
    ax.set_ylabel('Declination (J2000)')
    try:
        from astropy.visualization.wcsaxes import add_beam, add_scalebar
        add_beam(ax, header=hdulist.header,  frame=True) 
    except Exception as e:
        terminal_print(f"Cannot plot beam on image, failed with error: {e}. Skipping.")

    # the image is in Jy/beam, the numbers at the colour bar in mJy/beam
    cbar = plt.colorbar(img, format=FuncFormatter(_mjy_tick))
    cbar.set_label('Flux (mJy beam$^{-1}$)')
 
    try: 
        if regionfile is not None:
            import regions  # type: ignore

            # if regionfile is a string
            if isinstance(regionfile, str):
                ds9regions = regions.Regions.read(regionfile, format='ds9')
                for ds9region in ds9regions:
                    reg = ds9region.to_pixel(WCS(hdulist.header))
                    reg.plot(ax=ax, color=regioncolor, alpha=regionalpha)
            if isinstance(regionfile, list):
                for rf in regionfile:
                    ds9regions = regions.Regions.read(rf, format='ds9')
                    for ds9region in ds9regions:
                        reg = ds9region.to_pixel(WCS(hdulist.header))
                        reg.plot(ax=ax, color=regioncolor, alpha=regionalpha)        
    except Exception as e:
        terminal_print(f"Cannot overplot facets, failed with error: {e}. Skipping.")
        
    if mask is not None:
        maskdata = fits.getdata(mask)[0, 0, :, :]
        ax.contour(maskdata, colors='red', levels=[0.1 * imagenoiseinfo], filled=False, alpha=0.6, linewidths=1)

    if os.path.isfile(outplotname + '.png'):
        Path(outplotname + '.png').unlink(missing_ok=True)  # remove existing file to avoid permission issues
    plt.savefig(outplotname, dpi=450, format='png')
    plt.close()
    return


def plotimage_plain(fitsimagename, outplotname, minmax, cmap='bone', max_pixels=2500):
    """
    Write only the image pixels of a FITS image to a PNG file.

    The PNG has no axes, grid, title, colorbar, beam, regions or mask, and
    one PNG pixel corresponds to a fixed block of image pixels. Plots of the
    same field made with the same ``minmax`` therefore line up exactly, which
    the HTML report uses to blink between self-calibration cycles.

    Parameters
    ----------
    fitsimagename : str
        FITS image path.
    outplotname : str
        Output PNG path.
    minmax : sequence of float
        Display minimum and maximum.
    cmap : str, optional
        Matplotlib colormap.
    max_pixels : int, optional
        Larger images are block-averaged so neither PNG axis exceeds this size.

    Returns
    -------
    None
        The plot is written to disk.
    """
    data = np.asarray(fits.getdata(fitsimagename), dtype=np.float32)
    while data.ndim > 2:
        data = data[0]

    factor = int(np.ceil(max(data.shape) / float(max_pixels)))
    if factor > 1:
        ny = (data.shape[0] // factor) * factor
        nx = (data.shape[1] // factor) * factor
        blocks = data[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN blocks stay NaN
            data = np.nanmean(blocks, axis=(1, 3))

    if os.path.isfile(outplotname):
        Path(outplotname).unlink(missing_ok=True)  # remove existing file to avoid permission issues
    plt.imsave(outplotname, data, cmap=cmap, vmin=minmax[0], vmax=minmax[1],
               origin='lower', format='png')


def plotimage(selfcalcycle, args, stackstr='', mask=None, regionfile=None):
    """
    Plot an image using Astropy, falling back to APLpy if necessary.

    The image and reference noise image are selected from the configured
    imager and self-calibration cycle. The resulting PNG is written to the
    ``plots`` directory.

    Parameters
    ----------
    selfcalcycle : int
        Self-calibration cycle number used to select the
        image.
    args : dict
        Parsed facetselfcal options; ``imager``, ``idg``, ``imagename`` and
        ``channelsout`` select the image to plot.
    stackstr : str, optional
        Filename suffix for stacked images.
    mask : str or None, optional
        FITS clean-mask image to overlay as red
        contours. It is only drawn when it has the size of the image:
        WSClean imaging skips a mask with another size (e.g. after a
        restart with a different --imsize), so no mask was used then.
    regionfile : str or None, optional
        DS9 facet-region file to overlay
        for DDE mode.
    """
    plotpngimage, plotfitsimage, plotfitsimage000 = _plotimage_names(selfcalcycle, args, stackstr)

    if mask == 'nofitsmask' or (mask is not None and not os.path.isfile(mask)):
        mask = None
    if mask is not None and get_image_size(mask) != get_image_size(plotfitsimage):
        terminal_print('Not drawing mask ' + mask + ' in the plot: its size differs from ' + plotfitsimage
                       + ', so it was not used for this image')
        mask = None

    # find noise of image000, so we can directly compare images between selfcal cycles by having a hardcoded range
    # (a run restarted with --start>0 in a directory without the cycle-0 image uses the noise of this image)
    if not os.path.isfile(plotfitsimage000):
        plotfitsimage000 = plotfitsimage
    hdulist = fits.open(plotfitsimage000)
    imagenoise = findrms(np.ndarray.flatten(hdulist[0].data))
    plotminmax = [-3.*imagenoise, 10.*imagenoise]
    hdulist.close()

    try:
        plotimage_astropy(plotfitsimage, plotpngimage, mask, regionfile=regionfile, minmax=plotminmax)
    except Exception as e:
        terminal_print(f"Astropy plotting failed with error: {e}. Switching to aplpy.")
        plotimage_aplpy(plotfitsimage, plotpngimage, mask, plotfitsimage)

    # Same image and display range without overlays, for blinking between cycles
    plainpngimage = os.path.splitext(plotpngimage)[0] + '-plain.png'
    try:
        plotimage_plain(plotfitsimage, plainpngimage, plotminmax)
    except Exception as e:
        terminal_print(f"Plain image plot failed with error: {e}. Skipping.")

    # Image centre at full resolution, for blinking between cycles in the HTML overview
    zoompngimage = os.path.splitext(plotpngimage)[0] + ZOOM_PLOT_SUFFIX
    try:
        plotimage_zoom(plotfitsimage, zoompngimage, plotminmax)
    except Exception as e:
        terminal_print(f"Zoomed image plot failed with error: {e}. Skipping.")

    # Differences with earlier cycles, to see where the image still changes
    try:
        plotcycledifferences(selfcalcycle, args, CYCLE_DIFFERENCE_SIGMA * imagenoise, stackstr=stackstr)
    except Exception as e:
        terminal_print(f"Cycle difference plots failed with error: {e}. Skipping.")

    # WR-NNLS: the region of this cycle on the image, the positive model and the CLEAN of the rest
    if args.get('auto_wrnnls') and not stackstr:
        try:
            plotwrnnlscycle(selfcalcycle, args, plotminmax)
        except Exception as e:
            terminal_print(f"WR-NNLS region plot failed with error: {e}. Skipping.")

    # Cutouts around the DDE directions for all cycles imaged so far
    if args.get('DDE') and os.path.isfile(FACETDIRECTIONS_PICKLE):
        try:
            plotdirectioncutouts(selfcalcycle, args, plotminmax, stackstr=stackstr)
        except Exception as e:
            terminal_print(f"Direction cutout plots failed with error: {e}. Skipping.")

    # earlier cycles imaged by an older facetselfcal version (before a restart) lack the plain/zoom plots
    backfill_plot_variants(selfcalcycle, args, stackstr=stackstr)


def backfill_plot_variants(upto_cycle, args, stackstr=''):
    """
    Make the missing plain and zoom PNGs of earlier selfcal cycles.

    Cycles imaged by an older facetselfcal version (for example before a restart with --start)
    have only the main PNG. The HTML overview needs the "-plain.png" and "-zoom.png" variants to
    blink and compare cycles. They are made here from the FITS images, if those still exist, with
    the same display range as plotimage.

    Parameters
    ----------
    upto_cycle : int
        Cycles 0 .. upto_cycle - 1 are checked.
    args : dict
        Parsed facetselfcal options (see plotimage).
    stackstr : str, optional
        Filename suffix for stacked images.
    """
    plotminmax = None
    for cycle in range(upto_cycle):
        plotpngimage, plotfitsimage, plotfitsimage000 = _plotimage_names(cycle, args, stackstr)
        if plotpngimage is None:
            return
        variants = [(os.path.splitext(plotpngimage)[0] + '-plain.png', plotimage_plain),
                    (os.path.splitext(plotpngimage)[0] + ZOOM_PLOT_SUFFIX, plotimage_zoom)]
        missing = [(png, func) for png, func in variants if not os.path.isfile(png)]
        if not missing:
            continue
        # the channel count can differ between cycles: try the image name with and without MFS
        if not os.path.isfile(plotfitsimage):
            alternative = plotfitsimage.replace('-MFS-image', '-image') if '-MFS-' in plotfitsimage \
                else plotfitsimage.replace('-image.fits', '-MFS-image.fits')
            if not os.path.isfile(alternative):
                continue
            plotfitsimage = alternative
        if plotminmax is None:
            name000 = plotfitsimage000 if os.path.isfile(plotfitsimage000) else plotfitsimage
            with fits.open(name000) as hdulist:
                imagenoise = findrms(np.ndarray.flatten(hdulist[0].data))
            plotminmax = [-3. * imagenoise, 10. * imagenoise]
        for png, func in missing:
            try:
                func(plotfitsimage, png, plotminmax)
                terminal_print('Made missing plot ' + png + ' for selfcal cycle ' + str(cycle))
            except Exception as e:
                terminal_print(f"Plot {png} failed with error: {e}. Skipping.")


def _plotimage_names(selfcalcycle, args, stackstr=''):
    """
    Return the PNG name, FITS image and cycle-0 FITS image used by ``plotimage``.

    Parameters
    ----------
    selfcalcycle : int
        Self-calibration cycle number.
    args : dict
        Parsed facetselfcal options; ``imager``, ``idg``, ``imagename`` and
        ``channelsout`` select the image.
    stackstr : str, optional
        Filename suffix for stacked images.

    Returns
    -------
    tuple of str
        ``(plotpngimage, plotfitsimage, plotfitsimage000)``.
    """
    plots_dir = 'plots'
    plotpngimage = plotfitsimage = plotfitsimage000 = None
    if args['imager'] == 'WSCLEAN':
        if args['idg']:
            plotpngimage = os.path.join(plots_dir, os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + stackstr + '.png')
            plotfitsimage = args['imagename'] + str(selfcalcycle).zfill(3) + stackstr + '-MFS-image.fits'
            plotfitsimage000 = args['imagename'] + str(0).zfill(3) + stackstr + '-MFS-image.fits'
        else:
            plotpngimage = os.path.join(plots_dir, os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + stackstr + '.png')
            plotfitsimage = args['imagename'] + str(selfcalcycle).zfill(3) + stackstr + '-MFS-image.fits'
            plotfitsimage000 = args['imagename'] + str(0).zfill(3) + stackstr + '-MFS-image.fits'
        if args['imager'] == 'DDFACET':
            plotpngimage = os.path.join(plots_dir, os.path.basename(args['imagename']) + str(selfcalcycle) + '.png')
            plotfitsimage = args['imagename'] + str(selfcalcycle).zfill(3) + stackstr + '.app.restored.fits'
            plotfitsimage000 = args['imagename'] + str(0).zfill(3) + stackstr + '.app.restored.fits'

        if args['channelsout'] == 1:
            plotpngimage = plotpngimage.replace('-MFS', '').replace('-I', '')
            plotfitsimage = plotfitsimage.replace('-MFS', '').replace('-I', '')    
            plotfitsimage000 = plotfitsimage000.replace('-MFS', '').replace('-I', '')
    return plotpngimage, plotfitsimage, plotfitsimage000


def _image_plane(hdulist):
    """Return the first 2D image plane of a FITS HDU list (memory-mapped when possible)."""
    data = hdulist[0].data
    while data.ndim > 2:
        data = data[0]
    return data


def _cycle_image_noise(selfcalcycle, args, stackstr, noise_history):
    """
    Return the noise of the selfcal image of one cycle, using and filling a cache.

    Parameters
    ----------
    selfcalcycle : int
        Self-calibration cycle number.
    args : dict
        Parsed facetselfcal options (see ``_plotimage_names``).
    stackstr : str
        Filename suffix for stacked images.
    noise_history : dict
        Cache ``{(stackstr, cycle): rms}``, updated in place.

    Returns
    -------
    float or None
        The image noise, or None if the image does not exist or has no usable pixels.
    """
    key = (stackstr, selfcalcycle)
    if key in noise_history:
        return noise_history[key]
    fitsimage = _plotimage_names(selfcalcycle, args, stackstr)[1]
    if fitsimage is None or not os.path.isfile(fitsimage):
        return None
    with fits.open(fitsimage, memmap=True) as hdulist:
        data = np.asarray(_image_plane(hdulist), dtype=np.float32).ravel()
    data = data[np.isfinite(data)]
    rms = float(findrms(data)) if data.size > 0 else None
    if rms is not None and not (np.isfinite(rms) and rms > 0):
        rms = None
    noise_history[key] = rms
    return rms


def check_noise_divergence(selfcalcycle, args, stackstr, noise_history, factor):
    """
    Compare the image noise of a selfcal cycle with the lowest noise of the earlier cycles.

    A large increase means that the calibration diverged. The caller then stops
    selfcal before the solve and flagging of this cycle.

    Parameters
    ----------
    selfcalcycle : int
        Self-calibration cycle whose image was just made.
    args : dict
        Parsed facetselfcal options (see ``_plotimage_names``).
    stackstr : str
        Filename suffix for stacked images.
    noise_history : dict
        Cache ``{(stackstr, cycle): rms}``, updated in place. Earlier cycles
        missing from it (for example after a restart with ``--start``) are read
        from their FITS images if these still exist.
    factor : float or None
        Maximum allowed ratio of the noise to the lowest earlier noise.
        None or a value <= 0 switches the check off.

    Returns
    -------
    tuple
        ``(diverged, ratio, best_cycle, history)``: whether the ratio exceeds
        ``factor``, the ratio (None if it could not be computed), the earlier
        cycle with the lowest noise, and ``{cycle: rms}`` for this stack.
    """
    history = {}
    if factor is None or factor <= 0 or selfcalcycle == 0:
        return False, None, None, history
    for cycle in range(selfcalcycle + 1):
        try:
            rms = _cycle_image_noise(cycle, args, stackstr, noise_history)
        except Exception as e:  # an unreadable image should never stop selfcal
            get_logger().warning('Noise check: could not read the image of cycle %d: %s' % (cycle, e))
            rms = None
        if rms is not None:
            history[cycle] = rms
    earlier = {cycle: rms for cycle, rms in history.items() if cycle < selfcalcycle}
    if selfcalcycle not in history or not earlier:
        return False, None, None, history
    best_cycle = min(earlier, key=earlier.get)
    ratio = history[selfcalcycle] / earlier[best_cycle]
    return ratio > factor, ratio, best_cycle, history


def plotimage_zoom(fitsimagename, outplotname, minmax, cmap='bone', size=ZOOM_PLOT_SIZE):
    """
    Write the central part of a FITS image at full resolution to a PNG file.

    One PNG pixel is one image pixel, so the HTML overview can show the image
    centre at 1:1 and blink between self-calibration cycles. Images with
    fewer than 1.5 times ``size`` pixels along both axes are skipped, because
    the plain PNG of those already shows enough detail.

    Parameters
    ----------
    fitsimagename : str
        FITS image path.
    outplotname : str
        Output PNG path.
    minmax : sequence of float
        Display minimum and maximum.
    cmap : str, optional
        Matplotlib colormap.
    size : int, optional
        Width and height of the central part in image pixels.

    Returns
    -------
    bool
        True if the PNG was written, False if the image is too small.
    """
    with fits.open(fitsimagename, memmap=True) as hdulist:
        plane = _image_plane(hdulist)
        ny, nx = plane.shape
        if max(nx, ny) < 1.5 * size:
            return False
        x0 = max(0, (nx - size) // 2)
        y0 = max(0, (ny - size) // 2)
        data = np.asarray(plane[y0:y0 + size, x0:x0 + size], dtype=np.float32)

    if os.path.isfile(outplotname):
        Path(outplotname).unlink(missing_ok=True)  # remove existing file to avoid permission issues
    plt.imsave(outplotname, data, cmap=cmap, vmin=minmax[0], vmax=minmax[1],
               origin='lower', format='png')
    return True


def _cutout_box(header, ra, dec, size):
    """Return the pixel box (x0, y0) of a ``size`` x ``size`` cutout centred on (ra, dec) in degrees."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        wcs = WCS(header).celestial
    x, y = wcs.all_world2pix([[ra, dec]], 0)[0]
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return int(round(x)) - size // 2, int(round(y)) - size // 2


def _read_cutout(plane, x0, y0, size):
    """Return a ``size`` x ``size`` cutout, NaN-padded where it extends beyond the image."""
    ny, nx = plane.shape
    cutout = np.full((size, size), np.nan, dtype=np.float32)
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + size, nx), min(y0 + size, ny)
    if xa >= xb or ya >= yb:
        return None
    cutout[ya - y0:yb - y0, xa - x0:xb - x0] = plane[ya:yb, xa:xb]
    return cutout


def plot_direction_cutouts(images, directions, outdir, minmax, manifest_name='cutouts.json',
                           frame_prefix='', cmap='bone', beam_factor=DIRECTION_CUTOUT_BEAMS,
                           min_pixels=64, max_pixels=400):
    """
    Write PNG cutouts around directions for a series of self-calibration images.

    One cutout is made per direction and image, all with the same linear
    display range ``minmax`` (the range of the full image plots), so cutouts
    of different directions and cycles can be compared and animated in the
    HTML overview. A direction keeps the cutout size it got when it was first
    plotted. The sizes, display range and frames are recorded in a JSON
    manifest in ``outdir``. Existing cutouts are only remade when their FITS
    image is newer or the display range changed.

    Parameters
    ----------
    images : dict
        Self-calibration cycle (int) -> FITS image path.
    directions : sequence of (float, float)
        Direction RA and Dec in degrees.
    outdir : str
        Output directory for the PNGs and the manifest.
    minmax : sequence of float
        Display minimum and maximum (Jy/beam).
    manifest_name : str, optional
        Manifest filename in ``outdir``.
    frame_prefix : str, optional
        Prefix of the PNG filenames.
    cmap : str, optional
        Matplotlib colormap.
    beam_factor : float, optional
        Cutout width in units of the restoring-beam major axis.
    min_pixels, max_pixels : int, optional
        Limits on the cutout width in image pixels.

    Returns
    -------
    dict
        The manifest.
    """
    os.makedirs(outdir, exist_ok=True)
    manifest_path = os.path.join(outdir, manifest_name)
    vmin, vmax = float(minmax[0]), float(minmax[1])
    manifest = {'directions': []}
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path) as handle:
                manifest = json.load(handle)
        except (OSError, ValueError):
            pass
    if (manifest.get('stretch') != 'linear'
            or not np.allclose([manifest.get('vmin', np.nan), manifest.get('vmax', np.nan)],
                               [vmin, vmax], rtol=1e-6, atol=0.0)):
        # cutouts made with another display range: remake them all
        manifest = {'directions': [
            {key: entry[key] for key in ('index', 'ra', 'dec', 'size', 'pixel_arcsec') if key in entry}
            for entry in manifest.get('directions', [])
        ]}
    manifest.update({'stretch': 'linear', 'vmin': vmin, 'vmax': vmax})
    entries = manifest.setdefault('directions', [])

    def find_entry(ra, dec):
        for entry in entries:
            dra = (entry['ra'] - ra + 180.0) % 360.0 - 180.0
            if np.hypot(dra * np.cos(np.radians(dec)), entry['dec'] - dec) < 1.0 / 3600.0:
                return entry
        return None

    cycles = sorted(images)
    if not cycles:
        return manifest
    latest = cycles[-1]
    for ra, dec in directions:
        ra, dec = float(ra) % 360.0, float(dec)
        entry = find_entry(ra, dec)
        if entry is None:
            entry = {'index': len(entries), 'ra': ra, 'dec': dec, 'frames': {}}
            entries.append(entry)
        frames = entry.setdefault('frames', {})
        # The latest cycle sets the cutout size of a new direction
        for cycle in [latest] + [c for c in cycles if c != latest]:
            fitsname = images[cycle]
            key = str(cycle).zfill(3)
            pngname = '{}dir{:02d}_{}.png'.format(frame_prefix, entry['index'], key)
            pngpath = os.path.join(outdir, pngname)
            if (frames.get(key) == pngname and os.path.isfile(pngpath)
                    and os.path.getmtime(pngpath) >= os.path.getmtime(fitsname)):
                continue
            with fits.open(fitsname, memmap=True) as hdulist:
                header = hdulist[0].header
                if 'size' not in entry:
                    pixel = abs(float(header['CDELT2']))
                    bmaj = float(header.get('BMAJ', 0.0)) or 10.0 * pixel
                    size = int(np.clip(beam_factor * bmaj / pixel, min_pixels, max_pixels))
                    entry['size'] = size + size % 2
                    entry['pixel_arcsec'] = pixel * 3600.0
                box = _cutout_box(header, ra, dec, entry['size'])
                cutout = None if box is None else _read_cutout(_image_plane(hdulist), box[0], box[1], entry['size'])
            if cutout is None or not np.any(np.isfinite(cutout)):
                continue
            if os.path.isfile(pngpath):
                Path(pngpath).unlink(missing_ok=True)
            plt.imsave(pngpath, cutout, cmap=cmap, vmin=vmin, vmax=vmax, origin='lower', format='png')
            frames[key] = pngname

    tmp_path = manifest_path + '.tmp'
    with open(tmp_path, 'w') as handle:
        json.dump(manifest, handle, indent=1, sort_keys=True)
    os.replace(tmp_path, manifest_path)
    return manifest


@_track_resource_step("Direction cutouts")
def plotdirectioncutouts(selfcalcycle, args, minmax, stackstr=''):
    """
    Write cutouts around the current DDE directions for cycles 0 to ``selfcalcycle``.

    The directions are read from ``facet_regions/facetdirections.p``. Earlier
    cycles are included so a direction added in a later cycle also shows how
    it looked before it was calibrated. The PNGs and the manifest go to
    ``plots/direction_cutouts`` (see ``plot_direction_cutouts``).

    Parameters
    ----------
    selfcalcycle : int
        Current self-calibration cycle.
    args : dict
        Parsed facetselfcal options.
    minmax : sequence of float
        Display minimum and maximum (Jy/beam), the range of the image plots.
    stackstr : str, optional
        Filename suffix for stacked images.
    """
    with open(FACETDIRECTIONS_PICKLE, 'rb') as handle:
        positions = np.degrees(np.asarray(pickle.load(handle), dtype=float))
    images = {}
    for cycle in range(selfcalcycle + 1):
        fitsname = _plotimage_names(cycle, args, stackstr)[1]
        if fitsname and os.path.isfile(fitsname):
            images[cycle] = fitsname
    manifest_name = 'cutouts{}.json'.format(stackstr)
    if selfcalcycle == 0:  # a new run: start from an empty manifest
        Path(os.path.join(DIRECTION_CUTOUT_DIR, manifest_name)).unlink(missing_ok=True)
    plot_direction_cutouts(images, positions.reshape(-1, 2), DIRECTION_CUTOUT_DIR, minmax,
                           manifest_name=manifest_name,
                           frame_prefix='{}_'.format(stackstr.strip('_')) if stackstr else '')


def _same_image_grid(header_a, header_b):
    """Return True if two FITS images have the same size, pixel scale and reference position."""
    for key in ('NAXIS1', 'NAXIS2', 'CTYPE1', 'CTYPE2'):
        if header_a.get(key) != header_b.get(key):
            return False
    for key in ('CRPIX1', 'CRPIX2', 'CDELT1', 'CDELT2', 'CRVAL1', 'CRVAL2'):
        a, b = header_a.get(key), header_b.get(key)
        if a is None or b is None:
            if a is not b:
                return False
            continue
        tolerance = 1e-6 * abs(float(header_a.get('CDELT2', 1.0))) if key.startswith('CRVAL') else 1e-6 * max(abs(a), 1.0)
        if abs(float(a) - float(b)) > tolerance:
            return False
    return True


def _beam_changed(header_a, header_b, rtol=0.01):
    """Return True if the restoring beams of two images differ by more than ``rtol`` (or one is missing)."""
    try:
        for key in ('BMAJ', 'BMIN'):
            if abs(float(header_a[key]) - float(header_b[key])) > rtol * float(header_b[key]):
                return True
        return abs(float(header_a.get('BPA', 0.0)) - float(header_b.get('BPA', 0.0))) > 1.0
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return False


def image_difference(newer, older, max_pixels=CYCLE_DIFFERENCE_MAX_PIXELS, strip_rows=512, sample_step=4):
    """
    Return the difference of two FITS images on the same grid, block-averaged for plotting.

    The images are read in strips of rows (memory-mapped), so two large images are never held in
    memory at once.

    Parameters
    ----------
    newer, older : str
        FITS images; the difference is ``newer - older``.
    max_pixels : int, optional
        The difference is block-averaged so neither axis exceeds this size (as plotimage_plain).
    strip_rows : int, optional
        Approximate number of image rows read at a time.
    sample_step : int, optional
        Every ``sample_step``-th pixel along both axes is used for the robust rms.

    Returns
    -------
    tuple
        ``(data, stats)``: the block-averaged difference (2D float32 array, NaN where either image
        is blank) and a dict with ``rms`` (all finite pixels, full resolution), ``rms_robust``
        (1.4826 times the median absolute deviation) and ``beam_changed``. ``(None, reason)``
        if the images are not on the same grid.
    """
    with fits.open(newer, memmap=True) as hdul_new, fits.open(older, memmap=True) as hdul_old:
        header_new, header_old = hdul_new[0].header, hdul_old[0].header
        if not _same_image_grid(header_new, header_old):
            return None, 'image grid differs'
        plane_new, plane_old = _image_plane(hdul_new), _image_plane(hdul_old)
        ny_full, nx_full = plane_new.shape
        factor = max(1, int(np.ceil(max(ny_full, nx_full) / float(max_pixels))))
        ny, nx = (ny_full // factor) * factor, (nx_full // factor) * factor
        step = factor * max(1, strip_rows // factor)
        blocks, samples = [], []
        sum_sq, count = 0.0, 0
        for row in range(0, ny, step):
            stop = min(row + step, ny)
            diff = (np.asarray(plane_new[row:stop, :nx], dtype=np.float32)
                    - np.asarray(plane_old[row:stop, :nx], dtype=np.float32))
            finite = np.isfinite(diff)
            sum_sq += float(np.sum(np.square(diff[finite], dtype=np.float64)))
            count += int(np.count_nonzero(finite))
            sample = diff[::sample_step, ::sample_step]
            samples.append(sample[np.isfinite(sample)])
            if factor > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN blocks stay NaN
                    diff = np.nanmean(diff.reshape((stop - row) // factor, factor, nx // factor, factor),
                                      axis=(1, 3))
            blocks.append(diff.astype(np.float32))
        beam_changed = _beam_changed(header_new, header_old)
    samples = np.concatenate(samples) if samples else np.array([], dtype=np.float32)
    stats = {'rms': float(np.sqrt(sum_sq / count)) if count else None,
             'rms_robust': (float(1.4826 * np.median(np.abs(samples - np.median(samples))))
                            if samples.size else None),
             'beam_changed': bool(beam_changed)}
    return np.concatenate(blocks, axis=0), stats


def _save_diverging_png(data, pngpath, vrange, cmap=CYCLE_DIFFERENCE_CMAP, blank=(224, 224, 224)):
    """
    Write a 2D array as an 8-bit palette PNG with a symmetric colour scale from -vrange to +vrange.

    A palette PNG is a few times smaller than the RGBA PNG of plt.imsave. Row 0 of ``data`` is the
    bottom of the image (origin='lower'); NaN pixels get the colour ``blank``.
    """
    from PIL import Image
    finite = np.isfinite(data)
    index = np.zeros(data.shape, dtype=np.uint8)
    index[finite] = np.clip(np.round((data[finite] / (2.0 * vrange) + 0.5) * 254.0), 0, 254).astype(np.uint8)
    index[~finite] = 255
    lut = np.round(matplotlib.colormaps[cmap](np.linspace(0.0, 1.0, 255))[:, :3] * 255.0).astype(np.uint8)
    palette = np.vstack([lut, np.asarray(blank, dtype=np.uint8)[None, :]])
    image = Image.fromarray(np.ascontiguousarray(index[::-1]))  # mode L; putpalette makes it P
    image.putpalette(palette.ravel().tolist())
    if os.path.isfile(pngpath):
        Path(pngpath).unlink(missing_ok=True)
    image.save(pngpath, format='PNG', optimize=True)


def plot_cycle_differences(images, outdir, vrange, lags=CYCLE_DIFFERENCE_LAGS, manifest_name='differences.json',
                           frame_prefix='', cmap=CYCLE_DIFFERENCE_CMAP, max_pixels=CYCLE_DIFFERENCE_MAX_PIXELS,
                           versus_first=True):
    """
    Write difference images between self-calibration cycles and a JSON manifest.

    For every cycle N and lag L in ``lags`` with an image of cycle N - L, the PNG shows image N minus
    image N - L (with ``versus_first`` also image N minus the image of the first cycle) with a symmetric colour scale (red: brighter in cycle N, blue: fainter). All PNGs share
    the display range, so the differences of successive cycles can be compared: they shrink as selfcal
    converges. A second PNG ("<name>-panel.png") shows the same difference with its own range,
    +-CYCLE_DIFFERENCE_PANEL_SIGMA times its robust rms, so the structure of small late differences is
    visible too. One PNG pixel is a fixed block of image pixels, as in the plain image plots. The
    manifest records per difference the cycles, the PNGs, their ranges and the rms. Existing PNGs
    are only remade when one of their FITS images is newer or the display range changed.

    Parameters
    ----------
    images : dict
        Self-calibration cycle (int) -> FITS image path.
    outdir : str
        Output directory for the PNGs and the manifest.
    vrange : float
        Display range: the colour scale runs from -vrange to +vrange (Jy/beam).
    lags : sequence of int, optional
        Cycle steps to difference.
    manifest_name : str, optional
        Manifest filename in ``outdir``.
    frame_prefix : str, optional
        Prefix of the PNG filenames.
    cmap : str, optional
        Matplotlib diverging colormap.
    max_pixels : int, optional
        Block-average larger images so neither PNG axis exceeds this size.
    versus_first : bool, optional
        Also difference every cycle with the first cycle in ``images``.

    Returns
    -------
    dict
        The manifest.
    """
    os.makedirs(outdir, exist_ok=True)
    manifest_path = os.path.join(outdir, manifest_name)
    vrange = float(vrange)
    manifest = {}
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path) as handle:
                manifest = json.load(handle)
        except (OSError, ValueError):
            manifest = {}
    if (not isinstance(manifest.get('differences'), dict) or manifest.get('cmap') != cmap
            or manifest.get('panel_sigma') != CYCLE_DIFFERENCE_PANEL_SIGMA
            or not np.isclose(manifest.get('vmax', np.nan), vrange, rtol=1e-6, atol=0.0)):
        manifest = {'differences': {}}  # made with another display range: remake them all
    first = min(images) if images else None
    manifest.update({'vmin': -vrange, 'vmax': vrange, 'cmap': cmap, 'unit': 'Jy/beam',
                     'panel_sigma': CYCLE_DIFFERENCE_PANEL_SIGMA, 'lags': [int(lag) for lag in lags]})
    if versus_first and first is not None:
        manifest['first'] = int(first)
    else:
        manifest.pop('first', None)
    differences = manifest['differences']
    # entries of cycles without an image (a restarted run that has not reached them yet) are stale,
    # as are entries of a cycle step or first cycle no longer asked for
    for key in [key for key, entry in differences.items()
                if entry.get('cycle') not in images or entry.get('reference') not in images
                or (entry.get('lag') not in manifest['lags'] and entry.get('reference') != manifest.get('first'))]:
        differences.pop(key)
    for cycle in sorted(images):
        references = {cycle - int(lag) for lag in lags}
        if versus_first and first is not None:
            references.add(first)
        for reference in sorted(references, reverse=True):
            if reference >= cycle or reference not in images:
                continue
            key = '{:03d}-{:03d}'.format(cycle, reference)
            pngname = '{}diff_{:03d}_{:03d}.png'.format(frame_prefix, cycle, reference)
            pngpath = os.path.join(outdir, pngname)
            entry = differences.get(key, {})
            newest_input = max(os.path.getmtime(images[cycle]), os.path.getmtime(images[reference]))
            if (entry.get('png') == pngname and os.path.isfile(pngpath) and os.path.getmtime(pngpath) >= newest_input
                    and (not entry.get('png_panel') or os.path.isfile(os.path.join(outdir, entry['png_panel'])))):
                continue
            if entry.get('skipped') and entry.get('checked', 0) >= newest_input:
                continue
            data, stats = image_difference(images[cycle], images[reference], max_pixels=max_pixels)
            entry = {'cycle': cycle, 'reference': reference, 'lag': cycle - reference}
            if data is None:
                entry.update({'skipped': stats, 'checked': newest_input})
                terminal_print('No difference image of cycle {} and {}: {}'.format(cycle, reference, stats))
            else:
                entry.update(stats)
                _save_diverging_png(data, pngpath, vrange, cmap)
                entry['png'] = pngname
                panel_range = CYCLE_DIFFERENCE_PANEL_SIGMA * (stats['rms_robust'] or stats['rms'] or 0.0)
                if panel_range > 0:
                    panel_name = pngname[:-len('.png')] + '-panel.png'
                    _save_diverging_png(data, os.path.join(outdir, panel_name), panel_range, cmap)
                    entry.update({'png_panel': panel_name, 'panel_vmax': panel_range})
            differences[key] = entry

    tmp_path = manifest_path + '.tmp'
    with open(tmp_path, 'w') as handle:
        json.dump(manifest, handle, indent=1, sort_keys=True)
    os.replace(tmp_path, manifest_path)
    return manifest


def _existing_plot_image(cycle, args, stackstr=''):
    """Return the FITS image ``plotimage`` uses for a cycle, or None if it does not exist.

    The channel count can differ between cycles, so the name is tried with and without MFS.
    """
    fitsname = _plotimage_names(cycle, args, stackstr)[1]
    if fitsname is None:
        return None
    if os.path.isfile(fitsname):
        return fitsname
    alternative = fitsname.replace('-MFS-image', '-image') if '-MFS-' in fitsname \
        else fitsname.replace('-image.fits', '-MFS-image.fits')
    return alternative if os.path.isfile(alternative) else None


def _read_fits_box(fitsname, y0, y1, x0, x1):
    """The pixels [y0:y1, x0:x1] of the first image plane of a FITS file (float32), or None if it is missing."""
    if fitsname is None or not os.path.isfile(fitsname):
        return None
    with fits.open(fitsname, memmap=True) as hdulist:
        return np.asarray(_image_plane(hdulist)[y0:y1, x0:x1], dtype=np.float32)


def _block_mean(data, factor):
    """Average ``data`` over blocks of ``factor`` x ``factor`` pixels (edges padded with NaN, ignored)."""
    if factor <= 1:
        return data
    ny, nx = data.shape
    py, px = (-ny) % factor, (-nx) % factor
    padded = np.pad(data, ((0, py), (0, px)), constant_values=np.nan)
    blocks = padded.reshape(padded.shape[0] // factor, factor, padded.shape[1] // factor, factor)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmean(blocks, axis=(1, 3))


def plot_wrnnls_cycle(imagebase, posfile, outname, minmax, max_pixels=WRNNLS_PLOT_MAX_PIXELS,
                      margin_beams=WRNNLS_PLOT_MARGIN_BEAMS):
    """
    Plot the WR-NNLS region of one imaging cycle and return what the HTML report shows with it.

    Three panels, cropped to the region plus ``margin_beams`` restoring beams: the restored image of the
    cycle, the positive model (MFS, weighted with the WSClean channel weights) and the image of the
    CLEAN of the data minus the positive model (``<imagebase>_coresub``). Each panel shows the region
    of the cycle (solid; the part above a few sigma in the previous image, plus the island of the
    brightest source) and the outer region it was limited from (dashed); the parts of the fit are numbered.
    The images use a symmetric-log stretch from ``minmax[0]`` to the peak, linear below 0.3 ``minmax[1]`` (three
    times the noise).

    Parameters
    ----------
    imagebase : str
        WSClean -name of the imaging cycle.
    posfile : str
        npz file of the positive model of the cycle (wrnnls_driver.prepare_wrnnls_imaging): ``X`` and the
        packed regions ``region`` and ``region_outer``. The number of output channels is that of ``X``.
    outname : str
        Output PNG path.
    minmax : sequence of float
        Display range of the image plots (-3 and 10 times the noise of the first image).
    max_pixels : int, optional
        Block-average the panels so that neither axis exceeds this many PNG pixels.
    margin_beams : float, optional
        Margin around the region in restoring-beam FWHM.

    Returns
    -------
    dict or None
        ``png``, ``crop_arcsec``, ``positive_flux`` (Jy, MFS), ``model_flux`` (Jy, MFS model including the
        positive model), ``dr_wrnnls`` and ``dr_coresub`` (peak over rms of the image and of the coresub image);
        None if the npz file has no regions (made by an older version) or no image exists.
    """
    from matplotlib.colors import SymLogNorm
    from matplotlib.lines import Line2D
    from submods import wrnnls

    saved = np.load(posfile)
    if 'region' not in saved.files or 'region_outer' not in saved.files:
        return None
    region = wrnnls.unpack_region(saved['region'], saved['region_shape'])
    outer = wrnnls.unpack_region(saved['region_outer'], saved['region_outer_shape'])
    xs = saved['X'].astype(np.float32)
    nchan = xs.shape[0]
    image = wrnnls.mfs_name(imagebase, 'image', nchan) or wrnnls.channel_names(imagebase, 'image', nchan)[0]
    if not os.path.isfile(image):
        return None
    header = fits.getheader(image)
    ny, nx = header['NAXIS2'], header['NAXIS1']
    if region.shape != (ny, nx) or outer.shape != (ny, nx) or xs.shape[1:] != (ny, nx):
        return None  # regions of another grid (a restart with another image size)
    weights = wrnnls.mfs_weights(imagebase, nchan) if nchan > 1 else np.ones(1)
    positive = np.tensordot(weights, xs, axes=1)
    info = {'positive_flux': float(positive.sum())}
    model = wrnnls.mfs_name(imagebase, 'model', nchan) or wrnnls.channel_names(imagebase, 'model', nchan)[0]
    if os.path.isfile(model):
        with fits.open(model, memmap=True) as hdulist:
            info['model_flux'] = float(np.nansum(_image_plane(hdulist)))
    info.update({'dr_' + key: value for key, value in wrnnls.wrnnls_dynamic_range_summary(imagebase, nchan).items()})

    # crop: the region plus a margin, square, inside the image
    either = region | outer
    rows, cols = np.flatnonzero(either.any(axis=1)), np.flatnonzero(either.any(axis=0))
    beam = wrnnls.beam_fwhm_pixels(header) if header.get('BMAJ') else 10.
    margin = int(np.ceil(margin_beams * beam))
    cy, cx = (rows[0] + rows[-1]) // 2, (cols[0] + cols[-1]) // 2
    half = max(rows[-1] - rows[0], cols[-1] - cols[0]) // 2 + margin
    half = min(half, max(ny, nx) // 2)
    y0, y1 = max(0, cy - half), min(ny, cy + half + 1)
    x0, x1 = max(0, cx - half), min(nx, cx + half + 1)
    factor = int(np.ceil(max(y1 - y0, x1 - x0) / float(max_pixels)))
    info['crop_arcsec'] = float(max(y1 - y0, x1 - x0) * abs(header['CDELT2']) * 3600.)

    coresub = wrnnls.coresub_base(imagebase) + image[len(imagebase):]
    panels = [(_read_fits_box(image, y0, y1, x0, x1), 'Image'),
              (positive[y0:y1, x0:x1], 'Positive model (MFS)'),
              (_read_fits_box(coresub, y0, y1, x0, x1), 'CLEAN of data minus positive model')]
    peak = float(np.nanmax(panels[0][0]))
    linthresh = max(minmax[1] * 0.3, 1e-12)
    image_norm = SymLogNorm(linthresh=linthresh, vmin=minmax[0], vmax=max(peak, 2 * linthresh), base=10)
    model_max = float(np.max(panels[1][0])) if np.any(panels[1][0] > 0) else 1.0
    model_norm = SymLogNorm(linthresh=1e-4 * model_max, vmin=0., vmax=model_max, base=10)

    # parts of the fit, numbered at their peaks (brightest first, as in the fit)
    labels = []
    try:
        full = wrnnls.read2d(image)
        parts = wrnnls.region_components(region, full, wrnnls.load_boundary(image))
        for k, part in enumerate(parts):
            py, px = np.unravel_index(np.argmax(np.where(part, full, -np.inf)), full.shape)
            labels.append((k + 1, py - y0, px - x0))
    except Exception:  # noqa: BLE001 - the numbers are only a help in the plot
        labels = []

    extent = (-0.5, x1 - x0 - 0.5, -0.5, y1 - y0 - 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), constrained_layout=True)
    for ax, (data, title) in zip(axes, panels):
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        if data is None:
            ax.text(0.5, 0.5, 'not available', ha='center', va='center', transform=ax.transAxes)
            continue
        norm = model_norm if data is panels[1][0] else image_norm
        ax.imshow(_block_mean(data, factor), origin='lower', cmap='bone' if norm is image_norm else 'magma',
                  norm=norm, extent=extent, interpolation='nearest')
        ax.contour(outer[y0:y1, x0:x1].astype(np.float32), levels=[0.5], colors='#ffbf00', linewidths=1.0,
                   linestyles='dashed')
        ax.contour(region[y0:y1, x0:x1].astype(np.float32), levels=[0.5], colors='#e8384f', linewidths=1.2)
        if len(labels) > 1:
            for number, ly, lx in labels:
                ax.annotate(str(number), (lx, ly), xytext=(6, 6), textcoords='offset points', color='white',
                            fontsize=10, fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.15', fc='black', ec='none', alpha=0.6))
    axes[0].legend(handles=[Line2D([], [], color='#e8384f', lw=1.2, label='region of this cycle'),
                            Line2D([], [], color='#ffbf00', lw=1.0, ls='--', label='outer region')],
                   loc='lower left', fontsize=8, framealpha=0.7)
    os.makedirs(os.path.dirname(outname) or '.', exist_ok=True)
    fig.savefig(outname + '.tmp.png', dpi=100)
    plt.close(fig)
    os.replace(outname + '.tmp.png', outname)
    info['png'] = outname
    return info


@_track_resource_step("WR-NNLS plot")
def plotwrnnlscycle(selfcalcycle, args, minmax):
    """
    Plot the WR-NNLS region of cycle ``selfcalcycle`` (see plot_wrnnls_cycle) if the cycle used WR-NNLS-CLEAN,
    and add the plot and the image statistics to the cycle's entry in the WR-NNLS summary.
    """
    from submods import wrnnls
    tag = os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3)
    posfile = os.path.join(wrnnls.WRNNLS_DIR, 'positive_' + tag + '.npz')
    # only cycles imaged with WR-NNLS-CLEAN in this run (not an npz file left by an earlier run in this directory)
    state = wrnnls.load_state() or {}
    if not args.get('wrnnls_active') or not 0 < state.get('start_cycle', 0) <= selfcalcycle \
            or not os.path.isfile(posfile):
        return
    imagebase = args['imagename'] + str(selfcalcycle).zfill(3)
    info = plot_wrnnls_cycle(imagebase, posfile, os.path.join(WRNNLS_PLOT_DIR, tag + '.png'), minmax)
    if info is not None:
        info.update({'cycle': int(selfcalcycle), 'image_base': imagebase})
        wrnnls.update_summary(tag, info)


@_track_resource_step("Cycle differences")
def plotcycledifferences(selfcalcycle, args, vrange, stackstr=''):
    """
    Write the difference images of cycle ``selfcalcycle`` and the earlier cycles.

    Differences of earlier cycles that are missing (for example after a restart) are made as
    well, if their FITS images still exist. The PNGs and the manifest go to
    ``plots/cycle_differences`` (see ``plot_cycle_differences``).

    Parameters
    ----------
    selfcalcycle : int
        Current self-calibration cycle.
    args : dict
        Parsed facetselfcal options.
    vrange : float
        Display range of the differences (Jy/beam): -vrange to +vrange.
    stackstr : str, optional
        Filename suffix for stacked images.
    """
    manifest_name = 'differences{}.json'.format(stackstr)
    if selfcalcycle == 0:  # a new run: start from an empty manifest
        Path(os.path.join(CYCLE_DIFFERENCE_DIR, manifest_name)).unlink(missing_ok=True)
        return
    images = {}
    for cycle in range(selfcalcycle + 1):
        fitsname = _existing_plot_image(cycle, args, stackstr)
        if fitsname is not None:
            images[cycle] = fitsname
    if selfcalcycle not in images:
        return
    plot_cycle_differences(images, CYCLE_DIFFERENCE_DIR, vrange, manifest_name=manifest_name,
                           frame_prefix='{}_'.format(stackstr.strip('_')) if stackstr else '')


def plotimage_aplpy(fitsimagename, outplotname, mask=None, rmsnoiseimage=None):
    """
    Plot a FITS image with APLpy and save it as a PNG.

    The image RMS is estimated from ``rmsnoiseimage`` when supplied, or from
    the plotted image otherwise. The output filename is formed by appending
    ``.png`` to ``outplotname``.

    Parameters
    ----------
    fitsimagename : str
        Path to the FITS image to plot.
    outplotname : str
        Output filename without the ``.png`` suffix.
    mask : str or None, optional
        FITS clean-mask image to overlay as red
        contours.
    rmsnoiseimage : str or None, optional
        FITS image from which to
        estimate the plotting noise range.
    """
    import aplpy

    # image noise for plotting
    if rmsnoiseimage is None:
        hdulist = fits.open(fitsimagename)
    else:
        hdulist = fits.open(rmsnoiseimage)
    imagenoise = findrms(np.ndarray.flatten(hdulist[0].data))
    hdulist.close()

    # image noise info
    hdulist = fits.open(fitsimagename)
    imagenoiseinfo = findrms(np.ndarray.flatten(hdulist[0].data))
    get_logger().info(fitsimagename + ' Max image: ' + str(np.max(np.ndarray.flatten(hdulist[0].data))))
    get_logger().info(fitsimagename + ' Min image: ' + str(np.min(np.ndarray.flatten(hdulist[0].data))))
    hdulist.close()

    f = aplpy.FITSFigure(fitsimagename, slices=[0, 0])
    f.show_colorscale(vmax=16 * imagenoise, vmin=-6 * imagenoise, cmap='bone')
    f.set_title(fitsimagename + ' (noise = {:.3g} mJy/beam)'.format(imagenoiseinfo * 1e3))
    try:  # to work around an aplpy error
        f.add_beam()
        f.beam.set_frame(True)
        f.beam.set_color('white')
        f.beam.set_edgecolor('black')
        f.beam.set_linewidth(1.)
    except:
        pass

    f.add_grid()
    f.grid.set_color('white')
    f.grid.set_alpha(0.5)
    f.grid.set_linewidth(0.2)
    f.add_colorbar()
    f.colorbar.set_axis_label_text('Flux (Jy beam$^{-1}$)')
    if mask is not None:
        try:
            f.show_contour(mask, colors='red', levels=[0.1 * imagenoise], filled=False, smooth=1, alpha=0.6,
                           linewidths=1)
        except:
            pass
    Path(outplotname + '.png').unlink(missing_ok=True)
    f.save(outplotname, dpi=120, format='png')
    get_logger().info(fitsimagename + ' RMS noise: ' + str(imagenoiseinfo))
    return


def create_Ateam_seperation_plots(mslist, start=0):
    """
    Create A-team and Sun, Moon, Jupiter separation plots.

    Parameters
    ----------
    mslist : list of str
        List of Measurement Sets.
    start : int, optional
        Starting self-calibration cycle.
    """
    if start != 0:
        return
    os.makedirs('plots', exist_ok=True)
    for ms in mslist:
        outputname = 'plots/Ateam_' + os.path.basename(ms) + '.png'
        try:
            run(f'python {submodpath}/check_Ateam_separation_mod.py --outputimage={outputname} {ms}')
        except Exception:
            terminal_print(f"check_Ateam_separation_mod.py does not exist")
    return
