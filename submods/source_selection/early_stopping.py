import os
import re
import shutil

import numpy as np
import pandas as pd

try:
    from ..h5_helpers.make_template_h5 import make_scalar_identity_h5
    from .selfcal_selection import get_images_solutions, get_minmax, get_rms, main as quality_check
    from .image_score import predict_nn
    from .download_neural_network import get_nn_model
except ImportError:
    from submods.h5_helpers.make_template_h5 import make_scalar_identity_h5
    from selfcal_selection import get_images_solutions, get_minmax, get_rms, main as quality_check
    from image_score import predict_nn
    from download_neural_network import get_nn_model


# Initialise in this way because of global
nn_model = None
nn_cache = None


def _parse_source_id(inp_str: str = None):
    """Try parsing ILTJhhmmss.ss±ddmmss.s source_id string"""

    try:
        parsed_inp = re.findall(r'ILTJ\d{6}\.\d{2}[+\-]\d{6}\.\d{1}', inp_str)[0]
    except IndexError:
        print(f"WARNING: {inp_str} does not contain a valid source ID")
        parsed_inp = ''

    return parsed_inp


def _initialize_nn_model(nn_model_cache: str, skip_neural_network: bool) -> None:
    """Initialize the neural network model on the first cycle."""

    global nn_model, nn_cache

    nn_cache = nn_model_cache
    if skip_neural_network:
        nn_model = None
        return

    try:
        nn_model = get_nn_model(cache=nn_model_cache)
    except (ImportError, SystemExit):
        print(
            "WARNING: Issues with downloading/getting Neural Network model.. Skipping and continue without."
            "\nMost likely due to issues with accessing cortExchange or no internet access."
        )
        nn_model = None


def _get_predict_score(images: dict,
                       cycle: int) -> float:
    """Return the neural network prediction score, or 99.9 if no model is available."""
    if nn_model is None:
        return 99.9
    score = predict_nn(images[cycle], nn_model, cache=nn_cache)
    print(f"Neural network score: {score}")
    return score


def _has_converged(df: pd.DataFrame,
                   cycle: int,
                   predict_score: float,
                   rms_ratio: float,
                   minmax_ratio: float) -> bool:
    """Return True if selfcal has converged based on quality metrics."""
    phase = df['phase'][cycle]
    return (
        (predict_score < 0.50 and phase < 0.10 and rms_ratio < 1.00 and minmax_ratio < 0.85) or
        (predict_score < 0.50 and phase < 0.20 and rms_ratio < 0.90 and minmax_ratio < 0.50) or
        (predict_score < 0.50 and phase < 0.30 and rms_ratio < 0.95 and minmax_ratio < 0.30) or
        (predict_score < 0.40 and phase < 0.50 and rms_ratio < 1.00 and minmax_ratio < 1.00) or
        (predict_score < 0.30 and phase < 0.10) or
        (phase < 0.002) or
        (phase < 0.03 and minmax_ratio < 0.10 and rms_ratio < 0.20 and predict_score == 99.9)
    )


def _has_diverged(df: pd.DataFrame,
                  cycle: int,
                  rms_ratio: float,
                  minmax_ratio: float) -> bool:
    """Return True if selfcal has diverged."""
    phase = df['phase']
    rms = df['rms']
    minmax = df['min/max']
    c = cycle
    return (
        (rms[c-3] < rms[c] and rms[c-2] < rms[c] and rms[c-1] < rms[c] and
         minmax[c-3] < minmax[c] and minmax[c-2] < minmax[c] and minmax[c-1] < minmax[c]) or
        (minmax_ratio > 1.0 and rms_ratio > 1.0) or
        (phase[c-3] < phase[c] and phase[c-2] < phase[c] and phase[c-1] < phase[c])
    )


def _save_best(mergedh5: list,
               images: list,
               skymodels: list,
               cycle: int,
               template_h5: str) -> None:
    """
    Save the image and skymodel of a cycle with the solutions that made that image (those of the cycle
    before) as the best outputs. Cycle 0 had no solutions applied: then save scalar phases 0 and
    amplitudes 1, on the axes of template_h5.
    """
    source_id = _parse_source_id(mergedh5[0]) + "_"
    dst_h5 = f'h5_solutions/best_{source_id}solutions.h5'
    best_image = f'fits_images/best_{images[cycle].split("/")[-1]}'
    if cycle == 0:
        print(f'Best cycle 0 (no solutions applied): scalar phases 0 and amplitudes 1 --> {dst_h5}')
        make_scalar_identity_h5(template_h5, dst_h5)
    else:
        print(f'Best cycle {cycle}: {mergedh5[cycle - 1]} --> {dst_h5}')
        shutil.copy(mergedh5[cycle - 1], dst_h5)
    shutil.copy(images[cycle], best_image)

    # the skymodel of the same image (WSClean does not write one for every configuration)
    image_prefix = os.path.basename(images[cycle]).split('-MFS')[0] + '-sources'
    skymodel = next((sm for sm in skymodels if os.path.basename(sm).startswith(image_prefix)), None)
    if skymodel is None:
        print(f'ERROR: early stopping found no skymodel of {images[cycle]}, so no best_ skymodel is saved. '
              'WSClean writes a source list only with --fitspectralpol > 0 and without full-pol imaging.')
    else:
        shutil.copy(skymodel, f'fits_images/best_{os.path.basename(skymodel)}')


def _best_image_cycle(rms, minmax) -> int:
    """Cycle with the best image: the later of the cycles with the lowest |min/max| and the lowest rms."""
    return int(max(np.argmin(minmax), np.argmin(rms)))


def _log_best_cycle(df: pd.DataFrame) -> None:
    """Log which cycle produced the best image and solutions."""
    print(f"Best image: Cycle {_best_image_cycle(df['rms'], df['min/max'])}")
    print(f"Best solutions: Cycle {df['phase'].argmin()}")


def early_stopping(station: str = 'international',
                   cycle: int = None,
                   start_cycle: int = None,
                   end_cycle: int = None,
                   nn_model_cache: str = None,
                   skip_neural_network: bool = None,
                   images: list = None,
                   skymodels: list = None,
                   mergedh5: list = None,
                   template_h5: str = None) -> bool:
    """
    Determine early-stopping based on Neural Network image validation and image-based metrics.

    :param station: Station groups: 'international' or dutch stations
    :param cycle: cycle number
    :param start_cycle: start cycle
    :param end_cycle: end cycle
    :param nn_model_cache: neural network model cache
    :param skip_neural_network: skip use of neural network model
    :param template_h5: h5parm whose axes are used for the identity solutions when cycle 0 is the best
    :return: True to stop, False to continue
    """

    if cycle == start_cycle:
        _initialize_nn_model(nn_model_cache, skip_neural_network)

    # Check if first image is already clearly good according to the Neural Network
    if cycle == 0:
        predict_score = _get_predict_score(images, 0)
        if predict_score < 0.4:
            _save_best(mergedh5, images, skymodels, cycle, template_h5)
            return True

    # If first cycle was not good enough, we need 3 cycles to be completed before we continue with early stopping
    if cycle <= 3:
        if cycle >= end_cycle - 1:
            _save_best(mergedh5, images, skymodels, cycle, template_h5)
        return False

    qualitymetrics = quality_check(mergedh5, images, station)
    df = pd.read_csv(f"./selfcal_quality_plots/selfcal_performance_{qualitymetrics[0]}.csv")

    rms_ratio = df['rms'][cycle]/df['rms'][0]
    minmax_ratio = df['min/max'][cycle]/df['min/max'][0]
    # Guard against NaN (recompute is a no-op, but preserves original behaviour)
    if minmax_ratio != minmax_ratio:
        minmax_ratio = df['min/max'][cycle]/df['min/max'][0]
        rms_ratio = df['rms'][cycle]/df['rms'][0]

    predict_score = _get_predict_score(images, cycle)

    _log_best_cycle(df)

    if _has_converged(df, cycle, predict_score, rms_ratio, minmax_ratio):
        print(f"Early-stopping at cycle {cycle}, because selfcal converged")
        _save_best(mergedh5, images, skymodels, cycle, template_h5)
        return True

    if _has_diverged(df, cycle, rms_ratio, minmax_ratio):
        print(f"Early-stopping at cycle {cycle}, because selfcal starts to diverge...")
        _save_best(mergedh5, images, skymodels,
                   _best_image_cycle(df['rms'][:cycle + 1], df['min/max'][:cycle + 1]), template_h5)
        return True

    print(f"No early-stopping at cycle {cycle}")
    if cycle >= end_cycle - 1:
        _save_best(mergedh5, images, skymodels, cycle, template_h5)

    return False


def save_best_after_divergence(images: list,
                               skymodels: list,
                               mergedh5: list,
                               diverged_cycle: int,
                               template_h5: str) -> None:
    """
    Save the best outputs after selfcal stopped because the image noise diverged.

    :param diverged_cycle: cycle whose image diverged; the best cycle is chosen from the cycles before it
    :param template_h5: h5parm whose axes are used for the identity solutions when cycle 0 is the best
    """
    candidates = images[:diverged_cycle]
    best = _best_image_cycle([get_rms(im) for im in candidates], [get_minmax(im) for im in candidates])
    print(f"Calibration diverged at cycle {diverged_cycle}, best earlier cycle: {best}")
    _save_best(mergedh5, images, skymodels, best, template_h5)
