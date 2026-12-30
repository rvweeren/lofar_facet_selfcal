#!/usr/bin/env python
# rotationmeasure updates
# HTML/plots:add UV-coverage plots with shadeMS
# python3 -m venv $PWD; bin/pip install git+https://github.com/rvweeren/shadeMS/@symlog-uv-coverage
# use phase slope fitting for bandpass step?
# https://ui.adsabs.harvard.edu/abs/2022ApJ...932..110K/abstract
# python /net/rijn/data2/rvweeren/software/lofar_facet_selfcal/submods/MSChunker.py --timefraction=0.15 --mintime=1200 --mode=time L765157.ms.copy
# run with less disk-space usage, remove all but merged h5
# continue splitting functions in facetselfcal in separate modules
# time, timefreq, freq med/avg steps (via losoto)
# BDA step DP3
# Stacking check that freq and time axes are identical
# scalarphasediff solve WEIGHT_SPECTRUM_PM should not be dysco compressed! Or not update weights there...
# BLsmooth cannot smooth more than bandwidth and time smearing allows, not checked now
# bug related to sources-pb.txt in facet imaging being empty if no -apply-beam is used
# fix RR-LL referencing for flaged solutions, check for possible superterp reference station
# phase detrending.
# BLsmooth constant smooth for gain solves
# use scalarphasediff sols stats for solints? test amplitude stats as well
# uvmin, uvmax, per ms per soltype

# antidx = 0
# taql("select ANTENNA1,ANTENNA2,gntrue(FLAG)/(gntrue(FLAG)+gnfalse(FLAG)) as NFLAG from L656064_129_164MHz_uv_pre-cal.concat.ms WHERE (ANTENNA1=={:d} OR ANTENNA2=={:d}) AND ANTENNA1!=ANTENNA2".format(antidx, antidx)).getcol('NFLAG')
#read_MeerKAT_wscleanmodel_5spix('/net/lofar4/data2/rvweeren/MeerKAT/calibrated/J1939-6342_UHF.txt','J1939-6342_UHF.skymodel')
#read_MeerKAT_wscleanmodel_5spix('/net/lofar4/data2/rvweeren/MeerKAT/calibrated/J1939-6342_L.txt','J1939-6342_L.skymodel')
#read_MeerKAT_wscleanmodel_4spix('/net/lofar4/data2/rvweeren/MeerKAT/calibrated/J0408-6545_UHF.txt','J0408-6545_UHF.skymodel')
#read_MeerKAT_wscleanmodel_3spix('/net/lofar4/data2/rvweeren/MeerKAT/calibrated/J0408-6545_L.txt','J0408-6545_L.skymodel')
# S-band J1939-6342_S.skymodel and J0408-6545_S.skymodel: written with write_logpolynomial_skymodel, see their References


# example:
# python facetselfal.py -b box_18.reg --forwidefield --avgfreqstep=2 --avgtimestep=2 --smoothnessconstraint-list="[0.0,0.0,5.0]" --antennaconstraint-list="['core']" --solint-list=[1,20,120] --soltypecycles-list="[0,1,3]" --soltype-list="['tecandphase','tecandphase','scalarcomplexgain']" test.ms

# Standard library imports
import ast
import configparser
import copy
import glob
import json
import logging
import multiprocessing
import os
import os.path
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import warnings
from functools import wraps
from pathlib import Path

# avoid numexpr warning when cpu_count() exceeds its default NUMEXPR_MAX_THREADS (64); use the cores this
# process may run on (CPU affinity, e.g. a Slurm allocation) so numexpr does not start a thread per node core
try:
    _NCPU_AFFINITY = len(os.sched_getaffinity(0))
except (AttributeError, OSError):
    _NCPU_AFFINITY = multiprocessing.cpu_count()
os.environ.setdefault('NUMEXPR_MAX_THREADS', str(_NCPU_AFFINITY))

import math
import time

# Third party imports
import losoto  # type: ignore
import losoto.lib_operations  # type: ignore
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyregion
import tables
from astropy.io import fits
from astropy.table import Table
from casacore.tables import table  # type: ignore
from astropy.wcs import FITSFixedWarning

# astropy reports every FITS header keyword it fixes when it makes a WCS (for example 'datfix' setting
# MJD-OBS from DATE-OBS). The fixes are harmless and the warnings flood the output.
warnings.filterwarnings('ignore', category=FITSFixedWarning)

# Required for running with relative imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from arguments import build_parser, option_parser
from facetselfcal.report_server import ReportServer

from submods.dysco_settings import dp3_dysco_args, set_dysco_databitrate
from submods.fits_compression import compress_fits_images
from submods.ds9facetgenerator import label_facet_regions
from submods.facet_beam_models import layout_record, record_facet_layout, rescale_fpb_models
from submods.h5_helpers.h5_compression import compress_h5_directory, compress_h5parms
from submods.fair_log.config import add_config_to_h5, add_version_to_h5
from submods.h5_helpers.flagging import (flag_bad_amps, flaghighamps,
                                         flaghighamps_fulljones, flaglowamps,
                                         flaglowamps_fulljones)
from submods.h5_helpers.h5_info import (amplitude_leakage_paramdb,
                                        findrefant_core, force_close,
                                        fulljonesparmdb, has0coordinates,
                                        is_scalar_array_for_wsclean,
                                        ntimesH5, number_freqchan_h5,
                                        set_refant)
from submods.h5_helpers.modify_amplitude import (get_median_amp,
                                                 normamplitudes,
                                                 normamplitudes_withmatrix,
                                                 normslope_withmatrix)
from submods.h5_helpers.modify_delay import fix_delayreference
from submods.h5_helpers.modify_phase import (fix_phasereference,
                                             makephasediffh5,
                                             phasediffh5_to_linear)
from submods.h5_helpers.modify_rotation import (fix_rotationmeasurereference,
                                                fix_rotationreference,
                                                fix_weights_rotationh5,
                                                fix_weights_rotationmeasureh5,
                                                rotationmeasure_to_phase)
from submods.h5_helpers.modify_tec import fix_tecreference
from submods.h5_helpers.multidir_h5 import is_multidir, same_weights_multidir
from submods.h5_helpers.multidir_merge import (
    copy_over_solutions_from_skipped_directions, fill_skipped_directions,
    merge_splitted_h5_ordered)
from submods.h5_helpers.nan_values import (remove_nans,
                                           removenans_amplitude_leakage,
                                           removenans_fulljones)
from submods.h5_helpers.overwrite_table import (copy_over_source_direction_h5,
                                                set_weights_h5_to_one)
from submods.h5_helpers.pol_basis import set_h5_pol_basis
from submods.h5_helpers.reset_h5parm_structure import fix_h5
from submods.h5_helpers.reset_solutions import (resetsolsfordir,
                                                resetsolsforstations)
from submods.h5_helpers.split_h5 import split_multidir
from submods.h5_helpers.update_sources import (update_sourcedir_h5_dde,
                                               update_sourcedirname_h5_dde)
from submods.h5_merger import merge_h5
from submods.source_selection.early_stopping import early_stopping, save_best_after_divergence
from submods.source_selection.phasediff_output import GetSolint
from submods.source_selection.phasediff_output import \
    generate_csv as generate_phasediff_csv
from submods.source_selection.selfcal_selection import get_images_solutions
from submods.run_control import (UPDATE_SETTINGS, apply_stop_request, config_value, continue_options,
                                  fill_stop_from_restart_state, flag_value, flag_values, option_value_error,
                                  parse_settings_update, raw_config_values, rename_handled, request_files,
                                  save_restart_state, setting_error,
                                  settings_config_path, settings_config_text, stop_request_files,
                                  write_restart_command, write_restart_next)
from submods.auto_niter import (niter_check, wsclean_logfile, update_niter, restart_niter,
                                restart_settings_check, niter_max, drop_cycles as drop_auto_niter_cycles)
from submods.wsclean_memory import decide_in_memory, in_memory_verified
from submods.runtime_utils import (_log_machine_info, _run_predict_command,
                                   allocated_cpu_count,
                                   _track_resource_phase,
                                   _track_resource_step,
                                   set_resource_phase,
                                   _with_run_directory_lock,
                                   get_resource_monitor, print_title, resource_phase, run,
                                   set_logger, set_resource_monitor,
                                   terminal_print)

# step names for the live status text and the resource chart (functions of standalone modules)
merge_h5 = _track_resource_step("Merge solutions")(merge_h5)
compress_h5parms = _track_resource_step("Compress solutions")(compress_h5parms)
from submods.ms_fixes import (changes_ms_in_place, check_equidistant_times, fix_antenna_info_gmrt, fix_antenna_positions_gmrt, fix_bad_weightspectrum,
                              fix_equidistant_times, fix_GMRT_weights,
                              fix_decreasing_frequencies, fix_interval_mismatch,
                              fix_time_axis_gmrt, fix_uvw,
                              fix_variable_reference_pointing,
                              fix_zero_weight_spectrum, get_telescope_from_ms,
                              getVarianceRRLL, regularise_mslist,
                              remove_flagged_data_startend,
                              remove_syspower, set_metadata_compression,
                              updateCrosshand)
from submods.telescopes import (describe_telescopes, everybeam_telescopes,
                                group_by_telescope, is_mixed, meerkatcal_applied,
                                mslist_of_telescope, pbcor_function_name,
                                single_telescope, telescope_of,
                                telescopes_of, unique_telescopes)
from submods import auto_gmrt
from submods.constant_interference import flag_constant_interference
from submods.data_quality import record as record_data_quality
from submods.image_stripes import record as record_image_stripes
from submods.h5_helpers.solution_flagging import flag_dead_antennas, flag_noisy_solutions
from submods.telescopes import gmrtcal_applied
from submods.fits_utils import flatten
from submods.blcal import plot_solutions as plot_blcal_solutions
from submods.blcal import read_solutions as read_blcal_solutions
from submods.calibrator_models import setjy_casa, setjy_dp3
from submods.data_import import download_MWA_beam_model
from submods.vla_helpers import get_vla_configuration, get_vla_maxconfiguration
# Not used in this file, but kept importable from facetselfcal.main for
# standalone use, e.g. "from facetselfcal.main import split_ms_spws". These are
# functions that used to be defined in this file, so that "from
# facetselfcal.main import *" as used in the wiki
# (https://github.com/rvweeren/lofar_facet_selfcal/wiki) keeps working.
from submods.calibrator_models import (  # noqa: F401
    calculate_evpa_3C286, calculate_pfrac_3C286,
    read_MeerKAT_wscleanmodel_3spix, read_MeerKAT_wscleanmodel_4spix,
    read_MeerKAT_wscleanmodel_5spix, set_polarised_model_3C286)
from submods.data_import import convert_lta_to_uvfits, gmrt_uvfits2ms  # noqa: F401
from submods.vla_helpers import (  # noqa: F401
    collect_all_frequencies, get_EVLA_IF_pair, split_ms_spws)
from submods.flagging import (  # noqa: F401
    flag_antenna_timerange_ms, flag_shadowed_antenna, flagms_startend,
    runaoflagger, uvmaxflag)
from submods.h5_helpers.flagging import (  # noqa: F401
    flag_h5_phasediff)
from submods.h5_helpers.modify_amplitude import (  # noqa: F401
    copyovergain, reset_gains_noncore)
from submods.h5_helpers.modify_phase import (  # noqa: F401
    change_refant, copyoverscalarphase, reset_phase000)
from submods.image_utils import (  # noqa: F401
    max_area_of_island, model_images, rename_models)
from submods.h5_helpers.general_utils import make_utf8  # noqa: F401
from submods.runtime_utils import (  # noqa: F401
    dp3_command_phases, dp3_workflow_step_kinds)
from submods.runtime_utils import in_tmpdir, set_tmpdir, work_path
from submods.split_irregular_timeaxis import split_ms  # noqa: F401
from submods.solve_weights import (IMAGING_SOLVE_WEIGHT_COLUMN, imaging_weights_signature,
                                   write_imaging_solve_weights)
from utils.parsers import parse_history  # noqa: F401
from submods.antenna_constraints import MeerKAT_antconstraint  # noqa: F401
from submods.h5_helpers.h5_info import check_phaseup, check_soltabs  # noqa: F401
from submods.input_checks import (  # noqa: F401
    is_ms_regularized, is_stokesdiagonal_modeltype_allowed,
    is_stokesi_modeltype_allowed, removenonms, test_antenna_averaging_factors)
from submods.skymodels import grab_coord_MS  # noqa: F401
from submods.antenna_constraints import max_in_str  # noqa: F401
from submods.runtime_utils import which  # noqa: F401
from submods.solints import remove_bad_endrounding  # noqa: F401
from submods.imaging_params import (  # noqa: F401
    declination_sensivity_factor, get_fractional_bandwidth, getdeclinationms,
    is_binary, round_up_to_even, write_RMsynthesis_weights)
from submods.facet_directions import (  # noqa: F401
    MeerKAT_autodetect_highDR, create_homogenized_facetdirections,
    determine_compactsource_flux, split_facetdirections)
from submods.image_utils import (  # noqa: F401
    get_image_dynamicrange, getlargestislandsize, makemask_extended)
from submods.losoto_helpers import (  # noqa: F401
    create_losoto_beamcorparset, losotolofarbeam)
from submods.beam import (  # noqa: F401
    beam_keywords, beamcormodel, create_beamcortemplate, fixbeam_ST001)
from submods.antenna_constraints import (  # noqa: F401
    filter_baseline_str_removestations)
from submods.flagging import (  # noqa: F401
    return_antennas_highflaggingpercentage)
from submods.ms_columns import _get_stack_groups, check_stack_frequency_axes, mscolexist  # noqa: F401
from submods.skymodels import getregioncenter  # noqa: F401
from submods.ms_info import (  # noqa: F401
    get_chan_freqs, getAntennas, number_of_unique_obsids)
from submods.ms_operations import (  # noqa: F401
    add_dummyms, bda_mslist, concat_ms_from_same_obs, create_pointing_list,
    findfreqavg, getobsmslist, removestartendms, split_columns, timebase)
from submods.h5_helpers.solution_tools import (  # noqa: F401
    FFTdelayfinder, findamplitudenoise, smoothsols)
from submods.applycal import (  # noqa: F401
    closest_arrayvals, find_closest_ddsol, find_closest_H5time_toms,
    h5flags2ms)
from submods.ms_columns import (  # noqa: F401
    normalize_data_bymodel, stackMS_taql)
from submods.ms_fixes import (  # noqa: F401
    check_equidistant_times, fix_twopol_ms, is_two_pol_ms,
    parse_bad_freq_ranges, remove_antennas)
from submods.plotting import (  # noqa: F401
    backfill_plot_variants, plot_ms_time_coverage, plotimage_aplpy, selfcal_animatedgif)
from submods.skymodels import (  # noqa: F401
    getGSM, makeBBSmodelforFITS, makeBBSmodelforTGSS, makeBBSmodelforVLASS,
    mslist_return_stack)
from submods.smearing import (  # noqa: F401
    get_resolution, get_time_preavg_factor_LTAdata, get_uvwmax, isfloat,
    smearing_bandwidth, smearing_time, smearing_time_ms,
    smearing_time_ms_imsize)
from submods.solints import (  # noqa: F401
    find_nearest, getms_amp_stats, getms_phase_stats, getmsmodelinfo,
    return_soltype_index)
from submods.plotting import (check_large_timegaps_ms, check_noise_divergence,
                              create_Ateam_seperation_plots, plot_UV_coverage,
                              plotimage, plotimage_astropy)
from submods.image_utils import (checkforzerocleancomponents,
                                 clean_up_images, findrms, fix_fpb_images,
                                 frequencies_from_models, get_image_size,
                                 getimsize, groupskymodel, gunzip_model_images, gzip_model_images,
                                 mask_region, mask_region_inv,
                                 modify_freqs_from_ms, removenegativefrommodel,
                                 removeneNaNfrommodel, sky_unit_models)
from submods.ms_columns import (addcol, create_phase_column,
                                create_phasediff_column,
                                create_weight_spectrum,
                                remove_column_ms, stackwrapper)
from submods.beam import beamcor_and_lin2circ, set_beamcor
from submods.model_columns import (create_empty_fitsimage,
                                   create_MODEL_DATA_PDIFF, predictsky,
                                   remove_model_columns, remove_wrnnls_scratch_columns,
                                   set_constant_model_column,
                                   set_DDE_predict_skymodel_solve,
                                   set_modelstoragemanager,
                                   updatemodelcols_includedir)
from submods.input_checks import (check_antenna_factors, check_applyfacetbeam,
                                  check_equidistant_freqs,
                                  check_faradayrotation_basis,
                                  check_treemf_fr,
                                  check_for_highmem_longsolint,
                                  check_if_ms_exists, check_pointing_centers,
                                  check_valid_ms, inputchecker)
from submods.imaging_params import (autodetect_highDR, calculate_restoringbeam,
                                    mask_threshold_lists, multiscale_trigger,
                                    niter_from_imsize, set_channelsout,
                                    set_fitsmask_restart, set_fitspectralpol,
                                    auto_tapertukey_blocker,
                                    update_channelsout, update_fitsmask,
                                    update_fitspectralpol, update_tapertukey,
                                    update_uvmin, auto_wrnnls_blocker, update_ddpsfgrid,
                                    warn_low_weight_channels,
                                    update_wrnnls, wrnnls_island_min_dr,
                                    ensure_wrnnls_ddpsfgrid)
from submods import wrnnls, wrnnls_driver
from submods.facet_directions import (remove_previous_run_directions,
                                      add_bright_source_to_catalog,
                                      add_peak_total_flux_to_catalog,
                                      add_source_to_catalog,
                                      auto_determine_extractregion,
                                      calibration_error_map,
                                      create_calibration_error_catalog,
                                      create_facet_directions,
                                      filter_catalog_on_flux,
                                      get_number_of_sources_in_catalog,
                                      getregionsize, merge_catalogs,
                                      parse_facetdirections,
                                      update_calibration_error_catalog,
                                      write_compactsource_flux,
                                      write_cycle_directions,
                                      write_ds9_regions)
from submods.ms_info import (check_phaseup_station, checklongbaseline,
                             choose_refant_from_ms, get_frequencies_from_ms,
                             is_linear_ms, ms_pol_basis)
from submods.ms_operations import (_write_stack_imaging_group_manifest,
                                   applycal_restart_di, archive, average,
                                   cleanup, concat_ms_wsclean_facetimaging,
                                   copy_mslist_to_tmpdir,
                                   create_splitted_ms, get_startchan_nchan,
                                   makemslist, nested_mslistforimaging,
                                   phaseup, split_multidir_ms)
from submods.antenna_constraints import (antennaconstraintstr,
                                         available_antennaconstraints)
from submods.h5_helpers.solution_tools import (compute_markersize,
                                                find_bad_deviating_antennas)
from submods.applycal import (applycal, build_applycal_dde_cmd,
                              corrupt_modelcolumns, create_mergeparmdbname,
                              preapply, preapply_bandpass, time_match_mstoH5)
from submods.skymodels import (set_MeerKAT_bandpass_skymodel,
                               set_skymodels_external_surveys)
from submods.solints import (auto_determinesolints, format_nchan,
                             format_solint, per_solve_value, set_default_uvmin, setinitial_solint,
                             tweak_solints, tweak_solints_single)
from submods.polalign_run import (MODEL_COLUMN as POLALIGN_MODEL_COLUMN, channel_grid as polalign_channel_grid,
                                  subgrid as polalign_subgrid, predict_model_links as polalign_predict_model_links,
                                  auto_blocker as polalign_auto_blocker, auto_solint as polalign_auto_solint,
                                  h5_polalign, set_h5_polalign, polalign_applied, mark_polalign_applied,
                                  last_cycles_start as polalign_last_cycles_start,
                                  model_imsize as polalign_model_imsize, _time_range as polalign_time_range,
                                  gauge_and_write as polalign_gauge_and_write, mask_model as polalign_mask_model,
                                  model_freqrange as polalign_model_freqrange,
                                  model_radius as polalign_model_radius,
                                  MULTISCALE_MAXSCALES as POLALIGN_MULTISCALE_MAXSCALES,
                                  model_imaging_command as polalign_model_imaging_command,
                                  observation_groups as polalign_observation_groups,
                                  parse_duration as polalign_parse_duration,
                                  rm_deconvolution_available as polalign_rm_deconvolution_available,
                                  ms_channel_frequencies, predict_command as polalign_predict_command,
                                  reference_index as polalign_reference_index,
                                  solve_command as polalign_solve_command)
from submods.smearing import (bandwidthsmearing,
                              compute_distance_to_pointingcenter,
                              report_bandwidth_smearing,
                              report_time_smearing)
from submods.primary_beam import (MeerKAT_pbcor, VLA_pbcor, primary_beam_fwhm_deg, uGMRT_pbcor,
                                  write_primarybeam_info)
from submods.flagging import (aoflagger_column, clip_DATA,
                              compute_flagging_statistics,
                              create_backup_flag_col, flag_antenna_taql,
                              flag_autocorr, flag_smeared_data,
                              flag_uGMRT_badfreqs)

# Modules
from facetselfcal.plotting.plot_single_solution import plot_single_solution
from facetselfcal.plotting.plot_treemf import plot_treemf_solutions
from submods.losoto_runner import losoto_command
from submods.losoto_helpers import create_losoto_delayparset, create_losoto_fastphaseparset, create_losoto_FRparset, create_losoto_FRparsetplotfit, create_losoto_tecandphaseparset, create_losoto_rotationparset, tecandphaseplotter, create_losoto_tecparset, create_losoto_flag_apgridparset, create_losoto_bandpassparset, create_losoto_mediumsmoothparset, create_losoto_flag_ap_only
from submods.treemf.command import facet_dirs, treemf_command, treemf_fr_of, treemfphasediff_command

# Set logger


class _LogDirFileHandler(logging.FileHandler):
    """FileHandler that makes the directory of its file when it opens it (on the first record with
    delay=True), so that importing this module or a refused command line leaves no logs/ behind."""

    def _open(self):
        os.makedirs(os.path.dirname(self.baseFilename), exist_ok=True)
        return super()._open()


logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
file_handler = _LogDirFileHandler('logs/selfcal.log', delay=True)
formatter = logging.Formatter('%(levelname)s:%(asctime)s ---- %(message)s', datefmt='%m/%d/%Y %H:%M:%S')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
logger.setLevel(logging.DEBUG)
set_logger(logger)  # run() in submods.runtime_utils logs via this logger

_REPORT_RUN_INITIALIZED = False
_HTML_REPORT_SERVER = None
# --html-mirror directory (absolute), or None; the report is copied there after every refresh
_HTML_MIRROR = None
# set when --stop-noise-increase-factor stopped selfcal; shown in the final HTML report
_NOISE_DIVERGENCE_MESSAGE = None
# last cycle when a misc/stop request ended self-calibration (see submods/run_control.py), else None
_STOP_REQUEST_CYCLE = None

_RUN_MODE_MARKER = "facetselfcal_mode.txt"
_RUN_MODES = frozenset(("bandpass", "DDE", "standard", "meerkatcal", "vlacal", "gmrtcal"))


def _run_mode_from_args(args):
    dde = args.get("DDE")
    bandpass = args.get("bandpass")
    if not isinstance(dde, bool) or not isinstance(bandpass, bool):
        raise ValueError("The DDE and bandpass mode flags must be booleans.")
    if dde and bandpass:
        raise ValueError("--DDE and --bandpass cannot be used together.")
    if sum(bool(args.get(mode, False)) for mode in ("meerkatcal", "vlacal", "gmrtcal")) > 1:
        raise ValueError("--meerkatcal, --vlacal and --gmrtcal cannot be used together.")
    if args.get("meerkatcal", False):
        if dde or bandpass:
            raise ValueError("--meerkatcal cannot be used together with --DDE or --bandpass.")
        return "meerkatcal"
    if args.get("vlacal", False):
        if dde or bandpass:
            raise ValueError("--vlacal cannot be used together with --DDE or --bandpass.")
        return "vlacal"
    if args.get("gmrtcal", False):
        if dde or bandpass:
            raise ValueError("--gmrtcal cannot be used together with --DDE or --bandpass.")
        return "gmrtcal"
    if bandpass:
        return "bandpass"
    if dde:
        return "DDE"
    return "standard"


def _run_mode_from_config(config_path):
    mode_flags = {}
    with Path(config_path).open(encoding="utf-8") as config_file:
        for line in config_file:
            key, separator, value = line.partition("=")
            key = key.strip()
            if not separator or key not in ("DDE", "bandpass", "meerkatcal", "vlacal", "gmrtcal"):
                continue
            try:
                mode_flags[key] = ast.literal_eval(value.strip())
            except (SyntaxError, ValueError) as exc:
                raise ValueError(
                    "Could not parse the {} flag in {}.".format(key, config_path)
                ) from exc

    if "DDE" not in mode_flags:
        raise ValueError(
            "{} does not contain a DDE mode flag.".format(config_path)
        )
    mode_flags.setdefault("bandpass", False)
    return _run_mode_from_args(mode_flags)


def _validate_run_mode(recorded_mode, requested_mode, source):
    if recorded_mode not in _RUN_MODES:
        raise ValueError(
            "{} contains unrecognized run mode {!r}; expected one of {}.".format(
                source, recorded_mode, ", ".join(sorted(_RUN_MODES))
            )
        )
    if recorded_mode != requested_mode:
        raise ValueError(
            "This directory is already associated with the {!r} mode ({}) and "
            "cannot be used for a {!r} run. Use a new, clean run directory to "
            "change modes.".format(recorded_mode, source, requested_mode)
        )


def _ensure_run_mode_marker(run_directory, requested_mode):
    if requested_mode not in _RUN_MODES:
        raise ValueError("Unrecognized requested run mode {!r}.".format(requested_mode))

    run_directory = Path(run_directory)
    misc_directory = run_directory / "misc"
    misc_directory.mkdir(parents=True, exist_ok=True)
    marker_path = misc_directory / _RUN_MODE_MARKER

    if marker_path.exists():
        recorded_mode = marker_path.read_text(encoding="utf-8").strip()
        _validate_run_mode(recorded_mode, requested_mode, marker_path)
        return

    legacy_config = run_directory / "full_config.txt"
    if legacy_config.is_file():
        recorded_mode = _run_mode_from_config(legacy_config)
        _validate_run_mode(recorded_mode, requested_mode, legacy_config)

    try:
        with marker_path.open("x", encoding="utf-8") as marker_file:
            marker_file.write(requested_mode + "\n")
            marker_file.flush()
            os.fsync(marker_file.fileno())
    except FileExistsError:
        recorded_mode = marker_path.read_text(encoding="utf-8").strip()
        _validate_run_mode(recorded_mode, requested_mode, marker_path)


try:
    from .monitor import ResourceMonitor
    from .resource_chart import COMMAND_MARKER
    from .supervisor import RESTART_EXIT_CODE, is_supervised
except ImportError:
    try:
        from monitor import ResourceMonitor
        from resource_chart import COMMAND_MARKER
        from supervisor import RESTART_EXIT_CODE, is_supervised
    except ImportError:
        from facetselfcal.monitor import ResourceMonitor
        from facetselfcal.resource_chart import COMMAND_MARKER
        from facetselfcal.supervisor import RESTART_EXIT_CODE, is_supervised


class SettingsRestart(SystemExit):
    """Ends this process so that the run continues in a new one with updated settings."""

    def __init__(self):
        super().__init__(RESTART_EXIT_CODE)


def _configure_selfcal_log(start):
    """Configure the self-calibration log for the requested run segment.

    Parameters
    ----------
    start : int
        First self-calibration cycle. Zero archives any existing log and
        starts a new file; a positive value appends to the existing log.

    Returns
    -------
    None

    Raises
    ------
    OSError
        If the existing log cannot be archived or the new log cannot be opened.
    """
    global file_handler

    log_path = Path('logs/selfcal.log')
    logger.removeHandler(file_handler)
    file_handler.close()
    log_path.parent.mkdir(exist_ok=True)

    if start == 0 and log_path.exists():
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        archive_path = log_path.with_name(f'selfcal_{timestamp}.log')
        archive_index = 1
        while archive_path.exists():
            archive_path = log_path.with_name(f'selfcal_{timestamp}_{archive_index}.log')
            archive_index += 1
        log_path.rename(archive_path)

    mode = 'w' if start == 0 else 'a'
    file_handler = logging.FileHandler(log_path, mode=mode)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def _write_full_config(settings, resolved=True):
    """Write the run settings to ``full_config.txt`` as ``key = value`` lines.

    Called at startup, so a run that fails early still leaves a record, and
    again after automatic settings have been resolved. The file is read by the
    HTML report and copied into the merged h5parms.

    Parameters
    ----------
    settings : dict
        Run settings.
    resolved : bool, optional
        False for the startup write, which still holds defaults that basicsetup
        replaces (solve lists, imsize, ...); written as ``settings_resolved`` so
        the HTML report does not present those defaults as the run's settings.
    """
    with open("full_config.txt", "w") as file:
        for key, value in settings.items():
            file.write(f"{key} = {value}\n")
        file.write(f"settings_resolved = {bool(resolved)}\n")


def _log_command_line():
    """Log the command line of this run as a machine-readable marker.

    The HTML report reads the last marker in ``logs/selfcal.log`` to show the
    command of the current run.
    """
    logger.info(
        COMMAND_MARKER
        + json.dumps(
            {"argv": sys.argv, "cwd": os.getcwd(), "epoch": time.time()},
            separators=(",", ":"),
        )
    )


def _prepare_html_overview(start):
    """Remove a previous HTML report before starting a new run.

    Parameters
    ----------
    start : int
        First self-calibration cycle. Existing report output is removed only
        when this value is zero.

    Returns
    -------
    None

    Raises
    ------
    OSError
        If the existing report output cannot be removed.
    """
    if start != 0:
        return

    report_directory = Path('html_overview')
    if report_directory.is_symlink() or report_directory.is_file():
        report_directory.unlink()
    elif report_directory.is_dir():
        shutil.rmtree(report_directory)


matplotlib.use('Agg')

# For NFS mounted disks
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


def parse_input_args(namespace):
    """
    Serialize an argument namespace as ``name=value`` strings.

    Parameters
    ----------
    namespace : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    list of str
        Serialized namespace entries.
    """
    return [f"{k}={repr(v)}" for k, v in vars(namespace).items()]

def insert_history_ms(ms_path, parameters=[], message='parameters', app='facetselfcal', appver='1.0.0', origin='facetselfcal (https://github.com/rvweeren/lofar_facet_selfcal)'):
    """
    Insert history in MeasurementSet

    Parameters
    ----------
    ms_path : str
        Path to the Measurement Set history table.
    parameters : list of str, optional
        Parameter entries to record in the history table.
    message : str, optional
        History message to record.
    app : str, optional
        Name of the application that produced the history entry.
    appver : str, optional
        Application version to record.
    origin : str, optional
        Software origin or URL to record.

    Returns
    -------
    None
        The history entry is appended to the Measurement Set.
    """
    history_table_path = ms_path.rstrip('/') + '/HISTORY'
    with table(history_table_path, readonly=False, ack=False) as t:

        nrows = len(t)
        t.addrows(1)

        now = time.time()
        columns = t.colnames()

        if 'TIME' in columns:
            t.putcell('TIME', nrows, now)
        if 'OBSERVATION_ID' in columns:
            t.putcell('OBSERVATION_ID', nrows, 0)
        if 'MESSAGE' in columns:
            t.putcell('MESSAGE', nrows, message)
        if 'PRIORITY' in columns:
            t.putcell('PRIORITY', nrows, 'NORMAL')
        if 'ORIGIN' in columns:
            t.putcell('ORIGIN', nrows, origin+" "+appver)
        if 'APPLICATION' in columns:
            t.putcell('APPLICATION', nrows, app)
        if 'CLI_COMMAND' in columns:
            t.putcell('CLI_COMMAND', nrows, [])
        if 'APP_PARAMS' in columns:
            t.putcell('APP_PARAMS', nrows, parameters)


def write_processing_history(cmd, version, imagebasename):
    """
    Updates the FITS headers of images matching the given basename with processing history.

    This function writes the command used for processing and the facetselfcal version into the
    primary header of each FITS file whose name matches the provided image basename pattern.
    It also adds citation information as comments in the header.

    Parameters
    ----------
    cmd : str
        The command used for processing, typically the command-line invocation.
    version : str
        The version string of facetselfcal.
    imagebasename : str
        The base name pattern to match FITS image files.

    Notes
    -----
    - Only the portion of the command after 'facetselfcal.py' is recorded, if present.
    - FITS files are identified using glob with the pattern '{imagebasename}*image*.fits'.
    - The function modifies FITS files in place.
    """
    # strip everyting before the facetselcal.py string in cmd
    cmd = cmd.strip() 
    cmd = 'facetselfcal.py' + cmd.split('facetselfcal.py')[1] if 'facetselfcal.py' in cmd else cmd
    imagelist = glob.glob( imagebasename + '*image*.fits')
    for image in imagelist:
        terminal_print('Updating FITS header:', image)
        logger.info('Updating FITS header facetselfcal command: ' + image)
        with fits.open(image, mode='update') as hdul:
            # Add the command used for processing to the primary header
            hdul[0].header['HISTORY'] = "facetselfcal version: " + version
            hdul[0].header['HISTORY'] = cmd
            hdul[0].header['COMMENT'] = "========================================================================"
            hdul[0].header['COMMENT'] = "       If you use facetselfcal for scientific work, please cite:        "
            hdul[0].header['COMMENT'] = "                 van Weeren et al. (2021, A&A, 651, 115)                "
            hdul[0].header['COMMENT'] = "========================================================================"


    # Still need to update args['wscleanskymodel'] to include prefix


def _plot_final_image(cycle, args, stackstr, mask, facetregionfile):
    """
    Plot the image made for the extract or RESIDUAL_DATA step and refresh the HTML overview.

    These images are made outside the regular PLOT IMAGE step of the selfcal loop. A plotting
    failure is logged and does not stop the subsequent extract or RESIDUAL_DATA step.

    Parameters
    ----------
    cycle : int
        Cycle number of the image.
    args : dict
        Parsed facetselfcal options (see plotimage).
    stackstr : str
        Filename suffix for stacked images.
    mask : str or None
        Clean mask drawn as contours.
    facetregionfile : str or None
        Facet region file, drawn for DDE runs.
    """
    try:
        plotimage(cycle, args, stackstr, mask=mask,
                  regionfile='facet_regions/facets.reg' if (args['DDE'] and facetregionfile is not None) else None)
    except Exception as e:
        logger.warning('Could not plot image of cycle %d: %s', cycle, e)
        terminal_print('Could not plot image of cycle ' + str(cycle) + ': ' + str(e))
        return
    _refresh_html_overview()  # show the new image


def _record_stripes(cycle, args, final=False):
    """Measure the stripes in the residual image of a cycle, for the HTML report (not with --stack)."""
    if args['stack'] or args['imager'] != 'WSCLEAN':
        return
    for suffix in ('-MFS-residual.fits', '-residual.fits'):
        filename = args['imagename'] + str(cycle).zfill(3) + suffix
        if os.path.isfile(filename):
            record_image_stripes(filename, cycle, final=final)
            return


def _reset_run_control_records(args):
    """
    Replace the run-control records of an earlier run in this directory, which the report shows:
    misc/restart_command.txt (removed on a run from cycle 0, written for the start cycle on a
    restart) and the handled misc/stop and misc/update_settings requests of the cycles this run
    replaces (<name>.cycleNNN.<suffix>, NNN >= --start).
    """
    command_file = Path('misc') / 'restart_command.txt'
    try:
        if args['start'] == 0:
            command_file.unlink(missing_ok=True)
        else:
            write_restart_command(Path.cwd(), sys.argv, args['start'], args['stop'], configpath=args['configpath'])
    except OSError as exc:
        logger.warning('Could not update misc/restart_command.txt: %s', exc)
    for path in list(Path('misc').glob('stop.cycle*.*')) + list(Path('misc').glob('update_settings.cycle*.*')):
        match = re.search(r'\.cycle(\d+)\.', path.name)
        if match and int(match.group(1)) >= args['start']:
            path.unlink(missing_ok=True)


def _remove_previous_cycle_products(start_cycle, stop_cycle, imagename,
                                    preserved_inputs=(), remove_best_outputs=False):
    """Remove stale generated products from cycles a run will replace."""
    if start_cycle < 0 or stop_cycle is None or stop_cycle <= start_cycle:
        return []

    image_prefix = Path(imagename).name
    image_prefixes = tuple(
        dict.fromkeys((image_prefix, "box_" + image_prefix, "best_" + image_prefix))
    )
    protected_paths = set()
    protected_prefixes = set()

    def remember_input(value):
        if value is None:
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                remember_input(item)
            return
        if not isinstance(value, (str, os.PathLike)):
            return
        input_path = Path(value).expanduser()
        try:
            resolved = os.path.normcase(str(input_path.resolve()))
        except (OSError, RuntimeError):
            return
        protected_paths.add(resolved)
        protected_prefixes.add(resolved.rstrip(os.sep))

    for preserved_input in preserved_inputs:
        remember_input(preserved_input)

    # records of a whole run (the extract step, the solution-settings analysis), replaced by a run from cycle 0
    whole_run_records = {"imsize_after_extract.txt", "extracted_ms.txt", "solution_settings.json"}

    def cycle_for_product(path, product_kind):
        if product_kind == "misc":  # only these files of misc/: the others are state the run keeps
            if path.parent != Path("misc"):
                return None
            match = re.fullmatch(r"wsclean_h5list(\d+)\.npy", path.name)
            if match:
                return int(match.group(1))
            return 0 if path.name in whole_run_records else None
        if product_kind == "wrnnls":
            # from cycle 0 everything is replaced (state, region, sources, cycle summary); from a later
            # cycle only the images and models of the cycles that are redone (the state continues)
            if start_cycle == 0:
                return 0
            name = re.sub(r"^(?:dirty|positive|outer|prev)_", "", path.name)
            for prefix in image_prefixes:
                match = re.match(r"^{}(\d+)(?=[-_.]|$)".format(re.escape(prefix)), name, re.IGNORECASE)
                if prefix and match:
                    return int(match.group(1))
            return None
        if path.parent.name == "solution_settings":  # plots/solution_settings: the analysis of a whole run
            return 0
        if product_kind in ("h5", "solution_plot", "cycle_tagged"):
            match = re.search(r"selfcalcycle(\d+)", path.name, re.IGNORECASE)
            if match:
                return int(match.group(1))
            if product_kind == "solution_plot" and start_cycle == 0:
                return 0
            if (
                product_kind == "h5"
                and remove_best_outputs
                and re.match(r"best_.*solutions\.h5$", path.name, re.IGNORECASE)
            ):
                return start_cycle
            return None
        if product_kind in ("directions", "facet_regions"):
            match = re.fullmatch(r"(?:directions|facets)_(\d+)\.(?:txt|reg)", path.name, re.IGNORECASE)
            return int(match.group(1)) if match else None
        if path.parent.name == "cycle_differences":  # diff_<cycle>_<reference cycle>[-panel].png
            match = re.match(r"^diff_(\d+)_\d+", path.name)
            return int(match.group(1)) if match else None
        for prefix in image_prefixes:
            if not prefix:
                continue
            match = re.match(
                r"^{}(\d+)(?=[-_.]|$)".format(re.escape(prefix)),
                path.name,
                re.IGNORECASE,
            )
            if match:
                return int(match.group(1))
        return None

    product_directories = [
        (Path("h5_solutions"), "h5"),
        (Path("fits_images"), "image"),
        (Path("clean_masks"), "image"),
        (Path("plots"), "image"),
        (Path("errormaps_dd"), "image"),
        (Path("directions"), "directions"),
        (Path("facet_regions"), "facet_regions"),
        (Path("polalign"), "cycle_tagged"),
        (Path("treemf"), "cycle_tagged"),
        (Path("closure_chi2"), "cycle_tagged"),
        (Path("misc") / "wsclean_logs", "image"),
        (Path("misc"), "misc"),
        (Path("wrnnls"), "wrnnls"),
    ]
    product_directories.extend(
        (path, "solution_plot")
        for path in Path(".").glob("solution_plots_*")
        if path.is_dir()
    )

    removed_products = []
    for directory, product_kind in product_directories:
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            if product_kind == "image" and directory == Path("plots") and (
                path.name.lower().startswith("ateam_")
                or path.name.lower().endswith(".time_coverage.png")
            ):
                continue
            cycle = cycle_for_product(path, product_kind)
            if cycle is None or cycle < start_cycle:
                continue
            try:
                resolved = os.path.normcase(str(path.resolve()))
            except (OSError, RuntimeError):
                continue
            if resolved in protected_paths or any(
                resolved.startswith(prefix + os.sep) for prefix in protected_prefixes
            ):
                continue
            path.unlink(missing_ok=True)
            removed_products.append(path)

    return removed_products


# temporary function to check rounding issues with antenna averaging factors, remove later


def logbasicinfo(args, fitsmask, mslist, version, inputsysargs):
    """
    Prints basic information to the screen.

    Parameters
    ----------
    args : iterable
        list of input arguments.
    fitsmask : str
        name of the user-provided FITS mask.
    mslist : list
        list of input measurement sets.
    version : str
        facetselfcal version string.
    inputsysargs : list of str
        Original command-line arguments passed to the program.
    """
    logger.info(' '.join(map(str, inputsysargs)))

    logger.info('Imsize:                    ' + str(args['imsize']))
    logger.info('Pixelscale [arcsec]:       ' + str(args['pixelscale']))
    logger.info('Niter:                     ' + str(args['niter']))
    logger.info('Auto niter:                ' + str(args['auto_niter']))
    if args['auto_niter']:
        logger.info('Auto niter max:            ' + str(niter_max(dict(args, niter_start=args['niter']))))
    logger.info('Uvmin:                     ' + str(args['uvmin']) + ' (default for solves without a value: '
                + str(args.get('uvmin_per_telescope')) + ')')
    logger.info('Auto Tukey taper:          ' + str(args['auto_tapertukey']))
    logger.info('Solve imaging weights:     ' + str(args['solve_imaging_weights']))
    logger.info('Auto WR-NNLS:              ' + str(args['auto_wrnnls']))
    if args['auto_wrnnls']:
        logger.info('WR-NNLS min DR:            ' + ('default' if args['wrnnls_min_dr'] is None
                                                      else str(args['wrnnls_min_dr'])))
        logger.info('WR-NNLS multi-scale model: ' + str(args['wrnnls_multiscale']))
        logger.info('WR-NNLS centred PSF:        ' + str(args['wrnnls_centre_psf']))
    logger.info('Auto dd-psf-grid:          ' + str(args['auto_ddpsfgrid']))
    logger.info('Multiscale:                ' + str(args['multiscale']))
    logger.info('Beam correction:           ' + str(args['beamcor']))
    logger.info('IDG:                       ' + str(args['idg']))
    logger.info('Widefield:                 ' + str(args['forwidefield']))
    logger.info('Flagslowamprms:            ' + str(args['flagslowamprms']))
    logger.info('flagslowphaserms:          ' + str(args['flagslowphaserms']))
    logger.info('Do linear:                 ' + str(args['dolinear']))
    logger.info('Do circular:               ' + str(args['docircular']))
    if args['boxfile'] is not None:
        logger.info('Boxfile:                   ' + args['boxfile'])
    logger.info('Mslist:                    ' + ' '.join(map(str, mslist)))
    logger.info('User specified clean mask: ' + str(fitsmask))
    logger.info('Threshold for MakeMask:    ' + str(args['maskthreshold']))
    logger.info('Briggs robust:             ' + str(args['robust']))
        
    for ms in mslist:
        logger.info(' === ' + ms + ' ===')
        logger.info('Telescope:                 ' + telescope_of(ms))
        if telescope_of(ms) in ['EVLA', 'VLA']:
            logger.info('VLA configuration:         ' + get_vla_configuration(ms))
        with table(ms, readonly=True, ack=False) as t:            
            time = np.unique(t.getcol('TIME'))
            logger.info('Integration time [s]:      {:.2f}'.format(np.abs(time[1] - time[0])))
            logger.info('Observation duration [hr]: {:.2f}'.format((np.max(time)-np.min(time))/3600.))
        with table(ms + '::SPECTRAL_WINDOW', readonly=True, ack=False) as t:
            chanws = np.abs(t.getcol('CHAN_WIDTH')[0])
            chanw = np.median(chanws)
            freqs = t.getcol('CHAN_FREQ')[0]
            nfreq = len(freqs)
            logger.info('Number of channels:        {:d}'.format(nfreq))
            # sum of channel widths (max-min of channel centres misses one channel width, 0 for a single channel)
            logger.info('Bandwidth [MHz]:           {:.2f}'.format(np.sum(chanws)/1e6))
            logger.info('Channel width [kHz]:       {:.2f}'.format(chanw/1e3))
            logger.info('Start frequency [MHz]:     {:.2f}'.format(np.min(freqs)/1e6))
            logger.info('End frequency [MHz]:       {:.2f}'.format(np.max(freqs)/1e6))
        logger.info('================')
    return


def write_facet_directions(catalogfile, freq, facetdirections = 'directions.txt', ds9_region='directions.reg', telescope = 'LOFAR'):
    """
    Writes facet directions to a text file and generates a DS9 region file.
    This function processes a FITS catalog file to extract source information
    (RA and DEC) and writes it to a specified text file in a format suitable
    for self-calibration. It also generates a DS9 region file for visualization.

    Parameters
    ----------
    catalogfile : str
        Path to the FITS catalog file containing source information.
    freq : float
        Frequency in Hz.
    facetdirections : str, optional
        Name of the output text file containing facet directions.
        Default is 'directions.txt'.
    ds9_region : str, optional
        Name of the output DS9 region file. Default is 'directions.reg'.
    telescope : str, optional
        Name of the telescope (e.g., 'LOFAR', 'MeerKAT'). Default is 'LOFAR'.

    Notes
    -----
    Outputs:
    - A text file (`facetdirections`) containing RA, DEC, self-calibration
    cycle, solution intervals, smoothness values, inclusion flags, and
    direction labels for each source.
    - A DS9 region file (`ds9_region`) for visualizing the source positions.
    - The function uses hardcoded values for self-calibration cycles, solution
    intervals, smoothness values, and inclusion flags.
    - The first `N_bright` sources are treated with different solution intervals
    and smoothness values compared to the rest.
    - Beyond `N_normal` sources, a different set of inclusion flags is applied.
    - The function assumes the FITS catalog contains columns 'RA' and 'DEC'.

    Examples
    --------
    write_facet_directions('source_catalog.fits', freq, 'output_directions.txt', 'output_regions.reg')

    """
    hdu_list = fits.open(catalogfile)
    catalog = Table(hdu_list[1].data)
    #print(catalog.columns)
    #print(catalog['Peak_flux'])
    hdu_list.close()
    selfcalcycle = 0 # hard coded at zero is ok
    
    if telescope == 'LOFAR':
        # HBA Dutch settings
        solints_vbright = ["'16sec'", "'5min'","'192sec'","'60min'"]
        solints_bright = ["'32sec'", "'10min'","'192sec'","'60min'"]
        solints = ["'32sec'", "'20min'","'192sec'","'60min'"]
        smoothing_vbright = [10, 2, 35, 10]
        smoothing_bright = [25, 5, 35, 15]
        smoothing = [50, 15, 35, 50]
        #N_bright = 4 # first N_bright get less smoothness and solint
        #N_normal = 45 # beyond this we have pertubative directions
        #N_amps   = 35 # directions for scalarcomplexgain solve
        
        inclusion_flags = [True,True,True,True]
        inclusion_flags_no_amps = [True,False,True,False]
        inclusion_flags_pert = [False,False,True,False]
    elif telescope == 'MeerKAT':
        solints_vbright = ["'32sec'", "'5min'"]
        solints_bright = ["'32sec'", "'10min'"]
        solints = ["'64sec'", "'30min'"]
        smoothing_vbright = [50, 5]
        smoothing_bright = [75 ,20]
        if freq < 1.0e9: # UHF band
            smoothing = [100, 100]
            smoothing_faint = [200,  200]
            solints_faint = ["'128sec'", "'30min'"]
        elif freq<= 1.7e9: # L band
            smoothing = [200, 100]
            smoothing_faint = [300, 200]   
            solints_faint = ["'192sec'", "'30min'"]
        else: # S band
            smoothing = [300, 100]
            smoothing_faint = [400, 200]
            solints_faint = ["'256sec'", "'30min'"]
        
        inclusion_flags = [True,True]
    else:
        raise ValueError('Telescope not supported', telescope)   

    write_ds9_regions(catalog['RA'], catalog['DEC'], filename=ds9_region) 
  
    with open(facetdirections, "w") as f:
        f.write('#RA DEC start solints smoothness soltypelist_includedir\n')
        for source_counter,source in enumerate(catalog):
            if telescope == 'LOFAR':
                # use AFLUX to determine very bright sources
                if source['AFLUX'] > 5.0*((freq/144e6)**(-0.7)): # very bright source
                    smoothnessvals = smoothing_vbright
                    solintvals    = solints_vbright
                    inclusion_flagsvals = inclusion_flags 
                elif source['AFLUX'] > 0.6*((freq/144e6)**(-0.7)): # bright source
                    smoothnessvals = smoothing_bright  
                    solintvals    = solints_bright
                    inclusion_flagsvals = inclusion_flags
                elif source['AFLUX'] > 0.25*((freq/144e6)**(-0.7)): # normal source
                    smoothnessvals = smoothing  
                    solintvals    = solints
                    inclusion_flagsvals = inclusion_flags
                elif source['AFLUX'] > 0.12*((freq/144e6)**(-0.7)): # somewhat faint source (do not solve for scalarcomplex gains, but do solve for phases)
                    smoothnessvals = smoothing  
                    solintvals    = solints
                    inclusion_flagsvals = inclusion_flags_no_amps
                else: # faint source
                    smoothnessvals = smoothing # does not matter because we only do pertubative phases, but keep it the same as normal sources for consistency  
                    solintvals    = solints # does not matter because we only do pertubative phases, but keep it the same as normal sources for consistency
                    inclusion_flagsvals = inclusion_flags_pert
                #if source_counter < N_bright: 
                #    smoothnessvals = smoothing_bright
                #    solintvals    = solints_bright
                #else:
                #    smoothnessvals = smoothing
                #    solintvals = solints
                #if source_counter < N_amps:
                #    inclusion_flagsvals = inclusion_flags # include all solve types
                #elif source_counter >= N_amps and source_counter < N_normal: 
                #    inclusion_flagsvals = inclusion_flags_no_amps # skip amp solving, but include first phases
                #else:
                #    inclusion_flagsvals = inclusion_flags_pert # pertubative phases only
            elif telescope == 'MeerKAT':
                # use AFLUX to determine very bright sources
                if source['AFLUX'] > 0.25*((freq/1.28e9)**(-0.7)): # very bright source
                    smoothnessvals = smoothing_vbright
                    solintvals    = solints_vbright
                elif source['AFLUX'] > 0.05*((freq/1.28e9)**(-0.7)): # bright source
                    smoothnessvals = smoothing_bright  
                    solintvals    = solints_bright
                elif source['AFLUX'] > 0.03*((freq/1.28e9)**(-0.7)): # normal source
                    smoothnessvals = smoothing  
                    solintvals    = solints
                else: # faint source
                    smoothnessvals = smoothing_faint  
                    solintvals    = solints_faint
                inclusion_flagsvals = inclusion_flags # include all solve types         

            line = f"{source['RA']} {source['DEC']} {selfcalcycle} " \
                   f"[{','.join(solintvals)}] " \
                   f"[{','.join(str(s) for s in smoothnessvals)}] " \
                   f"[{','.join(str(i) for i in inclusion_flagsvals)}] " \
                   f"# direction Dir{source_counter:02d}\n"
            f.write(line)


@_track_resource_step("Direction finding (error maps)")
def auto_direction(selfcalcycle=0, freq=150e6, pixelscale=None, imsize=None, telescope=None, imagename=None, idg=None, channelsout=None):
    """
    Automatically determines and processes calibration directions for self-calibration cycles.

    Parameters
    ----------
    selfcalcycle : int, optional
        The self-calibration cycle number (default is 0). Determines the parameters for
        artifact catalog creation and filtering.
    freq : float, optional
        The frequency in Hz (default is 150e6 Hz). Used for solution setting purposes.
    pixelscale : float, optional
        The pixel scale in arcsec (default is None). If provided, it overrides the global `args` dictionary for standalone usage. Default is None.
    imsize : int, optional
        The image size in pixels (default is None). If provided, it overrides the global `args` dictionary for standalone usage. Default is None.
    telescope : str, optional
        The name of the telescope (not used in current implementation). Default is None.
    imagename : str, optional
        The base name of the image file (without cycle number and suffix). If provided,
        it overrides the global `args` dictionary for standalone usage. Default is None.
    idg : bool, optional
        Indicates whether the image is an IDG image (default is None). If provided,
        it overrides the global `args` dictionary for standalone usage.
    channelsout : int, optional
        The number of output channels (default is None). If provided, it overrides
        the global `args` dictionary for standalone usage. Default is None.

    Returns
    -------
    str
        The filename of the facet directions text file generated for the given self-calibration cycle.
        Description:
        This function performs the following steps:
        1. Sets parameters (`keep_N_brightest`, `distance`, `N_dir_max`) based on the self-calibration cycle.
        2. Constructs filenames for input and output files, including error maps, catalogs, and plots.
        3. Generates an error map from the input image.
        4. Creates an artifact sources catalog from the error map.
        5. Updates the artifact catalog by filtering sources based on brightness, distance, and merging with
        the previous catalog.
        6. Writes facet direction files for self-calibration and visualization.
        7. Plots the error map with overlaid artifact directions.

    Notes
    -----
    - The function uses global `args` to retrieve input parameters such as `imagename`, `idg`, and `channelsout`.
    - The error map and artifact catalog are processed using external helper functions:
    `calibration_error_map`, `create_calibration_error_catalog`, `update_calibration_error_catalog`,
    `write_facet_directions`, and `plotimage_astropy`.
    - The plot uses the noise level from the first error map (`imagename000-errormap.fits`) for consistent scaling.
    Dependencies:
    - Requires the `astropy.io.fits` module for handling FITS files.
    - Assumes the presence of helper functions for error map generation, catalog creation, and plotting.
    """
    global args # this is specifically needed here
    # otherwise during compilation it sees the args = {'imagename': imagename} removing the connection to the global args

    # set input parameters for standalone usage
    if imagename is not None:
        args = {'imagename': imagename}
    if idg is not None:
        args |= {'idg': idg}
    if channelsout is not None:
        args |= {'channelsout': channelsout}
    if pixelscale is not None:
        args |= {'pixelscale': pixelscale}    
    if imsize is not None:
        args |= {'imsize': imsize}

    imaged_area = ((args['pixelscale']/3600.)*float(args['imsize']))**2 # in sqaure degrees

    if telescope == 'LOFAR':
        thresh_pix = 7.5
        thresh_isl = 7.5
        min_peakflux = 0.02
        if selfcalcycle == 0:
            keep_N_brightest = 15 
            distance = 20
            N_dir_max = np.max([3, int(np.round((15.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle == 1:
            keep_N_brightest = 20 
            distance = 20
            N_dir_max = np.max([3, int(np.round((25.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle == 2:
            keep_N_brightest = 30
            distance = 15
            N_dir_max = np.max([3, int(np.round((35.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle == 3:
            keep_N_brightest = 40   
            distance = 15
            N_dir_max = np.max([3, int(np.round((45.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle == 4:
            keep_N_brightest = 40   
            distance = 15
            N_dir_max = np.max([3, int(np.round((45.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle == 5:
            keep_N_brightest = 50   
            distance = 10
            N_dir_max = np.max([3, int(np.round((60.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle == 6:
            keep_N_brightest = 60   
            distance = 10
            N_dir_max = np.max([3, int(np.round((70.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle == 7:
            keep_N_brightest = 70   
            distance = 10
            N_dir_max = np.max([3, int(np.round((80.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle == 8:
            keep_N_brightest = 80   
            distance = 10
            N_dir_max = np.max([3, int(np.round((90.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle == 9:
            keep_N_brightest = 90   
            distance = 10
            N_dir_max = np.max([3, int(np.round((100.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
        if selfcalcycle >= 10:
            keep_N_brightest = 100   
            distance = 10
            N_dir_max = np.max([3, int(np.round((100.*imaged_area/44.) + 0.5))]) # set N_dir_max proportional to imaged area
    elif telescope == 'MeerKAT':
        
        thresh_pix = 4.5 # MeerKAT smaller artifacts, so use lower thresholds
        thresh_isl = 4.5
        if freq > 1.7e9: # S band
            freq_scaling = 2.
            min_peakflux = 0.002
        elif freq > 1.0e9: # L band
            freq_scaling = 1.5
            if selfcalcycle <=1:
                min_peakflux = 0.02
            elif selfcalcycle == 2:
                min_peakflux = 0.015 # lower min_peakflux for higher cycles because we can go deeper
            else:
                min_peakflux = 0.01 # lower min_peakflux for higher cycles because we can go deeper    
        else: # UHF band
            freq_scaling = 1.0   
            min_peakflux = 0.02 
        if selfcalcycle == 0:
            keep_N_brightest = 5
            distance = (20./freq_scaling) # this assumes a reasonable field of view
            N_dir_max = 3
        if selfcalcycle == 1:
            thresh_pix = 4. # lower thresholds for higher cycles
            thresh_isl = 4.  
            keep_N_brightest = 10 
            distance = (20./freq_scaling)
            N_dir_max = 6
        if selfcalcycle >= 2:
            thresh_pix = 3.5 # lower thresholds for higher cycles
            thresh_isl = 3.5
        if selfcalcycle == 2:
            keep_N_brightest = 15
            distance = (15./freq_scaling)
            N_dir_max = 10
        if selfcalcycle >= 3:
            keep_N_brightest = 20   
            distance = (10./freq_scaling)
            N_dir_max = 15
    else:
        raise Exception('Telescope not supported for auto_directions:', telescope)    
    
    # set image name input to compute error map
    if args['idg']:
        fitsimage = args['imagename'] + str(selfcalcycle).zfill(3) + '-MFS-image.fits'
    else:
        fitsimage = args['imagename'] + str(selfcalcycle).zfill(3) +  '-MFS-image.fits'    
    if args['channelsout'] == 1:
        fitsimage = fitsimage.replace('-MFS', '').replace('-I', '')    
   
    # for standalone running
    # create errormaps_dd directory if it does not exist
    if not os.path.isdir('errormaps_dd'):
        os.mkdir('errormaps_dd')
    # create plots directory if it does not exist
    if not os.path.isdir('plots'):
        os.mkdir('plots')   
    # create directions directory if it does not exist
    if not os.path.isdir('directions'):
        os.mkdir('directions')
    # create facet_regions directory if it does not exist
    if not os.path.isdir('facet_regions'):
        os.mkdir('facet_regions')     

    # set input/output names
    outputerrormap1 =  'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap1.fits'
    outputerrormap2 =  'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap2.fits'
    outputerrormap3 =  'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap3.fits'
    outputcatalog1 =   'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap1.srl.fits'
    outputcatalog2 =   'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap2.srl.fits'
    outputcatalog3 =   'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap3.srl.fits'
    outputcatalog  =   'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap.merged.srl.fits'
    outputcatalog_filtered =  'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap.srl.filtered.fits'
    facetdirections = 'directions/directions_' + str(selfcalcycle).zfill(3) + '.txt'
    directions_reg =  'facet_regions/directions_' + str(selfcalcycle).zfill(3) + '.reg'
    plots_dir = 'plots'
    outplotname1 =  os.path.join(plots_dir, os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap1.png')
    outplotname2 =  os.path.join(plots_dir, os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap2.png')
    outplotname3 =  os.path.join(plots_dir, os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-errormap3.png')
    outputfluxcatalog = 'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle).zfill(3) + '-compactsource-flux.fits'
    
    with fits.open(fitsimage) as hdul:
        pixsize = 3600. * (hdul[0].header['CDELT2']) # in arcsec
        match_radius = pixsize*31.*3./60.

    if selfcalcycle > 0:
        previous_catalog =  'errormaps_dd/' + os.path.basename(args['imagename']) + str(selfcalcycle-1).zfill(3) + '-errormap.srl.filtered.fits'
        if not os.path.isfile(previous_catalog) or not os.path.isfile('errormaps_dd/' + os.path.basename(args['imagename']) + str(0).zfill(3) + '-errormap1.fits'):
            terminal_print('One of both of these files are missing:',previous_catalog, 'errormaps_dd/' + os.path.basename(args['imagename']) + str(0).zfill(3) + '-errormap1.fits')    
            raise Exception('Missing files')
    else:
        previous_catalog = None  
    
    # create compact source catalog from which we can get peak fluxes
    write_compactsource_flux(fitsimage, outputfluxcatalog)
    # add AFLUX and TFLUX columns to error catalog
    add_peak_total_flux_to_catalog(outputfluxcatalog, outputfluxcatalog, match_radius=-1) # negative match radius means just copy over Peak_flux and Total_flux without matching

    # make the error map
    terminal_print('Making artifact maps from:', fitsimage)

    # compute the calibration error map, run 1 with small kernel to pick up small scale errors
    calibration_error_map(fitsimage,  outputerrormap1, kernelsize=31, rebin=31)
    # compute the calibration error map, run 2 with medium kernel to pick up medium scale errors
    calibration_error_map(fitsimage,  outputerrormap2, kernelsize=31*2, rebin=31*2)
    # compute the calibration error map, run 3 with large kernel to pick up large scale errors
    calibration_error_map(fitsimage,  outputerrormap3, kernelsize=31*4, rebin=31*4)

    # create the artifact sources catalog
    empty_catalog1 = create_calibration_error_catalog(outputerrormap1, outputcatalog1, thresh_pix=thresh_pix, thresh_isl=thresh_isl)
    empty_catalog2 = create_calibration_error_catalog(outputerrormap2, outputcatalog2, thresh_pix=max([thresh_pix-0.5,3.5]), thresh_isl=max([thresh_pix-0.5,3.5]))
    empty_catalog3 = create_calibration_error_catalog(outputerrormap3, outputcatalog3, thresh_pix=max([thresh_pix-0.5,3.5]), thresh_isl=max([thresh_pix-0.5,3.5]))

    # create list of catalogs to merge
    catalog_list = []
    if not empty_catalog1:
        add_peak_total_flux_to_catalog(outputcatalog1, outputfluxcatalog, match_radius=match_radius) # add peak fluxes to catalog for filtering later on
        catalog_list.append(outputcatalog1)
    if not empty_catalog2:
        add_peak_total_flux_to_catalog(outputcatalog2, outputfluxcatalog, match_radius=match_radius) # add peak fluxes to catalog for filtering later on
        catalog_list.append(outputcatalog2)
    if not empty_catalog3:
        add_peak_total_flux_to_catalog(outputcatalog3, outputfluxcatalog, match_radius=match_radius) # add peak fluxes to catalog for filtering later on
        catalog_list.append(outputcatalog3)
    if len(catalog_list) > 1:
        terminal_print('Merging artifact source catalogs')
        merge_catalogs(catalog_list, outputcatalog)
        # remove duplicates and sources that are close to each other
        update_calibration_error_catalog(outputcatalog, outputcatalog, distance=distance, keep_N_brightest=keep_N_brightest, N_dir_max=N_dir_max)
    if len(catalog_list) == 1:
        terminal_print('Only one artifact source catalog found, using this one directly')
        shutil.copy(catalog_list[0], outputcatalog)

    if len(catalog_list) == 0:
        terminal_print('No artifact sources found in any catalog')
        Path(outputcatalog).unlink(missing_ok=True) # remove stale catalog from an earlier run
        empty_catalog = True
    else:
        empty_catalog = False

    # add very bright sources to catalog to ensure they are included
    # (the error map misses bright sources on diffuse emission, the open map stays positive there)
    # done before the padding below so that padded directions keep their distance from the bright sources
    if selfcalcycle > 0 and empty_catalog: # do nothing since no no artifact sources are found (maybe the image is close to perfect)
       terminal_print('No artifact sources found, it seems the image quality is very good') # bright sources are already in the previous catalog, which is copied below
    else:
       if add_bright_source_to_catalog(outputcatalog, outputfluxcatalog, freq) > 0:
           empty_catalog = False # the catalog is created from the bright sources if no artifact sources were found

    # check if just one/two sources were found in catalog in selfcalcycle 0
    if selfcalcycle == 0 and not empty_catalog:
        if get_number_of_sources_in_catalog(outputcatalog) == 1:
            # we will add two extra sources to the catalog, at the location of a bright source in the image
            terminal_print('\033[93m' + 'Only one artifact source found, adding two extra sources at the location of a bright source in the outputfluxcatalog' + '\033[0m')
            add_source_to_catalog(outputcatalog, outputfluxcatalog, distance=distance)
            add_source_to_catalog(outputcatalog, outputfluxcatalog, distance=distance)
        elif get_number_of_sources_in_catalog(outputcatalog) == 2:   
            # we will add an third extra source to the catalog, at the location of a bright source in the image
            terminal_print('\033[93m' + 'Only two artifact sources found, adding an extra source at the location of a bright source in the outputfluxcatalog' + '\033[0m')
            add_source_to_catalog(outputcatalog, outputfluxcatalog, distance=distance)
        # in principle we can repeat adding sources, for now stick to one/two extra sources         
   
    #if False: # set to True for testing so see if add_source_to_catalog works 
    #    add_source_to_catalog(outputcatalog, outputfluxcatalog, distance=distance)  

    # update the artifact catalog (keep only N-brightest, remove closely seperated sources, merge with previous catalog)
    if not empty_catalog: 
        update_calibration_error_catalog(outputcatalog,outputcatalog_filtered, distance=distance, keep_N_brightest=keep_N_brightest, previous_catalog=previous_catalog, N_dir_max=N_dir_max)
    elif previous_catalog is not None: # this can happend when the calibration is already very good and no new artifact sources are found
        terminal_print('No new sources found, copying previous catalog to current cycle')
        if os.path.isfile(outputcatalog_filtered): # delete existing filtered catalog if it exists
            Path(outputcatalog_filtered).unlink(missing_ok=True)
        shutil.copy(previous_catalog, outputcatalog_filtered)
    else:
        # print in green text
        terminal_print('\033[92m' + 'No artefact sources found on first image, cannot continue, there is no need for DDE calibration' + '\033[0m')
        sys.exit(0)

    # find peak fluxes from compact source catalog and add to filtered catalog (put in AFLUX column)
    # add_peak_total_flux_to_catalog(outputcatalog_filtered, outputfluxcatalog, match_radius=match_radius)

    # filter out sources too low peak flux
    filter_catalog_on_flux(outputcatalog_filtered, freq, telescope, min_peakflux=min_peakflux)

    # write facet direction file (for facetselfcal), also output directions.reg for visualization
    write_facet_directions(outputcatalog_filtered, freq, facetdirections=facetdirections, 
                           ds9_region=directions_reg, telescope=telescope)

    # plot, # hardcode minmax to always usage image000 so it is easier to compare
    with fits.open('errormaps_dd/' + os.path.basename(args['imagename']) + str(0).zfill(3) + '-errormap1.fits') as hdulist:
        imagenoise = findrms(np.ndarray.flatten(hdulist[0].data))
        plotminmax = [-2.*imagenoise, 35.*imagenoise]
    plotimage_astropy(outputerrormap1, outplotname1, mask=None, regionfile=directions_reg, regioncolor='red', minmax=plotminmax, regionalpha=1.0)

    # plot, # hardcode minmax to always usage image000 so it is easier to compare
    with fits.open('errormaps_dd/' + os.path.basename(args['imagename']) + str(0).zfill(3) + '-errormap2.fits') as hdulist:
        imagenoise = findrms(np.ndarray.flatten(hdulist[0].data))
        plotminmax = [-2.*imagenoise, 35.*imagenoise]
    plotimage_astropy(outputerrormap2, outplotname2, mask=None, regionfile=directions_reg, regioncolor='red', minmax=plotminmax, regionalpha=1.0)
        # plot, # hardcode minmax to always usage image000 so it is easier to compare
    with fits.open('errormaps_dd/' + os.path.basename(args['imagename']) + str(0).zfill(3) + '-errormap3.fits') as hdulist:
        imagenoise = findrms(np.ndarray.flatten(hdulist[0].data))
        plotminmax = [-2.*imagenoise, 35.*imagenoise]
    plotimage_astropy(outputerrormap3, outplotname3, mask=None, regionfile=directions_reg, regioncolor='red', minmax=plotminmax, regionalpha=1.0)
    return facetdirections


def tmpmakeantresidual(mslist, selfcalcycle, multiscale, fitsmask_list, restoringbeam, \
                       automaskthreshold_selfcalcycle, wsclean_h5list, facetregionfile):
    """
    Create an antenna-residual image for a self-calibration cycle.

    Parameters
    ----------
    mslist : list of str
        Measurement Sets to image.
    selfcalcycle : int
        Self-calibration cycle number.
    multiscale : bool
        Whether to use multiscale deconvolution.
    fitsmask_list : list
        FITS masks used for imaging.
    restoringbeam : str or None
        Restoring-beam setting passed to the imager.
    automaskthreshold_selfcalcycle : list
        Per-cycle automask thresholds.
    wsclean_h5list : list
        H5 solutions used for prediction.
    facetregionfile : str
        Facet-region file for DDE imaging.

    Returns
    -------
    None
        Residual images are written to disk.
    """
    #msname = '44_101_23sep2023_b4_gwb.ms.hypergiant.copy.subtracted.avg'
    #cmdwsclean = 'wsclean -no-update-model-required -minuv-l 10.0 -size 5736 5736 -reorder -weight briggs 0.0 -parallel-reordering 4 -mgain 0.75 -data-column RESIDUAL_DATA  -join-channels -channels-out 8 -parallel-gridding 6 -fit-spectral-pol 5 -pol i -gridder wgridder -wgridder-accuracy 0.0001 -no-min-grid-resolution -facet-regions facet_regions/facets.reg -apply-facet-solutions merged_selfcalcycle008_44_101_23sep2023_b4_gwb.ms.hypergiant.copy.subtracted.avg.h5 amplitude000,phase000 -diagonal-visibilities -name imageDD_009 -scale 0.75arcsec -nmiter 1 -niter 1'

    # full residual
    #os.system(cmdwsclean + ' -name imageDD_009_residualfull ' + msname)
    makeimage(mslist, args['imagename'] + str(selfcalcycle).zfill(3) + '_residual_full',
                      args['pixelscale'], args['imsize'],
                      args['channelsout'], args['niter'], args['robust'],
                      multiscale=multiscale, idg=args['idg'], fitsmask=fitsmask_list[0],
                      uvminim=args['uvminim'], predict=not args['stopafterskysolve'],
                      fitspectralpol=args['fitspectralpol'], uvmaxim=args['uvmaxim'],
                      restoringbeam=restoringbeam, automask=automaskthreshold_selfcalcycle[selfcalcycle],
                      removenegativecc=args['removenegativefrommodel'],
                      paralleldeconvolution=args['paralleldeconvolution'],
                      parallelgridding=args['parallelgridding'],
                      h5list=wsclean_h5list, forced_imcol='RESIDUAL_DATA',
                      facetregionfile=facetregionfile, DDEimaging=args['DDE'],
                      stack=args['stack'],
                      disable_primarybeam_image=args['disable_primary_beam'],
                      disable_primarybeam_predict=args['disable_primary_beam'],
                      fulljones_h5_facetbeam=not args['single_dual_speedup'])
 
    # collect all antenna names in all MS, append to antenna_names
    antenna_names = []
    for ms in mslist:
        ant_table = table(ms+'::ANTENNA', ack=False)
        antenna_names.extend(ant_table.getcol('NAME'))
        ant_table.close()
    
    terminal_print('Antenna names:', antenna_names)
    for ant in antenna_names:
        for ms in mslist:
            if os.path.isdir(ms + '_' + ant):
                shutil.rmtree(ms + '_' + ant, ignore_errors=True)
            shutil.copytree(ms, ms + '_' + ant)    
            # flag atenna
            flag_antenna_taql(ms + '_'  + ant, [ant])
        
        
        #os.system(cmdwsclean + ' -name imageDD_009_residual_' + ant + ' ' + msname + '_' + ant)
        makeimage(mslist, args['imagename'] + str(selfcalcycle).zfill(3) + '_residual_' + ant,
                      args['pixelscale'], args['imsize'],
                      args['channelsout'], args['niter'], args['robust'],
                      multiscale=multiscale, idg=args['idg'], fitsmask=fitsmask_list[0],
                      uvminim=args['uvminim'], predict=not args['stopafterskysolve'],
                      fitspectralpol=args['fitspectralpol'], uvmaxim=args['uvmaxim'],
                      restoringbeam=restoringbeam, automask=automaskthreshold_selfcalcycle[selfcalcycle],
                      removenegativecc=args['removenegativefrommodel'],
                      paralleldeconvolution=args['paralleldeconvolution'],
                      parallelgridding=args['parallelgridding'],
                      h5list=wsclean_h5list, forced_imcol='RESIDUAL_DATA',
                      facetregionfile=facetregionfile, DDEimaging=args['DDE'],
                      stack=args['stack'],
                      disable_primarybeam_image=args['disable_primary_beam'],
                      disable_primarybeam_predict=args['disable_primary_beam'],
                      fulljones_h5_facetbeam=not args['single_dual_speedup'])
        for ms in mslist:
            shutil.rmtree(ms + '_' + ant, ignore_errors=True)
        # remove psf, residual images, model images, dirty, and beam images
        stackstr = ''
        clean_up_images(args['imagename'] + str(selfcalcycle).zfill(3) + stackstr + '_residual_' + ant, model=True)


        #run("taql" + " 'update " + ms + " set MODEL_DATA_PDIFF[,0]=(0.5+0i)'")  # because I = RR+LL/2 (this is tricky because we work with phase diff)
        #run("taql" + " 'update " + ms + " set MODEL_DATA_PDIFF[,3]=(0.5+0i)'")  # because I = RR+LL/2 (this is tricky because we work with phase diff)
        #run("taql" + " 'update " + ms + " set MODEL_DATA_PDIFF[,1]=(0+0i)'")
        #run("taql" + " 'update " + ms + " set MODEL_DATA_PDIFF[,2]=(0+0i)'")
        # code above is not sisco proof, as it cannot write to one index at a time so do it in one go:


def check_no_split_possible(mslist):
    """
    Stop when an MS would be split in time although --no-timesplitbefore is given with --skipbackup.

    Non-LOFAR MSs with an irregular time axis are always split before the calibration. Only the
    backup copy avoids that, because DP3 fills the time gaps with flagged time slots.

    Parameters
    ----------
    mslist : list of str
        Measurement Sets the run will work on.
    """
    irregular = [ms for ms in mslist if telescope_of(ms) != 'LOFAR'
                 and check_equidistant_times([ms], stop=False, return_result=True) is False]
    if irregular:
        raise SystemExit('--no-timesplitbefore cannot be combined with --skipbackup for MSs with an irregular '
                         'time axis (time gaps): ' + ', '.join(irregular) + '. Remove --skipbackup to keep each MS '
                         'in one piece (the gaps are filled with flagged data in the copy), or remove '
                         '--no-timesplitbefore to split at the gaps.')


def check_frequency_averaging_steps(mslist, options):
    """Plan and validate frequency averaging before any DP3 average step."""
    global args

    preview_options = copy.deepcopy(options)
    backup_will_run = not options["skipbackup"]
    backup_will_create_copy = backup_will_run and options["start"] == 0
    setup_mslist = mslist
    if options["start"] > 0 and backup_will_run:
        setup_mslist = [work_path(os.path.basename(ms) + ".copy") for ms in mslist]

    backup_nchan = options["msinnchan"] if backup_will_create_copy else None
    backup_startchan = options["msinstartchan"] if backup_will_create_copy else 0
    spectral_window_metadata = None
    if backup_nchan is not None:
        with table(mslist[0] + "::SPECTRAL_WINDOW", readonly=True, ack=False) as spw_table:
            preview_freqs = np.asarray(spw_table.getcol("CHAN_FREQ")[0], dtype=float)
            preview_widths = np.asarray(spw_table.getcol("CHAN_WIDTH")[0], dtype=float)
        if (
            backup_nchan > 0
            and backup_startchan >= 0
            and backup_startchan + backup_nchan <= len(preview_freqs)
        ):
            spectral_window_metadata = (
                preview_freqs[backup_startchan:backup_startchan + backup_nchan],
                preview_widths[backup_startchan:backup_startchan + backup_nchan],
            )

    if backup_will_run:
        preview_options["msinntimes"] = None
        preview_options["msinstarttimeslot"] = None
        preview_options["msinnchan"] = None
        preview_options["msinstartchan"] = 0
        preview_options["removeinternational"] = False
        preview_options["removemostlyflaggedstations"] = False
        preview_options["phaseshiftbox"] = None
        preview_options["flag_antenna_list"] = None
        if options["aoflagger"] and options["aoflaggerbeforeavg"]:
            preview_options["aoflagger"] = False

    original_args = args
    args = preview_options
    try:
        setup_result = basicsetup(
            setup_mslist,
            spectral_window_metadata=spectral_window_metadata,
            create_directories=False,
        )
        resolved_options = copy.deepcopy(args)
    finally:
        args = original_args
    lba = setup_result[1]

    remove_step = options["remove_outside_center_avgfreqstep"]
    check_remove_step = options["remove_outside_center"]
    if check_remove_step and (
        isinstance(remove_step, bool)
        or not isinstance(remove_step, int)
        or remove_step < 1
    ):
        raise ValueError(
            "--remove-outside-center-avgfreqstep must be a positive integer"
        )

    requested_step = options["avgfreqstep"]
    if isinstance(requested_step, bool):
        raise ValueError("--avgfreqstep must be a positive integer or frequency resolution")
    if isinstance(requested_step, int) and requested_step < 0:
        raise ValueError("--avgfreqstep cannot be negative")

    planned_steps = []
    for ms in setup_mslist:
        with table(ms, readonly=True, ack=False) as ms_table:
            active_ddids = np.unique(ms_table.getcol("DATA_DESC_ID"))
        with table(ms + "::DATA_DESCRIPTION", readonly=True, ack=False) as dd_table:
            spw_ids_by_ddid = dd_table.getcol("SPECTRAL_WINDOW_ID")
        active_spw_ids = sorted({
            int(spw_ids_by_ddid[int(ddid)]) for ddid in active_ddids
        })
        with table(ms + "::SPECTRAL_WINDOW", readonly=True, ack=False) as spw_table:
            channel_counts = np.asarray(spw_table.getcol("NUM_CHAN")).reshape(-1)
            channel_freqs = spw_table.getcol("CHAN_FREQ")
            channel_widths = spw_table.getcol("CHAN_WIDTH")

        if not active_spw_ids:
            raise ValueError("Cannot determine active spectral windows in {!r}".format(ms))

        def rows(values):
            values = np.asarray(values)
            if values.dtype == object:
                return [np.asarray(row, dtype=float).reshape(-1) for row in values]
            if values.ndim == 1:
                return [np.asarray(values, dtype=float).reshape(-1)]
            return [np.asarray(row, dtype=float).reshape(-1) for row in values]

        freqs_by_spw = rows(channel_freqs)
        widths_by_spw = rows(channel_widths)
        backup_freqs = {}
        backup_widths = {}
        if backup_will_create_copy and backup_nchan is not None:
            for spw_id in active_spw_ids:
                available = int(channel_counts[spw_id])
                if (
                    backup_nchan <= 0
                    or backup_startchan < 0
                    or backup_startchan + backup_nchan > available
                ):
                    raise ValueError(
                        "--msinnchan={} with --msinstartchan={} exceeds the {} "
                        "available channels in SPW {} of {!r}".format(
                            backup_nchan, backup_startchan, available, spw_id, ms
                        )
                    )
                backup_freqs[spw_id] = freqs_by_spw[spw_id][
                    backup_startchan:backup_startchan + backup_nchan
                ]
                backup_widths[spw_id] = widths_by_spw[spw_id][
                    backup_startchan:backup_startchan + backup_nchan
                ]

        requested_nchan = resolved_options["msinnchan"]
        start_channel = resolved_options["msinstartchan"]
        # On a restart (start > 0) the .copy MS already carries the
        # --msinnchan/--msinstartchan selection and main() does not apply it
        # again, so validate against all channels of the .copy.
        selected_metadata = {}

        for spw_id in active_spw_ids:
            available = int(channel_counts[spw_id])
            if spw_id >= len(freqs_by_spw) or spw_id >= len(widths_by_spw):
                raise ValueError("Missing channel metadata for SPW {} in {!r}".format(spw_id, ms))
            frequencies = freqs_by_spw[spw_id][:available]
            widths = widths_by_spw[spw_id][:available]
            if len(frequencies) != available or len(widths) != available:
                raise ValueError("Incomplete channel metadata for SPW {} in {!r}".format(spw_id, ms))

            base_frequencies = backup_freqs.get(spw_id, frequencies)
            base_widths = backup_widths.get(spw_id, widths)
            if requested_nchan is None:
                selected_count = len(base_frequencies)
                selected_frequencies = base_frequencies
                selected_widths = base_widths
            else:
                if (
                    requested_nchan <= 0
                    or start_channel < 0
                    or start_channel + requested_nchan > len(base_frequencies)
                ):
                    raise ValueError(
                        "--msinnchan={} with --msinstartchan={} exceeds the {} "
                        "available channels in SPW {} of {!r}".format(
                            requested_nchan, start_channel, len(base_frequencies), spw_id, ms
                        )
                    )
                selected_count = requested_nchan
                selected_frequencies = base_frequencies[
                    start_channel:start_channel + requested_nchan
                ]
                selected_widths = base_widths[
                    start_channel:start_channel + requested_nchan
                ]

            selected_metadata[spw_id] = (
                len(base_frequencies),
                selected_count,
                base_frequencies,
                base_widths,
                selected_frequencies,
                selected_widths,
            )

        if (
            requested_step is None
            and resolved_options["autofrequencyaverage"]
            and not lba
        ):
            first_spw = active_spw_ids[0]
            metadata = selected_metadata[first_spw]
            input_count = requested_nchan or metadata[0]
            smear = bandwidthsmearing(
                float(np.median(metadata[3])),
                float(np.min(metadata[2])),
                float(resolved_options["imsize"]),
                verbose=False,
            )
            step = 0
            for factor in range(2, 21):
                if smear < (1.0 / factor) and input_count % factor == 0:
                    step = factor
        elif requested_step is not None:
            step = requested_step
        else:
            step = 1 if resolved_options["aoflagger"] else 0

        planned_steps.append(step)

        # On a restart average() does not run DP3 if the averaged MS exists already: it was made at
        # start=0, possibly with a channel selection that is not set now (that of --auto, for
        # example), so there is nothing to validate.
        if options["start"] > 0 and os.path.isdir(work_path(os.path.basename(ms) + ".avg")):
            continue

        for spw_id in active_spw_ids:
            _, input_count, _, _, _, selected_widths = selected_metadata[spw_id]
            if isinstance(step, str) and not step.strip().isdigit():
                match = re.fullmatch(
                    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(Hz|kHz|MHz)\s*",
                    step,
                )
                if match is None:
                    raise ValueError(
                        "Cannot validate frequency resolution {!r} from --avgfreqstep".format(step)
                    )
                resolution = float(match.group(1)) * {
                    "Hz": 1.0,
                    "kHz": 1e3,
                    "MHz": 1e6,
                }[match.group(2)]
                channel_width = abs(float(selected_widths[0]))
                if channel_width == 0:
                    raise ValueError("Zero channel width in SPW {} of {!r}".format(spw_id, ms))
                factor = max(1, int(resolution / channel_width + 0.5))
            else:
                factor = int(step)
                if factor < 0:
                    raise ValueError("--avgfreqstep cannot be negative")
                factor = max(1, factor)

            factor = min(factor, input_count)
            if input_count % factor != 0:
                raise ValueError(
                    "Frequency averaging for {!r} would leave a non-integer "
                    "channel count: SPW {} has {} selected channels and "
                    "--avgfreqstep={!r} resolves to a factor of {}".format(
                        ms, spw_id, input_count, step, factor
                    )
                )

            output_count = input_count // factor
            if check_remove_step:
                extraction_factor = min(remove_step, output_count)
                if output_count % extraction_factor != 0:
                    raise ValueError(
                        "--remove-outside-center-avgfreqstep={} cannot evenly "
                        "average the {} channels left in SPW {} of {!r} after "
                        "--avgfreqstep={!r} (factor {})".format(
                            remove_step, output_count, spw_id, ms, step, factor
                        )
                    )

    return planned_steps


def create_residual_data_column(mslist, imagebasename, pixsize, imsize,
                       channelsout, single_dual_speedup=True,
                       outcol='RESIDUAL_DATA', dysco=True,
                       idg=False, h5list=[], facetregionfile=None,
                       disable_primary_beam=False, parallelgridding=1):
    """
    Create residual-data products for the supplied Measurement Sets.

    Parameters
    ----------
    mslist : list
        Measurement Set paths.
    imagebasename : str
        Base name for generated images.
    pixsize : float
        Image pixel scale.
    imsize : int
        Image size in pixels.
    channelsout : int
        Number of output channels.
    single_dual_speedup : bool, optional
        Use the single/dual-polarization prediction speedup.
    outcol : str, optional
        Name of the output residual-data column.
    dysco : bool, optional
        Store a newly created output column using Dysco compression.
    idg : bool, optional
        Use the Image Domain Gridder for prediction.
    h5list : list of str, optional
        H5Parm solution paths; a non-empty list enables direction-dependent prediction.
    facetregionfile : str or None, optional
        Facet region file used for direction-dependent prediction.
    disable_primary_beam : bool, optional
        Disable primary-beam correction during prediction.
    ddcor : bool, optional
        Apply direction-dependent correction to extracted data.
    modelstoragemanager : str or None, optional
        WSClean model storage manager used for prediction.
    parallelgridding : int, optional
        Number of parallel gridding processes.
    metadata_compression : bool, optional
        Compress Measurement Set metadata when creating derived data.

    Returns
    -------
    None
        Results are written to disk.
    """
    # get imageheader to check frequency
    stepsize = 100000
    if len(h5list) != 0:
        datacolumn = 'DATA'  # for DDE
    else:
        datacolumn = 'CORRECTED_DATA'
 
    # predict the model non-DDE case
    if len(h5list) == 0:
        makeimage(mslist, imagebasename, pixsize, imsize,
                  channelsout, onlypredict=True,
                  idg=idg, disable_primarybeam_predict=disable_primary_beam,
                  fulljones_h5_facetbeam=not single_dual_speedup, 
                  parallelgridding=parallelgridding)
    else:  # so this we are in DDE mode as h5list is not empty
        makeimage(mslist, imagebasename, pixsize, imsize,
                  channelsout, onlypredict=True, squarebox='keepall',
                  idg=idg, h5list=h5list, facetregionfile=facetregionfile,
                  disable_primarybeam_predict=disable_primary_beam,
                  fulljones_h5_facetbeam=not single_dual_speedup, 
                  parallelgridding=parallelgridding)
     
    # write new data column with residuals
    wrnnls_driver.subtract_model_column(mslist, datacolumn, outcol, dysco=dysco, stepsize=stepsize)
    return


class _MakeimageWrnnlsImager:
    """WSClean runs of the WR-NNLS-CLEAN steps (submods/wrnnls_driver.py) through makeimage."""

    def __init__(self, selfcalcycle, mslist, h5list, facetregionfile, settings):
        self.selfcalcycle = selfcalcycle
        self.mslist = mslist
        self.h5list = h5list
        self.facetregionfile = facetregionfile
        self.settings = settings
        # create_residual_data_column predicts with -apply-facet-solutions if there are solutions
        self.applies_facet_solutions = len(h5list) > 0

    def _sync_image_shift(self):
        """makeimage takes the grid shift from args; the driver sets it in the first round with a shift."""
        if self.settings.image_shift:
            args['image_shift'] = self.settings.image_shift

    def predict_subtract(self, modelbase, nchan, outcol):
        """Predict the model images and write outcol = data - MODEL_DATA."""
        self._sync_image_shift()
        create_residual_data_column(self.mslist, modelbase, args['pixelscale'], args['imsize'], nchan,
                                    single_dual_speedup=args['single_dual_speedup'], outcol=outcol,
                                    dysco=args['dysco'], idg=False, h5list=self.h5list,
                                    facetregionfile=self.facetregionfile,
                                    disable_primary_beam=args['disable_primary_beam'],
                                    parallelgridding=args['parallelgridding'])

    def dirty_psf(self, base, shift, psfonly, dirtyonly=False):
        """
        Dirty images and PSFs of RESIDUAL_DATA with the weighting of the CLEAN (with ``dirtyonly`` the dirty
        images only, with ``psfonly`` the full-size PSF only).
        """
        self._sync_image_shift()
        makeimage(self.mslist, base, args['pixelscale'],
                  args['imsize'], args['channelsout'], niter=0,
                  robust=args['robust'], uvminim=args['uvminim'], uvmaxim=args['uvmaxim'], multiscale=False,
                  fitspectralpol=0, automask=0, predict=False, removenegativecc=False, forced_imcol='RESIDUAL_DATA',
                  parallelgridding=args['parallelgridding'], selfcalcycle=self.selfcalcycle,
                  paralleldeconvolution=(args['paralleldeconvolution']
                                         if args['ddpsfgrid'] and not psfonly and not dirtyonly else 0),
                  h5list=self.h5list, facetregionfile=self.facetregionfile, DDEimaging=args['DDE'],
                  disable_primarybeam_image=args['disable_primary_beam'],
                  disable_primarybeam_predict=args['disable_primary_beam'],
                  fulljones_h5_facetbeam=not args['single_dual_speedup'], dirtypsfonly=True,
                  shift_override=shift, psfonly=psfonly, dirtyonly=dirtyonly)


def prepare_wrnnls_imaging(selfcalcycle, mslist, h5list, facetregionfile, fitsmask=None):
    """
    Fit the positive model of the WR-NNLS-CLEAN sky model and subtract it from the data (--auto-wrnnls).

    The steps are in submods/wrnnls_driver.prepare_wrnnls_imaging (shared with wsclean-wrnnls); here
    the WSClean runs are done with makeimage and the settings are taken from the facetselfcal options.

    Parameters
    ----------
    selfcalcycle : int
        Selfcal cycle about to be imaged.
    mslist : list of str
        Measurement Sets of the run.
    h5list : list of str
        Merged h5parms applied in the imaging (DDE), empty for DI.
    facetregionfile : str or None
        Facet region file (DDE).
    fitsmask : str or None
        Clean mask of this imaging cycle (on the grid of the previous image); the automatic region is
        limited to it.

    Returns
    -------
    numpy.ndarray
        Positive model per output channel (nchan, ny, nx), for makeimage(wrnnls_model=...).
    """
    if len(h5list) == 0:
        h5list = []
        facetregionfile = None
    settings = wrnnls_driver.WrnnlsSettings(
        channelsout=args['channelsout'], pixelscale=args['pixelscale'], imsize=args['imsize'],
        ddpsfgrid=args['ddpsfgrid'], ds9region=args['wrnnls_region'], multiscale=args['wrnnls_multiscale'],
        gridshift=args['wrnnls_gridshift'], centre_psf=args['wrnnls_centre_psf'],
        island_min_dr=wrnnls_island_min_dr(mslist, args), image_shift=args.get('image_shift'),
        # with facet solutions: fit the parts to the residual of the complete previous model (see wrnnls_driver)
        residual_fit=bool(args['DDE']) and len(h5list) > 0,
        facet_regions=facetregionfile if len(h5list) > 0 else None)
    name = os.path.basename(args['imagename'])
    xs = wrnnls_driver.prepare_wrnnls_imaging(
        _MakeimageWrnnlsImager(selfcalcycle, mslist, h5list, facetregionfile, settings), settings, mslist,
        prevbase=args['imagename'] + str(selfcalcycle - 1).zfill(3),
        tag=name + str(selfcalcycle).zfill(3), prevtag=name + str(selfcalcycle - 1).zfill(3),
        fitsmask=fitsmask)
    if settings.image_shift:
        args['image_shift'] = settings.image_shift
    return xs


# losotolofarbeam('P214+55_PSZ2G098.44+56.59.dysco.sub.shift.avg.weights.ms.archive_templatejones.h5', 'amplitude000', 'P214+55_PSZ2G098.44+56.59.dysco.sub.shift.avg.weights.ms.archive', inverse=False, useElementResponse=False, useArrayFactor=True, useChanFreq=True)


# flagms_startend('P215+50_PSZ2G089.52+62.34.dysco.sub.shift.avg.weights.ms.archive','phaseonlyP215+50_PSZ2G089.52+62.34.dysco.sub.shift.avg.weights.ms.archivesolsgrid_9.h5', 2)


# removestartendms('P219+50_PSZ2G084.10+58.72.dysco.sub.shift.avg.weights.ms.archive',endtime='16-Apr-2015/02:14:47.0')
# removestartendms('P223+50_PSZ2G084.10+58.72.dysco.sub.shift.avg.weights.ms.archive',starttime='24-Feb-2015/22:16:00.0')
# removestartendms('P223+52_PSZ2G088.98+55.07.dysco.sub.shift.avg.weights.ms.archive',starttime='19-Feb-2015/22:40:00.0')
# removestartendms('P223+55_PSZ2G096.14+56.24.dysco.sub.shift.avg.weights.ms.archive',starttime='31-Mar-2015/20:11:00.0')
# removestartendms('P227+53_PSZ2G088.98+55.07.dysco.sub.shift.avg.weights.ms.archive',starttime='19-Feb-2015/22:40:00.0')


@_track_resource_step("Facet layout and DD sky model")
def prepare_DDE(imagebasename, selfcalcycle, mslist,
                DDE_predict='DP3', restart=False, disable_IDG_DDE_predict=True,
                telescope='LOFAR', skyview=None, wscleanskymodel=None,
                skymodel=None):
    """
    Prepare direction-dependent calibration and imaging inputs.

    Parameters
    ----------
    imagebasename : str
        Base image name.
    selfcalcycle : int
        Current self-calibration cycle.
    mslist : list
        Measurement Set paths.
    DDE_predict : str, optional
        Prediction method used for direction-dependent calibration.
    restart : bool, optional
        Reuse products from the preceding cycle when preparing the solve.
    disable_IDG_DDE_predict : bool, optional
        Disable IDG for direction-dependent prediction.
    telescope : str, optional
        Telescope used to select beam and imaging behavior.
    skyview : str or None, optional
        External sky-view FITS image used to initialize the facets.
    wscleanskymodel : str or None, optional
        WSClean model-image basename used as the initial model.
    skymodel : str or None, optional
        Sky-model file used as the initial model.

    Returns
    -------
    tuple
        Five values: model-data column names, DDE sky model, solution intervals,
        smoothness constraints, and per-direction solve-selection flags.
    """
    if telescope == 'LOFAR' and not disable_IDG_DDE_predict:
        idg = True  # predict WSCLEAN with beam using IDG (wsclean facet mode with h5 is not efficient here)
    else:
        idg = False

   
    solints, smoothness, soltypelist_includedir = create_facet_directions(imagebasename, selfcalcycle, args=args,
                                                              targetFlux=args['targetFlux'], ms=mslist[0], imsize=args['imsize'],
                                                              pixelscale=args['pixelscale'], numClusters=args['Nfacets'],
                                                              facetdirections=args['facetdirections'], restart=restart)
    # Keep the facet layout of each cycle; facets.reg itself is overwritten every
    # cycle (on a restart create_facet_directions keeps the previous facets.reg).
    if not restart and os.path.isfile('facet_regions/facets.reg'):
        shutil.copy('facet_regions/facets.reg',
                    'facet_regions/facets_' + str(selfcalcycle).zfill(3) + '.reg')
    # Automatic direction finding writes directions/directions_NNN.txt itself; record
    # the directions taken from --facetdirections in the same way (for the HTML report).
    if not restart and not args['auto_directions'] and args['facetdirections'] is not None:
        write_cycle_directions(args['facetdirections'], selfcalcycle)
    
    # testing
    #if solints is not None and isinstance(args['facetdirections'], str):
    #    soltypelist_includedir = np.swapaxes(np.array([soltypelist_includedir] * len(mslist)), 1, 0).T.tolist()
    #print(soltypelist_includedir.tolist())
    #print(type(soltypelist_includedir))
    #print((np.array(soltypelist_includedir)).shape)
    #sys.exit()
    
    # --- start CREATE fits_images/facets.fits -----
    # remove previous fits_images/facets.fits if needed
    if os.path.isfile('fits_images/facets.fits'):
        Path('fits_images/facets.fits').unlink(missing_ok=True)
    if skyview == None:
        if not restart and wscleanskymodel is None and skymodel is None:
            shutil.copy(imagebasename + str(selfcalcycle).zfill(3) + '-MFS-image.fits', 'fits_images/facets.fits')
        if not restart and wscleanskymodel is not None:
            create_empty_fitsimage(mslist[0], int(args['imsize']), float(args['pixelscale']), 'fits_images/facets.fits')
        if not restart and skymodel is not None:
            create_empty_fitsimage(mslist[0], int(args['imsize']), float(args['pixelscale']), 'fits_images/facets.fits')
    else:
        shutil.copy(skyview, 'fits_images/facets.fits')

    if restart:  # in that case we also have a previous image avaialble
        shutil.copy(imagebasename + str(selfcalcycle - 1).zfill(3) + '-MFS-image.fits', 'fits_images/facets.fits')

    # --- end CREATE fits_images/facets.fits -----

    # FILL in fits_images/facets.fits with values, every facets get a constant value, for lsmtool
    hdu = fits.open('fits_images/facets.fits')
    hduflat = flatten(hdu)
    region = pyregion.open('facet_regions/facets.reg')
    dirofinput = os.path.dirname('facet_regions/facets.reg')
    if dirofinput == '':
        dirofinput = '.'
    
    for facet_id, facet in enumerate(region):
        region[facet_id:facet_id + 1].write(dirofinput + '/facet' + str(facet_id) + '.reg')  # split facet from region file
        r = pyregion.open(dirofinput + '/facet' + str(facet_id) + '.reg')
        terminal_print('Filling fits_images/facets.fits with:', dirofinput + '/facet' + str(facet_id) + '.reg')
        manualmask = r.get_mask(hdu=hduflat)
        if len(hdu[0].data.shape) == 4:
            hdu[0].data[0][0][np.where(manualmask == True)] = facet_id
        else:
            hdu[0].data[np.where(manualmask == True)] = facet_id
    hdu.writeto('fits_images/facets.fits', overwrite=True)

    if restart:
        # restart with DDE_predict=DP3 because then only the variable modeldatacolumns is made
        # So the wsclean predict step is skipped in makeimage but variable modeldatacolumns is created
        modeldatacolumns = makeimage(mslist, imagebasename + str(selfcalcycle).zfill(3),
                                     args['pixelscale'], args['imsize'], args['channelsout'], predict=True,
                                     onlypredict=True, facetregionfile='facet_regions/facets.reg',
                                     DDE_predict='DP3',
                                     disable_primarybeam_image=args['disable_primary_beam'],
                                     disable_primarybeam_predict=args['disable_primary_beam'],
                                     fulljones_h5_facetbeam=not args['single_dual_speedup'], parallelgridding=args['parallelgridding'], selfcalcycle=selfcalcycle)
        # selfcalcycle-1 because makeimage has not yet produced an image at this point
        if args['fitspectralpol'] > 0 and DDE_predict == 'DP3':
            dde_skymodel = groupskymodel(imagebasename + str(selfcalcycle - 1).zfill(3) + '-sources.txt', 'fits_images/facets.fits')
        else:
            dde_skymodel = 'dummy.skymodel'  # no model exists if spectralpol is turned off
    elif skyview is not None:
        modeldatacolumns = makeimage(mslist, imagebasename + str(selfcalcycle).zfill(3),
                                     args['pixelscale'], args['imsize'], args['channelsout'], predict=True,
                                     onlypredict=True, facetregionfile='facet_regions/facets.reg',
                                     DDE_predict=DDE_predict,
                                     disable_primarybeam_image=args['disable_primary_beam'],
                                     disable_primarybeam_predict=args['disable_primary_beam'],
                                     fulljones_h5_facetbeam=not args['single_dual_speedup'], parallelgridding=args['parallelgridding'], selfcalcycle=selfcalcycle)
        if args['fitspectralpol'] > 0:
            dde_skymodel = groupskymodel(imagebasename + str(selfcalcycle).zfill(3) + '-sources.txt', 'fits_images/facets.fits')  # imagebasename
        else:
            dde_skymodel = 'dummy.skymodel'  # no model exists if spectralpol is turned off

    elif wscleanskymodel is not None:  # DDE wscleanskymodel solve at the start

        nonpblist = glob.glob(wscleanskymodel + '-????-model.fits')
        pblist = glob.glob(wscleanskymodel + '-????-model-pb.fits')

        if len(pblist) > 0:
            channelsout_forpredict = len(pblist)
        else:
            channelsout_forpredict = len(nonpblist)

        modeldatacolumns = makeimage(mslist, wscleanskymodel,
                                     args['pixelscale'], args['imsize'], channelsout_forpredict, predict=True,
                                     onlypredict=True, facetregionfile='facet_regions/facets.reg',
                                     DDE_predict='WSCLEAN', idg=idg,
                                     disable_primarybeam_image=args['disable_primary_beam'],
                                     disable_primarybeam_predict=args['disable_primary_beam'],
                                     fulljones_h5_facetbeam=not args['single_dual_speedup'], parallelgridding=args['parallelgridding'], selfcalcycle=selfcalcycle)
        # assume there is no model for DDE wscleanskymodel solve at the start
        # since we are making image000 afterwards anyway setting a dummy now is ok
        dde_skymodel = 'dummy.skymodel'
        terminal_print('Model data columns:', modeldatacolumns)
    else:
        modeldatacolumns = makeimage(mslist, imagebasename + str(selfcalcycle).zfill(3),
                                     args['pixelscale'], args['imsize'], args['channelsout'], predict=True,
                                     onlypredict=True, facetregionfile='facet_regions/facets.reg',
                                     DDE_predict=DDE_predict, idg=idg,
                                     disable_primarybeam_image=args['disable_primary_beam'],
                                     disable_primarybeam_predict=args['disable_primary_beam'],
                                     fulljones_h5_facetbeam=not args['single_dual_speedup'], parallelgridding=args['parallelgridding'], selfcalcycle=selfcalcycle)
        if args['fitspectralpol'] > 0 and DDE_predict == 'DP3':
            dde_skymodel = groupskymodel(imagebasename + str(selfcalcycle).zfill(3) + '-sources.txt', 'fits_images/facets.fits')
        else:
            dde_skymodel = 'dummy.skymodel'  # no model exists if spectralpol is turned off
    # check if -pb version of source list exists
    # needed because image000 does not have a pb version as no facet imaging is used, however, if IDG is used it does exist and hence the following does also handfle that
    if telescope == 'LOFAR' and wscleanskymodel is None:  # not for MeerKAT because WSClean still has a bug if no primary beam is used, for now assume we do not use a primary beam for MeerKAT
        if os.path.isfile('fits_images/' + imagebasename + str(selfcalcycle).zfill(3) + '-sources-pb.txt'):
            if args['fitspectralpol'] > 0:
                dde_skymodel = groupskymodel(imagebasename + str(selfcalcycle).zfill(3) + '-sources-pb.txt',
                                             'fits_images/facets.fits')
            else:
                dde_skymodel = 'dummy.skymodel'  # no model exists if spectralpol is turned off

    # to create the correct dimensions in case args['facetdirections'] is a string and not a list (in that case the same solints, smoothness and soltypelist_includedir is used for all directions)
    if isinstance(args['facetdirections'], str):
        if solints is not None:
            solints = np.swapaxes(np.array([solints] * len(mslist)), 1, 0).T.tolist()
        if smoothness is not None:
            smoothness = np.swapaxes(np.array([smoothness] * len(mslist)), 1, 0).T.tolist()
        if soltypelist_includedir is not None:
            soltypelist_includedir = np.swapaxes(np.array([soltypelist_includedir] * len(mslist)), 1, 0).T.tolist()
    if isinstance(args['facetdirections'], list):
        if solints is not None:
            solints = solints.tolist()
        if smoothness is not None:
            smoothness = smoothness.tolist()
        if soltypelist_includedir is not None:
            soltypelist_includedir = soltypelist_includedir.tolist()

    return modeldatacolumns, dde_skymodel, solints, smoothness, soltypelist_includedir


def polalign_hpbw(mslist):
    """Primary-beam HPBW (degrees) for the polalign model radius: the smallest of the MSs, each at its
    central frequency."""
    return min(primary_beam_fwhm_deg(telescope_of(ms), 0.5 * (f.min() + f.max()))
               for ms, f in zip(mslist, ms_channel_frequencies(mslist)))


def polalign_solve(jobs, selfcalcycle, soltypenumber, soltypecycles_list):
    """
    Polarisation-angle alignment (soltype polalign) of all MSs together (see submods/polalign_run.py).

    Groups the MSs by observation (--polalign-groups), images the Q/U model (the first polalign cycle
    from the group of the --polalign-reference MS or of the first MS, later cycles from all MSs), keeps
    it within --polalign-radius / --polalign-region, predicts it into every MS, corrupts it with the
    solutions solved earlier in this cycle, runs the PolAlign DP3 step on DATA, fits psi0 per group
    (per --polalign-psi0-solint) and RM per solution interval, and writes the h5parms after the common
    gauge fix.

    Parameters
    ----------
    jobs : list of tuple
        (msnumber, ms, parmdb, solint, nchan, earlier_parmdbs) per MS solved in this cycle.
    selfcalcycle : int
        Selfcal cycle.
    soltypenumber : int
        Index of polalign in --soltype-list.
    soltypecycles_list : list
        Start cycle per soltype and MS.
    """
    mslist_pa = [job[1] for job in jobs]
    cycle = str(selfcalcycle).zfill(3)
    os.makedirs('polalign', exist_ok=True)
    # Q/U model: the first polalign cycle from one MS, later cycles from all MSs (their corrected data
    # include the alignment of the previous cycle)
    # MSs of one observation (split in time or frequency) form a group with one psi0
    msgroup = polalign_observation_groups(mslist_pa, args['polalign_groups'])
    for g in sorted(set(msgroup)):
        members = [os.path.basename(ms) for ms, mg in zip(mslist_pa, msgroup) if mg == g]
        terminal_print('polalign: group %d: %s' % (g, ', '.join(members)))
    # the working MSs carry suffixes (.copy, .avg, .phaseup, ...): find the one made from the reference input MS
    if args['polalign_reference'] == 'mean':
        ref, reference = 0, 'mean'
    else:
        ref = polalign_reference_index(mslist_pa, args['polalign_reference'], inputs=args['ms'])
        reference = mslist_pa[ref]
    first = selfcalcycle <= min(soltypecycles_list[soltypenumber][job[0]] for job in jobs)
    if first:  # the MSs of one observation: one frame, so they can be imaged together
        imlist = [ms for ms, mg in zip(mslist_pa, msgroup) if mg == msgroup[ref]]
    else:
        imlist = mslist_pa
    datacolumn = 'CORRECTED_DATA' if all(mscolexist(ms, 'CORRECTED_DATA') for ms in imlist) else 'DATA'
    # model channels shared by all MSs (none without data of any MS); the imaging and each predict use
    # the part of it that their MSs cover (WSClean refuses an output channel without data)
    divfreqs, nout = polalign_channel_grid(ms_channel_frequencies(mslist_pa), channelsout=args['polalign_channelsout'],
                                           phimax=args['polalign_phimax'])
    img_divfreqs, img_channels = polalign_subgrid(divfreqs, ms_channel_frequencies(imlist))
    # outside the band of the imaged MSs the predict extrapolates the model: left out of the solve
    freqrange = polalign_model_freqrange(ms_channel_frequencies(imlist))
    modelname = 'polalign/polalign_model_selfcalcycle' + cycle
    for f in glob.glob(modelname + '-*.fits'):
        os.remove(f)
    # multiscale as in the Stokes I imaging of this cycle, with fewer scales
    multiscale = bool(args['multiscale']) and selfcalcycle >= args['multiscale_start']
    maxscales = POLALIGN_MULTISCALE_MAXSCALES
    if args['multiscalemaxscales'] > 0:
        maxscales = min(maxscales, int(args['multiscalemaxscales']))
    # off-axis sources are left out of the model: the image only has to cover the model radius
    hpbw = polalign_hpbw(mslist_pa)
    radius, radius_text = polalign_model_radius(args['polalign_radius'], args['polalign_radius_hpbw'],
                                                args['polalign_region'], hpbw)
    if args['polalign_imsize'] is not None:
        imsize_pa = int(args['polalign_imsize'])
    else:
        imsize_pa = polalign_model_imsize(radius, args['pixelscale'], args['imsize'])
    # parallel deconvolution is sized for the Stokes I image: only when it splits the Q/U image
    paralleldeconvolution = args['paralleldeconvolution'] if 2 * args['paralleldeconvolution'] <= imsize_pa else 0
    rm_deconvolution = polalign_rm_deconvolution_available()
    terminal_print('polalign: Q/U model from ' + ', '.join(imlist) + ' (' + datacolumn + '), '
                   + str(len(img_channels)) + ' of the ' + str(nout) + ' channels, ' + str(imsize_pa) + ' x '
                   + str(imsize_pa) + ' pixels' + (', multiscale' if multiscale else ''))
    with resource_phase("imaging"):
        run(polalign_model_imaging_command(imlist, modelname, img_divfreqs, len(img_channels), imsize_pa, args['pixelscale'],
                                           args['robust'], args['niter'], datacolumn, uvmin=args['uvminim'],
                                           uvmax=args['uvmaxim'], ncpu=args['ncpu_max_WSClean'],
                                           multiscale=multiscale, multiscale_bias=args['multiscalescalebias'],
                                           multiscale_maxscales=maxscales,
                                           rm_deconvolution=rm_deconvolution,
                                           parallel_deconvolution=paralleldeconvolution,
                                           parallel_gridding=args['parallelgridding']), log=True)

    with table(mslist_pa[0] + '/FIELD', ack=False) as t:
        phasedir = np.degrees(t.getcol('PHASE_DIR')[0, 0])
    if radius is not None and 0.5 * imsize_pa * float(args['pixelscale']) / 3600. < radius:
        terminal_print('WARNING: polalign: the Q/U image (%d pixels) does not cover the model radius %s: '
                       'the model is cut off at the image edge' % (imsize_pa, radius_text))
    kept = polalign_mask_model(modelname, (phasedir[0] % 360., phasedir[1]), radius=radius,
                               region=args['polalign_region'])
    terminal_print('polalign: model kept within ' + radius_text
                   + (' and ' + args['polalign_region'] if radius is not None and args['polalign_region'] else '')
                   + ' (%.1f%% of the pixels)' % (100. * kept))

    # MODEL_POLALIGN carries all four correlations: Sisco in its full mode when the run compresses its
    # model columns with Sisco (the stokes_i and diagonal modes would drop the polarised signal)
    sisco = args['modelstoragemanager'] is not None and 'sisco' in str(args['modelstoragemanager'])
    storagemanager = 'sisco' if sisco else None
    parmdbs = []
    predict_channels = {}
    for msnumber, ms, parmdb, solint, nchan, earlier in jobs:
        # the model channels of this MS's band, renumbered from 0 (links), with its own -channels-out
        linkname = modelname + '_predict'
        pred_divfreqs, pred_nout = polalign_predict_model_links(modelname, (divfreqs, img_channels),
                                                               ms_channel_frequencies([ms])[0], linkname)
        predict_channels[os.path.basename(ms)] = int(pred_nout)
        with resource_phase("predict"):
            run(polalign_predict_command(ms, linkname, pred_divfreqs, pred_nout, ncpu=args['ncpu_max_WSClean'],
                                         storagemanager=storagemanager), log=True)
        for f in glob.glob(linkname + '-*-model.fits'):
            os.remove(f)
        if len(earlier) > 0:  # the solutions solved before in this cycle, as DDECal sees MODEL_DATA
            applycal(ms, earlier, msincol=POLALIGN_MODEL_COLUMN, msoutcol=POLALIGN_MODEL_COLUMN, dysco=False,
                     invert=False, modelstoragemanager=storagemanager)
        for f in [parmdb, parmdb + '.sums.npz', parmdb + '.fit.json']:
            Path(f).unlink(missing_ok=True)
        with resource_phase("solve"):
            run(polalign_solve_command(ms, parmdb, int(format_solint(solint, ms)), format_nchan(nchan, ms),
                                       args['polalign_rmmax'], numthreads=args['ncpu_max_DP3solve'],
                                       freqrange=freqrange, uvlambdamin=solve_uvmin(ms, soltypenumber),
                                       uvlambdamax=solve_uvmax(soltypenumber), rmrate=args['polalign_rmrate']),
                log=True)
        remove_column_ms(ms, POLALIGN_MODEL_COLUMN)
        parmdbs.append(parmdb)

    def plotfile(ms):
        os.makedirs('solution_plots_' + os.path.basename(ms), exist_ok=True)
        return ('solution_plots_' + os.path.basename(ms) + '/polalign' + str(soltypenumber)
                + '_selfcalcycle' + cycle + '_nolosoto.png')

    # how the step ran, for the report (stored in the summary of the cycle)
    allfreqs = np.concatenate([np.asarray(f, dtype=float) for f in ms_channel_frequencies(mslist_pa)])
    widths = np.diff(np.concatenate([[allfreqs.min()], np.asarray(divfreqs, dtype=float), [allfreqs.max()]]))

    def optional_float(value):
        """A number, a list of numbers or None, as json values (a uv-cut can be given per MS)."""
        if value is None:
            return None
        if isinstance(value, (list, tuple, np.ndarray)):
            return [optional_float(v) for v in value]
        try:
            return float(value)
        except (TypeError, ValueError):
            return str(value)

    settings = {
        'reference': 'mean' if reference == 'mean' else os.path.basename(reference),
        'groups_option': str(args['polalign_groups']), 'n_groups': len(set(msgroup)),
        'first_cycle': bool(first), 'imaged_ms': [os.path.basename(ms) for ms in imlist],
        'datacolumn': datacolumn,
        'imsize': int(imsize_pa), 'imsize_option': args['polalign_imsize'] is not None,
        'pixelscale_arcsec': float(args['pixelscale']),
        'channels_out': int(nout), 'channelsout_option': args['polalign_channelsout'],
        'imaged_channels': len(img_channels), 'predict_channels': predict_channels,
        'phimax': float(args['polalign_phimax']),
        'channel_width_mhz': [float(widths.min()) / 1e6, float(widths.max()) / 1e6],
        'band_mhz': [float(allfreqs.min()) / 1e6, float(allfreqs.max()) / 1e6],
        'fit_band_mhz': [float(freqrange[0]) / 1e6, float(freqrange[1]) / 1e6],
        'multiscale': bool(multiscale), 'multiscale_maxscales': int(maxscales) if multiscale else None,
        'rm_deconvolution': bool(rm_deconvolution),
        'niter': int(args['niter']), 'robust': optional_float(args['robust']),
        'uvmin_lambda': optional_float(args['uvminim']), 'uvmax_lambda': optional_float(args['uvmaxim']),
        'radius_deg': optional_float(radius), 'radius_text': radius_text, 'hpbw_deg': float(hpbw),
        'region': args['polalign_region'], 'kept_fraction': float(kept),
        'rmmax': float(args['polalign_rmmax']), 'rmrate': float(args['polalign_rmrate']),
        'psi0_solint': None if args['polalign_psi0_solint'] is None else str(args['polalign_psi0_solint']),
        'solint': {os.path.basename(job[1]): str(job[3]) for job in jobs},
        'nchan': {os.path.basename(job[1]): str(job[4]) for job in jobs},
        'solve_uvmin_lambda': {os.path.basename(job[1]): optional_float(solve_uvmin(job[1], soltypenumber))
                               for job in jobs},
        'solve_uvmax_lambda': optional_float(solve_uvmax(soltypenumber)),
    }
    summary = polalign_gauge_and_write(mslist_pa, parmdbs, reference=reference,
                                       rmmax=args['polalign_rmmax'], rmrate=args['polalign_rmrate'],
                                       summaryfile='polalign/polalign_selfcalcycle' + cycle + '.json',
                                       plotdir=plotfile, msgroup=msgroup,
                                       psi0_solint=polalign_parse_duration(args['polalign_psi0_solint']),
                                       overviewfile='polalign/polalign' + str(soltypenumber) + '_selfcalcycle'
                                       + cycle + '_per_ms_nolosoto.png', settings=settings)
    terminal_print('polalign: gauge psi0 %.2f deg, RM %.3f rad/m^2 (subtracted from all MSs)'
                   % (summary['gauge_psi0_deg'], summary['gauge_rm']))
    for ms in mslist_pa:
        r = summary['ms'][os.path.basename(ms)]
        terminal_print('polalign: %s (group %d) psi0 %.2f +- %.2f deg%s, mean RM %.3f +- %.3f rad/m^2 '
                       '(before the gauge)'
                       % (os.path.basename(ms), r['group'], r['psi0_deg'], r['psi0_err_deg'],
                          ' (mean of %d psi0 intervals)' % r['n_psi0'] if r.get('n_psi0', 1) > 1 else '',
                          r['rm_mean'], r['rm_mean_err']))


# this version corrupts the MODEL_DATA column
# solves and applycal mark themselves; the work around them (model and smoothing steps,
# merging, flagging and plotting the solutions) shows as solution processing
@_track_resource_phase("solutions")
def calibrateandapplycal(mslist, selfcalcycle, solint_list, nchan_list,
                         soltypecycles_list, smoothnessconstraint_list,
                         smoothnessreffrequency_list, smoothnessspectralexponent_list,
                         smoothnessrefdistance_list,
                         antennaconstraint_list, resetsols_list, resetdir_list, normamps_list,
                         BLsmooth_list,
                         solve_msinnchan_list, solve_msinstartchan_list,
                         antenna_averaging_factors_list, antenna_smoothness_factors_list,
                         soltypelist_includedir,
                         normamps=False, normamps_per_ms=False, skymodel=None,
                         predictskywithbeam=False,
                         longbaseline=False,
                         skymodelsource=None,
                         skymodelpointsource=None, wscleanskymodel=None, skymodelsetjy=False,
                         mslist_beforephaseup=None,
                         modeldatacolumns=[], dde_skymodel=None,
                         DDE_predict='WSCLEAN',
                         mslist_beforeremoveinternational=None):
    """
    Solve and apply calibration solutions to Measurement Sets.

    Parameters
    ----------
    mslist : list
        Measurement Set paths.
    selfcalcycle : int
        Current self-calibration cycle.
    solint_list : list
        Solution intervals.
    nchan_list : list
        Solution channel counts.
    soltypecycles_list : list
        Cycles at which each configured solution type is solved.
    smoothnessconstraint_list : list
        Spatial smoothness constraints for each solution type and Measurement Set.
    smoothnessreffrequency_list : list
        Reference frequencies for the smoothness constraints.
    smoothnessspectralexponent_list : list
        Spectral exponents used to scale smoothness constraints.
    smoothnessrefdistance_list : list
        Reference distances used by the smoothness constraints.
    antennaconstraint_list : list
        Antenna-selection constraints for each solve.
    resetsols_list : list
        Solution types to reset before solving.
    resetdir_list : list
        Direction selections to reset before solving.
    normamps_list : list
        Per-solve amplitude-normalization settings.
    BLsmooth_list : list
        Per-solve baseline-smoothing settings.
    solve_msinnchan_list : list
        Channel counts used for each solve.
    solve_msinstartchan_list : list
        Starting channel indices used for each solve.
    antenna_averaging_factors_list : list
        Per-solve antenna averaging factors.
    antenna_smoothness_factors_list : list
        Per-solve antenna smoothness factors.
    soltypelist_includedir : list
        Per-direction selection of solution types.
    normamps : bool, optional
        Normalize amplitudes when solving against the supplied sky model.
    normamps_per_ms : bool, optional
        Normalize amplitudes independently for each Measurement Set.
    skymodel : str, list of str, or None, optional
        Sky-model file or files used for prediction and calibration.
    predictskywithbeam : bool, optional
        Include the beam model when predicting the sky model.
    longbaseline : bool, optional
        Whether the data include long baselines.
    skymodelsource : str, list of str, or None, optional
        Source selection passed to sky-model prediction.
    skymodelpointsource : float or None, optional
        Flux density of a point-source model, when requested.
    wscleanskymodel : str, list of str, or None, optional
        WSClean model-image basename or basenames used for prediction.
    skymodelsetjy : bool, optional
        Use CASA setjy to create the initial model.
    mslist_beforephaseup : list of str or None, optional
        Original Measurement Set paths before phase-up processing.
    modeldatacolumns : list of str, optional
        Direction-dependent model-data column names.
    dde_skymodel : str or None, optional
        Grouped sky model used for direction-dependent prediction.
    DDE_predict : str, optional
        Prediction backend for direction-dependent calibration.
    mslist_beforeremoveinternational : list of str or None, optional
        Measurement Set paths before international stations were removed.

    Returns
    -------
    list of str
        H5Parm paths required for WSClean prediction in later processing, or an
        empty list when no such solutions are needed.
    """
    ## --- start STACK code ---
    if args['stack']:
        # create MODEL_DATA because in case it does not exist (needed in case user gives external model(s))
        # only for first (=0) selfcalcycle cycle and if user provides a model
        if ((skymodel is not None) or (skymodelpointsource is not None)
            or (wscleanskymodel is not None)) and selfcalcycle == 0:
            for ms_id, ms in enumerate(mslist):  # do the predicts (only used for stacking)
                terminal_print('Doing sky predict for stacking...')
                if skymodel is not None and type(skymodel) is str:
                    predictsky(ms, skymodel, modeldata='MODEL_DATA', predictskywithbeam=predictskywithbeam,
                               sources=skymodelsource, modelstoragemanager=args['modelstoragemanager'])
                if skymodel is not None and type(skymodel) is list:
                    predictsky(ms, skymodel[ms_id], modeldata='MODEL_DATA', predictskywithbeam=predictskywithbeam,
                               sources=skymodelsource, modelstoragemanager=args['modelstoragemanager'])
                if wscleanskymodel is not None and type(wscleanskymodel) is str and not args['phasediff_only']:
                    makeimage([ms], wscleanskymodel, 1., 1.,
                              len(glob.glob(wscleanskymodel + '-????-model.fits')),
                              0, 0.0, onlypredict=True, idg=False,
                              fulljones_h5_facetbeam=not args['single_dual_speedup'])
                if wscleanskymodel is not None and type(wscleanskymodel) is list and not args['phasediff_only']:
                    makeimage([ms], wscleanskymodel[ms_id], 1., 1.,
                              len(glob.glob(wscleanskymodel[ms_id] + '-????-model.fits')),
                              0, 0.0, onlypredict=True, idg=False,
                              fulljones_h5_facetbeam=not args['single_dual_speedup'])

                # create MODEL_DATA (no dysco!)
                if skymodelpointsource is not None and type(skymodelpointsource) is float:
                    set_constant_model_column(ms, 'MODEL_DATA', skymodelpointsource,
                                              modelstoragemanager=args['modelstoragemanager'], log=True)

                if skymodelpointsource is not None and type(skymodelpointsource) is list:
                    set_constant_model_column(ms, 'MODEL_DATA', skymodelpointsource[ms_id],
                                              modelstoragemanager=args['modelstoragemanager'], log=True)


        # do the stack and normalization
        # mslist_stacked = stacked MS (one per common time axis / timestack); mss_timestacks = list of MSs that were used to create each stack
        mslist_stacked, mss_timestacks = stackwrapper(mslist, msout_prefix='stack', column_to_normalise='DATA')
        mslist_orig = mslist[:]  # so we can use it for the applycal
        mslist = mslist_stacked

        # set MODEL_DATA to point source in stacks
        for ms in mslist:
            t = table(ms, ack=False)
            if 'MODEL_DATA' not in t.colnames():
                t.close()
                run(f'DP3 msin={ms} msout=. msout.datacolumn=MODEL_DATA steps=[]', log=True)
            else:
                t.close()
            terminal_print(f'Predict point source for  {ms}')
            # do the predict with taql
            #run(f"taql 'update {ms} set MODEL_DATA[,0]=(1.0+0i)'", log=True)
            #run(f"taql 'update {ms} set MODEL_DATA[,3]=(1.0+0i)'", log=True)
            #run(f"taql 'update {ms} set MODEL_DATA[,1]=(0+0i)'", log=True)
            #run(f"taql 'update {ms} set MODEL_DATA[,2]=(0+0i)'", log=True)
            # code above is not sisco proof, as it cannot write to one index at a time so do it in one go:
            nchan = len(get_frequencies_from_ms(ms))
            run(f"taql 'update {ms} set MODEL_DATA=array([1.0+0i,0+0i,0+0i,1.0+0i], [{nchan},4])'", log=True, taql=True)


        # set all these to None to avoid skymodel predicts in runDPPPbase()
        skymodelpointsource = None
        wscleanskymodel = None
        skymodel = None
        skymodelsetjy = False
    ## --- end STACK code ---

    if len(modeldatacolumns) > 1:
        merge_all_in_one = False
    else:
        merge_all_in_one = True

    soltypecycles_list_array = np.array(soltypecycles_list)  # needed to slice (slicing does not work in nested l
    pertubation = []  # len(mslist)
    for _ in mslist:
        pertubation.append(False)

    parmdbmergelist = [[] for _ in
                       range(len(mslist))]  # [[],[],[],[]] nested list length mslist used for Jurjen's h5_merge
    # LOOP OVER THE ENTIRE SOLTYPE LIST (so includes pertubations via a pre-applycal)
    for soltypenumber, soltype in enumerate(args['soltype_list']):
        # SOLVE LOOP OVER MS
        parmdbmslist = []
        polalign_jobs = []  # polalign: all MSs are solved together after the loop (common gauge)
        for msnumber, ms in enumerate(mslist):
            # check we are above far enough in the selfcal to solve for the extra pertubation
            if selfcalcycle >= soltypecycles_list[soltypenumber][msnumber]:
                terminal_print('selfcalcycle, soltypenumber', selfcalcycle, soltypenumber)
                if (soltypenumber < len(args['soltype_list']) - 1):

                    terminal_print(
                        'Self-calibration cycle:',
                        selfcalcycle,
                        'Next solution-type cycle:',
                        soltypecycles_list[soltypenumber + 1][msnumber],
                    )
                    terminal_print('_______________________')
                    terminal_print(
                        'Remaining solution-type cycles:',
                        soltypecycles_list_array,
                        'Current solution-type index:',
                        soltypenumber,
                        'Number of solution-type cycles:',
                        len(soltypecycles_list_array),
                    )
                    terminal_print('Array soltypecycles_list ahead',
                          soltypecycles_list_array[soltypenumber + 1:len(soltypecycles_list_array[:, 0]), msnumber])
                    # if (selfcalcycle >= soltypecycles_list[soltypenumber+1][msnumber]): # this looks one soltype ahead...hmmm, not good
                    if selfcalcycle >= np.min(
                            soltypecycles_list_array[soltypenumber + 1:len(soltypecycles_list_array[:, 0]),
                            msnumber]):  # this looks all soltype ahead
                        pertubation[msnumber] = True
                    else:
                        pertubation[msnumber] = False
                else:
                    pertubation[msnumber] = False

                if ((skymodel is not None) or (skymodelpointsource is not None) or (
                        wscleanskymodel is not None) or (args['skymodelsetjy'])):
                    parmdb = 'h5_solutions/' + soltype + str(soltypenumber) + '_skyselfcalcycle' + str(selfcalcycle).zfill(
                        3) + '_' + os.path.basename(ms) + '.h5'
                else:
                    parmdb = 'h5_solutions/' + soltype + str(soltypenumber) + '_selfcalcycle' + str(selfcalcycle).zfill(
                        3) + '_' + os.path.basename(ms) + '.h5'

                # set create_modeldata to False it was already prediceted before
                create_modeldata = True
                if (soltypenumber >= 1) or (selfcalcycle > 0 and not args['keepusingstartingskymodel']): 
                    create_modeldata = False

                if soltype == 'polalign':
                    polalign_jobs.append((msnumber, ms, parmdb, solint_list[soltypenumber][msnumber],
                                          nchan_list[soltypenumber][msnumber], list(parmdbmergelist[msnumber])))
                else:
                    runDPPPbase(ms, solint_list[soltypenumber][msnumber], nchan_list[soltypenumber][msnumber], parmdb,
                                soltype,
                                uvmin=solve_uvmin(ms, soltypenumber),
                                SMconstraint=smoothnessconstraint_list[soltypenumber][msnumber],
                                SMconstraintreffreq=smoothnessreffrequency_list[soltypenumber][msnumber],
                                SMconstraintspectralexponent=smoothnessspectralexponent_list[soltypenumber][msnumber],
                                SMconstraintrefdistance=smoothnessrefdistance_list[soltypenumber][msnumber],
                                antennaconstraint=antennaconstraint_list[soltypenumber][msnumber],
                                resetsols=resetsols_list[soltypenumber][msnumber],
                                resetdir=resetdir_list[soltypenumber][msnumber],
                                restoreflags=args['restoreflags'], flagging=args['doflagging'], skymodel=skymodel,
                                flagslowphases=args['doflagslowphases'], flagslowamprms=args['flagslowamprms'],
                                flagslowphaserms=args['flagslowphaserms'],
                                predictskywithbeam=predictskywithbeam, BLsmooth=BLsmooth_list[soltypenumber][msnumber],
                                skymodelsource=skymodelsource,
                                skymodelpointsource=skymodelpointsource, wscleanskymodel=wscleanskymodel,
                                iontimefactor=args['iontimefactor'], ionfreqfactor=args['ionfreqfactor'], blscalefactor=args['blscalefactor'], 
                                dejumpFR=args['dejumpFR'], uvminscalarphasediff=args['uvminscalarphasediff'],
                                create_modeldata=create_modeldata,
                                selfcalcycle=selfcalcycle, dysco=args['dysco'], blsmooth_chunking_size=args['blsmooth_chunking_size'],
                                soltypenumber=soltypenumber, ampresetvalfactor=args['ampresetvalfactor'],
                                flag_ampresetvalfactor=args['flag_ampresetvalfactor'],
                                clipsolutions=args['clipsolutions'], clipsolhigh=args['clipsolhigh'],
                                clipsollow=args['clipsollow'], uvmax=solve_uvmax(soltypenumber), modeldatacolumns=modeldatacolumns,
                                preapplyH5_dde=parmdbmergelist[msnumber], dde_skymodel=dde_skymodel,
                                DDE_predict=DDE_predict, ncpu_max=args['ncpu_max_DP3solve'], soltype_list=args['soltype_list'],
                                DP3_dual_single=args['single_dual_speedup'], soltypelist_includedir=soltypelist_includedir[soltypenumber][msnumber],
                                normamps=normamps, modelstoragemanager=args['modelstoragemanager'], skymodelsetjy=skymodelsetjy,
                                solve_msinnchan=solve_msinnchan_list[soltypenumber][msnumber],
                                solve_msinstartchan=solve_msinstartchan_list[soltypenumber][msnumber],
                                antenna_averaging_factors=antenna_averaging_factors_list[soltypenumber][msnumber],
                                antenna_smoothness_factors=antenna_smoothness_factors_list[soltypenumber][msnumber], 
                                auto_flag_antennas=args['auto_flag_antennas'])
                if soltype in ['scalarphasediff', 'scalarphasediffFR', 'treemfphasediff'] \
                        and not args['phasediff_only'] and is_linear_ms(ms):
                    # linear data: apply (and merge) the RR-LL phase difference as a linear full-Jones matrix
                    parmdb = phasediffh5_to_linear(parmdb)
                parmdbmslist.append(parmdb)
                parmdbmergelist[msnumber].append(parmdb)  # for h5_merge
                _refresh_html_overview()  # show the new solution plot

        if soltype == 'polalign' and len(polalign_jobs) > 0:
            polalign_solve(polalign_jobs, selfcalcycle, soltypenumber, soltypecycles_list)

        # NORMALIZE amplitudes
        if normamps and (soltype in ['complexgain', 'scalarcomplexgain', 'rotation+diagonal',
                                     'rotation+diagonalamplitude', 'rotation+scalar',
                                     'rotation+scalaramplitude', 'amplitudeonly', 'scalaramplitude',
                                     'faradayrotation+diagonal', 'faradayrotation+diagonalamplitude',
                                     'faradayrotation+scalar', 'faradayrotation+scalaramplitude']) and len(
            parmdbmslist) > 0:
            terminal_print('Doing global amplitude-type normalization')

            # [soltypenumber][msnumber] msnumber=0 is ok because we  do all ms at once
            if normamps_list[soltypenumber][0] == 'normamps':  #
                terminal_print('Performing global amplitude normalization')
                normamplitudes(parmdbmslist,
                               norm_per_ms=normamps_per_ms)  # list of h5 for different ms, all same soltype

            if normamps_list[soltypenumber][0] == 'normamps_per_ant':
                terminal_print('Performing global amplitude normalization per antenna')
                normamplitudes_withmatrix(parmdbmslist)

            if normamps_list[soltypenumber][0] == 'normslope':
                terminal_print('Performing global slope normalization')
                normslope_withmatrix(parmdbmslist)

            if normamps_list[soltypenumber][0] == 'normslope+normamps':
                terminal_print('Performing global slope normalization')
                normslope_withmatrix(parmdbmslist)  # first do the slope
                normamplitudes(parmdbmslist, norm_per_ms=normamps_per_ms)

            if normamps_list[soltypenumber][0] == 'normslope+normamps_per_ant':
                terminal_print('Performing global slope normalization')
                normslope_withmatrix(parmdbmslist)  # first do the slope
                normamplitudes_withmatrix(parmdbmslist)

        if args['phasediff_only']:
            continue

        # APPLYCAL or PRE-APPLYCAL or CORRUPT
        count = 0
        for msnumber, ms in enumerate(mslist):
            if selfcalcycle >= soltypecycles_list[soltypenumber][msnumber]:  # Check cycle condition
                terminal_print(
                    'Pertubation[msnumber]:',
                    pertubation[msnumber],
                    'Parmdbmslist[count]:',
                    parmdbmslist[count],
                    'Measurement Set index:',
                    msnumber,
                    'Perturbation count:',
                    count,
                )

                if pertubation[msnumber]:  # Indicates another solve follows after this
                    if soltypenumber == 0:
                        if len(modeldatacolumns) > 1:
                            if DDE_predict == 'WSCLEAN':
                                corrupt_modelcolumns(ms, parmdbmslist[count], modeldatacolumns, modelstoragemanager=args['modelstoragemanager'])  # For DDE
                        else:
                            corrupt_modelcolumns(ms, parmdbmslist[count], ['MODEL_DATA'], modelstoragemanager=args['modelstoragemanager'])  # Saves disk space
                    else:
                        if len(modeldatacolumns) > 1:
                            if DDE_predict == 'WSCLEAN':
                                corrupt_modelcolumns(ms, parmdbmslist[count], modeldatacolumns, modelstoragemanager=args['modelstoragemanager'])  # For DDE
                        else:
                            corrupt_modelcolumns(ms, parmdbmslist[count], ['MODEL_DATA'], modelstoragemanager=args['modelstoragemanager'])  # Saves disk space
                else:  # This is the last solve; no other perturbation
                    if args['flag_noisy_solutions'] and not args['DDE'] and len(modeldatacolumns) <= 1:
                        # solutions with a smoothness constraint are not independent and cannot be tested
                        solved = [k for k in range(len(args['soltype_list'])) if selfcalcycle >= soltypecycles_list[k][msnumber]]
                        free = [parmdb for k, parmdb in zip(solved, parmdbmergelist[msnumber])
                                if float(smoothnessconstraint_list[k][msnumber] or 0.) == 0.]
                        if free and selfcalcycle >= args['flag_noisy_solutions_start']:
                            flag_noisy_solutions(free, plotdir='solution_plots_' + os.path.basename(ms))
                        elif free:  # the model is still poor
                            flag_dead_antennas(free[0], plotdir='solution_plots_' + os.path.basename(ms))
                    # Reverse solution tables ([::-1]) to switch from corrupt to correct; essential as fulljones and diagonal solutions do not commute
                    applycal(ms, parmdbmergelist[msnumber][::-1], msincol='DATA', msoutcol='CORRECTED_DATA',
                             dysco=args['dysco'], modeldatacolumns=modeldatacolumns)  # Saves disk space

                count += 1  # Extra counter because parmdbmslist can be shorter than mslist as soltypecycles_list goes per ms

    if args['phasediff_only']:
        return []

    wsclean_h5list = []

    for msnumber, ms in enumerate(mslist):
        if ((skymodel is not None) or (skymodelpointsource is not None) or (
                wscleanskymodel is not None) or (args['skymodelsetjy'])):
            parmdbmergename = 'h5_solutions/merged_skyselfcalcycle' + str(selfcalcycle).zfill(3) + '_' + os.path.basename(
                ms) + '.h5'
            parmdbmergename_pc = 'h5_solutions/merged_skyselfcalcycle' + str(selfcalcycle).zfill(
                3) + '_linearfulljones_' + os.path.basename(ms) + '.h5'
        else:
            parmdbmergename = 'h5_solutions/merged_selfcalcycle' + str(selfcalcycle).zfill(3) + '_' + os.path.basename(ms) + '.h5'
            parmdbmergename_pc = 'h5_solutions/merged_selfcalcycle' + str(selfcalcycle).zfill(
                3) + '_linearfulljones_' + os.path.basename(ms) + '.h5'
        if os.path.isfile(parmdbmergename):
            Path(parmdbmergename).unlink(missing_ok=True)
        if os.path.isfile(parmdbmergename_pc):
            Path(parmdbmergename_pc).unlink(missing_ok=True)
        wsclean_h5list.append(parmdbmergename)

        # add extra from preapplyH5_list
        if args['preapplyH5_list'][0] is not None:
            preapplyh5parm = time_match_mstoH5(args['preapplyH5_list'], ms)
            # replace the source direction coordinates so that the merge goes correctly
            copy_over_source_direction_h5(parmdbmergelist[msnumber][0], preapplyh5parm)
            parmdbmergelist[msnumber].append(preapplyh5parm)

        if is_scalar_array_for_wsclean(parmdbmergelist[msnumber]):
            single_pol_merge = True
        else:
            single_pol_merge = False
        # the solutions have the basis of the data (phase-difference solutions on linear data are
        # converted to linear above); it also names XX, YY solutions of circular data, such as a
        # --preapplyH5-list file of a solver that always writes XX, YY, as circular
        merge_basis = ms_pol_basis(ms)

        # reset h5parm structure
        if not merge_all_in_one:  # only for a DDE solve
            parmdbmergelist[msnumber] = fix_h5(parmdbmergelist[msnumber])

        terminal_print(
            'Merged ParmDB:',
            parmdbmergename,
            'Parmdbmergelist[msnumber]:',
            parmdbmergelist[msnumber],
            'Measurement Set:',
            ms,
        )
        # --reduce-h5size: only the MS times and channels that DP3 applycal (nearest) needs to give every
        # slot and channel the solutions of the full MS grid (h5_merger compact_axes)
        merge_h5(h5_out=parmdbmergename, h5_tables=parmdbmergelist[msnumber][::-1], ms_files=ms,
                 convert_tec=True, merge_all_in_one=merge_all_in_one,
                 propagate_weights=True, single_pol=single_pol_merge, pol_basis=merge_basis,
                 compact_axes=args['reduce_h5size'])
        # merged solutions with polalign (solved in this cycle, or in a --preapplyH5-list file): marked,
        # so that pre-applying them marks the MS (POLALIGN_APPLIED) and --auto does not solve it again
        polalign_mark = None
        if 'polalign' in args['soltype_list'] and \
                selfcalcycle >= soltypecycles_list[args['soltype_list'].index('polalign')][msnumber]:
            polalign_mark = 'facetselfcal polalign, cycle ' + str(selfcalcycle) + ', ' + os.getcwd()
        else:
            polalign_mark = next((mark for mark in (h5_polalign(h5) for h5 in parmdbmergelist[msnumber])
                                  if mark is not None), None)
        if polalign_mark is not None:
            set_h5_polalign(parmdbmergename, polalign_mark)
        # add CS stations back for superstation (only LOFAR MSs are phased up)
        phasedup_ms = mslist_beforephaseup is not None and telescope_of(ms) == 'LOFAR'
        if phasedup_ms:
            terminal_print('mslist_beforephaseup: ' + mslist_beforephaseup[msnumber])
            if is_scalar_array_for_wsclean([parmdbmergename]):
                single_pol_merge = True
            else:
                single_pol_merge = False
            merge_h5(h5_out=parmdbmergename.replace("selfcalcycle",
                                                    "addCS_selfcalcycle"), h5_tables=parmdbmergename,
                     ms_files=mslist_beforephaseup[msnumber], convert_tec=True,
                     merge_all_in_one=merge_all_in_one, single_pol=single_pol_merge,
                     propagate_weights=True, add_cs=True, pol_basis=merge_basis,
                     compact_axes=args['reduce_h5size'])

        # make LINEAR solutions from CIRCULAR (never do a single_pol merge here!)
        if ('scalarphasediff' in args['soltype_list']) or ('scalarphasediffFR' in args['soltype_list']) \
                or ('treemfphasediff' in args['soltype_list']) or args['docircular']:
            if is_linear_ms(ms):  # phase difference solved on linear data: the merged solutions are already linear
                shutil.copy(parmdbmergename, parmdbmergename_pc)
            else:
                merge_h5(h5_out=parmdbmergename_pc, h5_tables=parmdbmergename, circ2lin=True,
                         propagate_weights=True)
            # add CS stations back for superstation
            if phasedup_ms:
                merge_h5(h5_out=parmdbmergename_pc.replace("selfcalcycle",
                                                           "addCS_selfcalcycle"),
                         h5_tables=parmdbmergename_pc,
                         ms_files=mslist_beforephaseup[msnumber], convert_tec=True,
                         merge_all_in_one=merge_all_in_one,
                         propagate_weights=True, add_cs=True,
                         compact_axes=args['reduce_h5size'])

        if False:
            # testing only to check if merged H5 file is correct and makes a good image
            applycal(ms, parmdbmergename, msincol='DATA', msoutcol='CORRECTED_DATA', dysco=args['dysco'])

        # plot merged solution file
        # print('single_pol_merge',single_pol_merge)
        # a single frequency channel (e.g. one-channel VLA data) or time slot needs a 2D plot, losoto's
        # time-frequency plot fails on a length-1 axis; with both of length 1 losoto cannot plot at all
        merged_onechannel = number_freqchan_h5(parmdbmergename) == 1
        merged_onetime = ntimesH5(parmdbmergename) == 1
        merged_outplotname = parmdbmergename.split('_' + os.path.basename(ms) + '.h5')[0]
        if merged_onechannel and merged_onetime:
            if not args["skip_solution_plotting"]:
                outfile = 'solution_plots_' + os.path.basename(ms) + '/' + os.path.basename(merged_outplotname) + '_nolosoto.png'
                try:
                    plot_single_solution(parmdbmergename, outfile,
                                         refant=findrefant_core(parmdbmergename, telescope=telescope_of(ms)))
                except Exception as e:  # a missing plot should not stop the calibration
                    logger.warning('Per-antenna solution plot failed for ' + parmdbmergename + ': ' + str(e))
        else:
            losotoparset = create_losoto_flag_apgridparset(ms, flagging=False,
                                                           medamp=get_median_amp(parmdbmergename),
                                                           outplotname=merged_outplotname,
                                                           refant=findrefant_core(parmdbmergename, telescope=telescope_of(ms)),
                                                           fulljones=fulljonesparmdb(parmdbmergename),
                                                           onepol=is_scalar_array_for_wsclean([parmdbmergename]),
                                                           onechannel=merged_onechannel, onetime=merged_onetime,
                                                           markersize=compute_markersize(parmdbmergename),
                                                           skip_solution_plotting=args["skip_solution_plotting"])
            run(losoto_command() + ' ' + parmdbmergename + ' ' + losotoparset)
        force_close(parmdbmergename)

        # lossless compression of the merged solutions and of the solve outputs merged into them,
        # after the merged-solution plot (losoto reads the uncompressed file quickly, also versions
        # without the fast soltab read, see submods/losoto_runner.py) and while the files are still
        # in the page cache (only files in h5_solutions/, not user input)
        if args['compress_h5']:
            h5_dir = os.path.abspath('h5_solutions') + os.sep
            h5_written = [parmdbmergename, parmdbmergename_pc,
                          parmdbmergename.replace('selfcalcycle', 'addCS_selfcalcycle'),
                          parmdbmergename_pc.replace('selfcalcycle', 'addCS_selfcalcycle')]
            h5_written += [h5 for h5 in parmdbmergelist[msnumber] if os.path.abspath(h5).startswith(h5_dir)]
            compress_h5parms(h5_written)
        _refresh_html_overview()  # show the merged solution plot

        ## --- start STACK code ---
        if args['stack']:
            # for each stacked MS (one per common time axis), apply the solutions to each direction MS
            for orig_ms in mss_timestacks[msnumber]:
                applycal(orig_ms, parmdbmergename, msincol='DATA', msoutcol='CORRECTED_DATA', dysco=args['dysco'])
        ## --- end STACK code ---

    if args['QualityBasedWeights'] and selfcalcycle >= args['QualityBasedWeights_start']:
        for ms in mslist:
            run('python3 NeReVar.py --filename=' + ms + \
                ' --dt=' + str(args['QualityBasedWeights_dtime']) + ' --dnu=' + str(args['QualityBasedWeights_dfreq']) + \
                ' --DiagDir=solution_plots_' + os.path.basename(ms) + '/NeReVar/ --basename=_selfcalcycle' + str(selfcalcycle).zfill(
                3) + ' --modelcol=MODEL_DATA')


    if len(modeldatacolumns) > 0:
        np.save('misc/wsclean_h5list' + str(selfcalcycle).zfill(3) + '.npy', wsclean_h5list)
        return wsclean_h5list
    else:
        return []


_dp3_version_cache = []


def dp3_version():
    """DP3 version as a tuple of ints, e.g. (6, 6, 0); (0,) when it cannot be determined."""
    if not _dp3_version_cache:
        version = (0,)
        try:
            out = subprocess.run(['DP3', '--version'], capture_output=True, text=True, timeout=60).stdout
            match = re.search(r'(\d+)\.(\d+)(?:\.(\d+))?', out)
            if match:
                version = tuple(int(g) for g in match.groups() if g is not None)
        except (OSError, subprocess.SubprocessError):
            pass
        _dp3_version_cache.append(version)
    return _dp3_version_cache[0]


_wsclean_version_cache = []


def wsclean_version():
    """WSClean version as a tuple of ints, e.g. (3, 8); (0,) when it cannot be determined."""
    if not _wsclean_version_cache:
        version = (0,)
        try:
            out = subprocess.run(['wsclean', '--version'], capture_output=True, text=True, timeout=60).stdout
            match = re.search(r'WSClean version (\d+)\.(\d+)(?:\.(\d+))?', out)
            if match:
                version = tuple(int(g) for g in match.groups() if g is not None)
        except (OSError, subprocess.SubprocessError):
            pass
        _wsclean_version_cache.append(version)
    return _wsclean_version_cache[0]


_closurechi2_done = set()  # (MS, cycle) pairs for which the closure chi^2 was already added to a solve


def closurechi2_step(ms, modelcolumns, selfcalcycle):
    """
    DP3 parset keys for a closure chi^2 step (submods/closurechi2.py) behind the DDECal step of a solve.

    DDECal passes the model it reads on to the next step with keepmodel=True (named ddecal.<column>), so the
    closure chi^2 needs no extra I/O. One in four time slots is used, in blocks of 1/64 of the band.

    Parameters
    ----------
    ms : str
        Measurement set of the solve.
    modelcolumns : list of str
        Model data columns of the solve (summed; several for a direction-dependent solve).
    selfcalcycle : int
        Self-calibration cycle, used in the output name.

    Returns
    -------
    str
        Parset keys to append to the DP3 command (the caller adds closurechi2 to the steps).
    """
    os.makedirs('closure_chi2', exist_ok=True)
    with table(ms + '/SPECTRAL_WINDOW', ack=False) as t:
        nchan = int(t.getcol('NUM_CHAN')[0])
    out = 'closure_chi2/closurechi2_selfcalcycle' + str(selfcalcycle).zfill(3) + '_' + os.path.basename(ms) + '.json'
    return ('ddecal.keepmodel=True closurechi2.type=PythonDPPP closurechi2.python.module=closurechi2 closurechi2.python.class=ClosureChi2 '
            "closurechi2.modelcolumns='[" + ','.join('ddecal.' + c for c in modelcolumns) + "]' "
            'closurechi2.every=4 closurechi2.solint=1 closurechi2.nchan=' + str(max(1, nchan // 64)) + ' closurechi2.output=' + out + ' '
            'closurechi2.label=' + str(selfcalcycle) + ' ')


def solve_imaging_weights_signature(mslist):
    """The imaging settings that set the imaging weights (--solve-imaging-weights), as a string."""
    keys = ['robust', 'uvminim', 'uvmaxim', 'tapergaussian', 'taperinnertukey', 'tapertukey',
            'imsize', 'pixelscale', 'channelsout', 'gapchanneldivision']
    settings = {key: args[key] for key in keys}
    settings['ms'] = sorted(os.path.basename(ms) for ms in mslist)
    return json.dumps(settings, sort_keys=True, default=str)


@_track_resource_phase("imaging")
def update_solve_imaging_weights(mslist, force=False):
    """
    Make the solve weights of --solve-imaging-weights: noise weights x imaging-weight factor.

    WSClean computes the imaging weights for all MSs together, with the weighting, uv range,
    tapers, image size and output channels of the imaging (the options of makeimage that set the
    weights; keep the two in sync), and stores the factor with -store-imaging-weights (only
    without reordering). They are recomputed only when one of these settings changed, unless
    ``force`` (the noise weights or flags changed).

    Parameters
    ----------
    mslist : list of str
        Measurement Sets of the run (imaged together).
    force : bool, optional
        Recompute even if the stored weighting is the same.
    """
    signature = solve_imaging_weights_signature(mslist)
    if not force and all(imaging_weights_signature(ms) == signature for ms in mslist):
        return
    name = 'solve_imaging_weights'
    robust = args['robust']
    cmd = 'wsclean -no-update-model-required -no-reorder -store-imaging-weights -niter 0 -pol i '
    if args['ncpu_max_WSClean'] is not None:
        cmd += '-j ' + str(args['ncpu_max_WSClean']) + ' '
    cmd += '-minuv-l ' + str(args['uvminim']) + ' '
    if args['uvmaxim'] is not None:
        cmd += '-maxuv-l ' + str(args['uvmaxim']) + ' '
    cmd += '-weight ' + ('briggs ' + str(robust) if type(robust) is not str else str(robust)) + ' '
    if args['tapergaussian'] is not None:
        cmd += '-taper-gaussian ' + str(args['tapergaussian']) + 'asec '
    if args['taperinnertukey'] is not None:
        cmd += '-taper-inner-tukey ' + str(args['taperinnertukey']) + ' '
    if args['tapertukey'] is not None and args['uvmaxim'] is not None:
        cmd += '-taper-tukey ' + str(args['tapertukey']) + ' '
    if args['channelsout'] > 1:
        cmd += '-join-channels -channels-out ' + str(args['channelsout']) + ' '
        if args['gapchanneldivision']:
            cmd += '-gap-channel-division '
    cmd += '-size ' + str(int(args['imsize'])) + ' ' + str(int(args['imsize'])) + ' '
    cmd += '-scale ' + str(args['pixelscale']) + 'arcsec -gridder wgridder -data-column DATA '
    cmd += '-name ' + name + ' ' + ' '.join(map(str, mslist))
    terminal_print('Imaging weights for the solves (--solve-imaging-weights): ', cmd)
    logger.info('Imaging weights for the solves (--solve-imaging-weights): ' + cmd)
    run(cmd)
    for fitsfile in glob.glob(name + '-*.fits'):
        Path(fitsfile).unlink(missing_ok=True)
    for ms in mslist:
        fraction = write_imaging_solve_weights(ms, signature)
        terminal_print('Solve weights ' + IMAGING_SOLVE_WEIGHT_COLUMN + ' written for ' + ms
                       + ' ({:.1f}% of the unflagged data with a non-zero imaging weight)'.format(100 * fraction))


@_track_resource_phase("solve")
def runDPPPbase(ms, solint, nchan, parmdb, soltype, uvmin=1.,
                SMconstraint=0.0, SMconstraintreffreq=0.0,
                SMconstraintspectralexponent=-1.0, SMconstraintrefdistance=0.0, antennaconstraint=None,
                resetsols=None, resetdir=None,
                resetdir_list=[None], restoreflags=False,
                maxiter=100, tolerance=1e-4, flagging=False, skymodel=None, flagslowphases=True,
                flagslowamprms=7.0, flagslowphaserms=7.0, incol='DATA',
                predictskywithbeam=False, BLsmooth=False, skymodelsource=None,
                skymodelpointsource=None, wscleanskymodel=None, iontimefactor=0.01, ionfreqfactor=1.0,
                blscalefactor=1.0, dejumpFR=False, uvminscalarphasediff=0, selfcalcycle=0, dysco=True,
                blsmooth_chunking_size=8, soltypenumber=0, create_modeldata=True,
                clipsolutions=False, clipsolhigh=1.5, clipsollow=0.667,
                ampresetvalfactor=10., flag_ampresetvalfactor=False, uvmax=None,
                modeldatacolumns=[], solveralgorithm='directioniterative', solveralgorithm_dde='directioniterative',
                preapplyH5_dde=[],
                dde_skymodel=None, DDE_predict='WSCLEAN', beamproximitylimit=240.,
                ncpu_max=24, bdaaverager=False, DP3_dual_single=True, soltype_list=None, soltypelist_includedir=None,
                normamps=True, modelstoragemanager=None, pixelscale=None, imsize=None, skymodelsetjy=False,
                solve_msinnchan='all', solve_msinstartchan=0,
                antenna_averaging_factors=None, antenna_smoothness_factors=None, auto_flag_antennas=False, max_tec_delay_wraps=15):
    """
    Run the base DP3 calibration and solution-processing workflow.

    Parameters
    ----------
    ms : str
        Measurement Set path.
    solint : str or float
        Solution interval.
    nchan : int
        Number of solution channels.
    parmdb : str
        Parameter database path.
    soltype : str
        Calibration solution type.
    uvmin : float, optional
        Minimum baseline length used by the solve.
    SMconstraint : float, optional
        Spatial smoothness constraint strength.
    SMconstraintreffreq : float, optional
        Reference frequency for the smoothness constraint.
    SMconstraintspectralexponent : float, optional
        Spectral exponent for scaling the smoothness constraint.
    SMconstraintrefdistance : float, optional
        Reference distance for the smoothness constraint.
    antennaconstraint : str or None, optional
        Antenna subset or constraint passed to the solver.
    resetsols : str or None, optional
        Solution types to reset before solving.
    resetdir : str or None, optional
        Direction to reset before solving.
    resetdir_list : list, optional
        Per-direction reset selections.
    restoreflags : bool, optional
        Restore the saved flag column before solving.
    maxiter : int, optional
        Maximum solver iterations.
    tolerance : float, optional
        Solver convergence tolerance.
    flagging : bool, optional
        Run the configured solution-flagging steps.
    skymodel : str or None, optional
        Sky-model file used for prediction.
    flagslowphases : bool, optional
        Flag low signal-to-noise phase solutions.
    flagslowamprms : float, optional
        RMS threshold for flagging low-amplitude solutions.
    flagslowphaserms : float, optional
        RMS threshold for flagging low-phase solutions.
    incol : str, optional
        Input visibility column used by DP3.
    predictskywithbeam : bool, optional
        Include the beam model during sky prediction.
    BLsmooth : bool, optional
        Smooth visibilities across baselines before solving.
    skymodelsource : str or None, optional
        Source selection passed to sky-model prediction.
    skymodelpointsource : float or None, optional
        Flux density of a point-source model.
    wscleanskymodel : str or None, optional
        WSClean model-image basename used for prediction.
    iontimefactor : float, optional
        Time-smoothing factor for ionospheric solutions.
    ionfreqfactor : float, optional
        Frequency-smoothing factor for ionospheric solutions.
    blscalefactor : float, optional
        Baseline-smoothing scale factor.
    dejumpFR : bool, optional
        Remove phase jumps when fitting Faraday rotation.
    uvminscalarphasediff : float, optional
        Minimum baseline length for scalar phase-difference solving.
    selfcalcycle : int, optional
        Current self-calibration cycle number.
    dysco : bool, optional
        Use Dysco storage for generated Measurement Set columns.
    blsmooth_chunking_size : int, optional
        Number of baselines processed per smoothing chunk.
    soltypenumber : int, optional
        Index of the solution type being processed.
    create_modeldata : bool, optional
        Create model-data columns before solving.
    clipsolutions : bool, optional
        Clip solution values to the configured limits.
    clipsolhigh : float, optional
        Upper solution clipping threshold.
    clipsollow : float, optional
        Lower solution clipping threshold.
    ampresetvalfactor : float, optional
        Amplitude factor used when resetting solutions.
    flag_ampresetvalfactor : bool, optional
        Flag amplitudes outside the reset-factor limits.
    uvmax : float or None, optional
        Maximum baseline length used by the solve.
    modeldatacolumns : list of str, optional
        Model-data columns to use for direction-dependent solving.
    solveralgorithm : str, optional
        Solver algorithm for direction-independent calibration.
    solveralgorithm_dde : str, optional
        Solver algorithm for direction-dependent calibration.
    preapplyH5_dde : list of str, optional
        H5Parm solutions to apply before the direction-dependent solve.
    dde_skymodel : str or None, optional
        Grouped sky model for direction-dependent prediction.
    DDE_predict : str, optional
        Prediction backend for direction-dependent calibration.
    beamproximitylimit : float, optional
        Beam-proximity limit passed to DP3 prediction.
    ncpu_max : int, optional
        Maximum number of CPU threads for DP3.
    bdaaverager : bool, optional
        Use baseline-dependent averaging.
    DP3_dual_single : bool, optional
        Use the DP3 dual/single-polarization solve path.
    soltype_list : list of str or None, optional
        Configured calibration solution types.
    soltypelist_includedir : list or None, optional
        Per-direction solution-type selection flags.
    normamps : bool, optional
        Normalize solution amplitudes.
    modelstoragemanager : str or None, optional
        Storage manager for model-data columns.
    pixelscale : float or None, optional
        Image pixel size in arcseconds for model prediction.
    imsize : int or None, optional
        Image size in pixels for model prediction.
    skymodelsetjy : bool, optional
        Use CASA setjy when creating the model data.
    solve_msinnchan : int or str, optional
        Number of input channels to include in the solve.
    solve_msinstartchan : int, optional
        First input channel included in the solve.
    antenna_averaging_factors : list or None, optional
        Per-antenna averaging factors.
    antenna_smoothness_factors : list or None, optional
        Per-antenna smoothness factors.
    auto_flag_antennas : bool, optional
        Automatically flag antennas with poor solutions.
    max_tec_delay_wraps : int, optional
        Maximum number of TEC/delay phase wraps accepted by the solver.

    Returns
    -------
    None
        Calibration solutions and associated products are written to disk.
    """
    soltypein = soltype  # save the input soltype is as soltype could be modified (for example by scalarphasediff)

    modeldata = 'MODEL_DATA'  # the default, update if needed for scalarphasediff and phmin solves
    if BLsmooth:
        # Open the measurement set and check column names
        with table(ms, ack=False) as t:
            colnames = t.colnames()

        # If 'SMOOTHED_DATA' column doesn't exist, run the BLsmooth command
        if 'SMOOTHED_DATA' not in colnames:
            blsmooth_command = (
                f"python {submodpath}/BLsmooth.py -n 8 -c {blsmooth_chunking_size} -i {incol} "
                f"-o SMOOTHED_DATA -f {iontimefactor} -s {blscalefactor} "
                f"-u {ionfreqfactor} {ms}"
            )
            terminal_print()
            run(blsmooth_command)

        incol = 'SMOOTHED_DATA'

    if skymodelsetjy and create_modeldata and len(modeldatacolumns) == 0:
        if args['setjy_method'] == 'casa':
            setjy_casa(ms)
        else:
            setjy_dp3(ms, modelstoragemanager=modelstoragemanager)
    
     
    if skymodel is not None and create_modeldata and len(modeldatacolumns) == 0:
        predictsky(ms, skymodel, modeldata='MODEL_DATA', predictskywithbeam=predictskywithbeam, sources=skymodelsource, modelstoragemanager=modelstoragemanager)

    # if wscleanskymodel is not None and soltypein != 'scalarphasediff' and soltypein != 'scalarphasediffFR' and create_modeldata:
    if wscleanskymodel is not None and create_modeldata and len(modeldatacolumns) == 0:
        makeimage([ms], wscleanskymodel, 1., 1., len(glob.glob(wscleanskymodel + '-????-model.fits')),
                  0, 0.0, onlypredict=True, idg=False)

    # if skymodelpointsource is not None and soltypein != 'scalarphasediff' and soltypein != 'scalarphasediffFR' and create_modeldata:
    if skymodelpointsource is not None and create_modeldata and len(modeldatacolumns) == 0:
        # create MODEL_DATA (no dysco!)
        set_constant_model_column(ms, 'MODEL_DATA', skymodelpointsource, modelstoragemanager=modelstoragemanager)


    pdiff_source_column = None  # treemfphasediff: the column RR conj(LL) is formed from
    if soltype in ['scalarphasediff', 'scalarphasediffFR', 'treemfphasediff']:
        # PM means point source model adjusted weights
        create_weight_spectrum(ms, 'WEIGHT_SPECTRUM_PM', updateweights_from_thiscolumn='MODEL_DATA',
                               updateweights=False)  # always do to re-initialize WEIGHT_SPECTRUM_PM (because stack.MS is re-created each selfcalcycle, also MODEL_DATA changes
        # for now use updateweights=False, seems to give better results for scalarphasediff type solves
        # updateweights means WEIGHT_SPECTRUM_PM is updated based on MODEL_DATA**2, however so far this does not seem to give better results
        # update July 2024, tested on LBA data with updateweights True and False, again difference is small

        # check if colnames are there each time because of stack.MS
        t = table(ms, ack=False)
        colnames = t.colnames()
        t.close()  # needs a close here because below were are writing columns potentially
        # treemfphasediff forms RR conj(LL) from incol itself and reads no model, so it needs neither
        # column (except with solve_msinnchan, whose temporary MS carries only the phase-difference column)
        need_pdiff_columns = soltype != 'treemfphasediff' or solve_msinnchan != 'all'
        if 'DATA_CIRCULAR_PHASEDIFF' not in colnames and need_pdiff_columns:
            create_phasediff_column(ms, incol=incol, dysco=dysco)
        if 'MODEL_DATA_PDIFF' not in colnames and need_pdiff_columns:
            create_MODEL_DATA_PDIFF(ms, modelstoragemanager)  # make a point source
        soltype = 'phaseonly'  # do this type of solve, maybe scalarphase is fine? 'scalarphase' #
        pdiff_source_column = incol
        incol = 'DATA_CIRCULAR_PHASEDIFF'
        modeldata = 'MODEL_DATA_PDIFF'

    if soltype in ['phaseonly_phmin', 'rotation_phmin', 'tec_phmin', 'tecandphase_phmin', 'scalarphase_phmin']:
        create_phase_column(ms, incol=incol, outcol='DATA_PHASEONLY', dysco=dysco)
        create_phase_column(ms, incol='MODEL_DATA', outcol='MODEL_DATA_PHASEONLY', dysco=False)
        soltype = soltype.split('_phmin')[0]
        incol = 'DATA_PHASEONLY'
        modeldata = 'MODEL_DATA_PHASEONLY'

    if soltype in ['phaseonly', 'complexgain', 'fulljones', 'rotation+diagonal', 'amplitudeonly', \
                   'rotation+diagonalamplitude', 'rotation+diagonalphase', \
                   'faradayrotation+diagonal', 'faradayrotation+diagonalphase', \
                   'faradayrotation+diagonalamplitude', 'leakage', 'leakageamplitude']:  # for 1D plotting
        onepol = False
    if soltype in ['scalarphase', 'tecandphase', 'tec', 'scalaramplitude',
                   'scalarcomplexgain', 'rotation', 'rotation+scalar',
                   'rotation+scalarphase', 'rotation+scalaramplitude',
                   'faradayrotation', 'faradayrotation+scalar',
                   'faradayrotation+scalaramplitude', 'faradayrotation+scalarphase',
                   'tec+phase', 'tec+delay', 'tec+phase+delay', 'treemf', 'delay']:
        onepol = True

    if restoreflags:
        cmdtaql = "'update " + ms + " set FLAG=FLAG_BACKUP'"
        terminal_print("Restore flagging column: " + "taql " + cmdtaql)
        run("taql " + cmdtaql, taql=True)

    t = table(ms + '::SPECTRAL_WINDOW', ack=False)
    freq = np.median(t.getcol('CHAN_FREQ')[0])
    t.close()

    t = table(ms + '::ANTENNA', ack=False)
    antennasms = t.getcol('NAME')
    t.close()

    t = table(ms, readonly=True, ack=False)
    ms_ntimes = len(np.unique(t.getcol('TIME')))
    t.close()

    telescope = telescope_of(ms)  # per MS: a run can combine MSs from different telescopes
    if telescope == 'LOFAR':
        if freq > 100e6:
            HBAorLBA = 'HBA'
        else:
            HBAorLBA = 'LBA'
        terminal_print('This is', HBAorLBA, 'data')
    else:
        HBAorLBA = 'other'
    terminal_print('Measurement set', os.path.basename(ms.rstrip('/')), 'contains antennas:', antennasms)

    def antennagroup_available(ctype, option):
        """True if antenna group ctype exists for the telescope of this MS, otherwise warn.

        A run can combine telescopes, and an antenna group of one telescope (e.g. the LOFAR
        'alldutch') is then skipped for the MSs of the other telescopes."""
        if ctype in available_antennaconstraints(telescope):
            return True
        msg = (f"{option} '{ctype}' is not defined for {telescope}, so it is not used for "
               + os.path.basename(ms.rstrip('/')))
        terminal_print(msg)
        logger.warning(msg)
        return False

    def antenna_factor_group(name, option):
        """Antennas of one group of --antenna-averaging-factors-list or --antenna-smoothness-factors-list.

        A group is an antenna group (see antennagroup_available) or the name of one antenna of this MS.
        Returns None when the group is not used for this MS."""
        if name in antennasms:
            return [name]
        if not antennagroup_available(name, option):
            return None
        return antennaconstraintstr(name, antennasms, HBAorLBA, telescope=telescope, useforresetsols=True)

    if antennaconstraint is not None and not antennagroup_available(antennaconstraint, 'antennaconstraint'):
        antennaconstraint = None
    if resetsols is not None and not antennagroup_available(resetsols, 'resetsols'):
        resetsols = None

    # determine if phases needs to be included, important if slowgains do not contain phase solutions
    includesphase = True
    if soltype == 'scalaramplitude' or soltype == 'amplitudeonly' or soltype == 'leakageamplitude' \
            or soltype == 'rotation+diagonalphase' or soltype == 'rotation+scalarphase' \
            or soltype == 'faradayrotation+diagonalphase' or soltype == 'faradayrotation+scalarphase':
        includesphase = False

    # figure out which weight_spectrum column to use
    if soltypein in ['scalarphasediff', 'scalarphasediffFR', 'treemfphasediff']:
        weight_spectrum = 'WEIGHT_SPECTRUM_PM'
    else:
        # --solve-imaging-weights, else check for WEIGHT_SPECTRUM_SOLVE from DR2 products
        t = table(ms, ack=False)
        if args['solve_imaging_weights'] and IMAGING_SOLVE_WEIGHT_COLUMN in t.colnames():
            weight_spectrum = IMAGING_SOLVE_WEIGHT_COLUMN
        elif 'WEIGHT_SPECTRUM_SOLVE' in t.colnames():
            weight_spectrum = 'WEIGHT_SPECTRUM_SOLVE'
        else:
            weight_spectrum = 'WEIGHT_SPECTRUM'
        t.close()
        if args['solve_imaging_weights'] and weight_spectrum != IMAGING_SOLVE_WEIGHT_COLUMN:
            terminal_print('--solve-imaging-weights: no ' + IMAGING_SOLVE_WEIGHT_COLUMN + ' in ' + ms
                           + ', solving with ' + weight_spectrum)

        # check for previous old parmdb and remove them
    if os.path.isfile(parmdb):
        terminal_print('H5 file exists  ', parmdb)
        Path(parmdb).unlink(missing_ok=True)

    cmd = 'DP3 numthreads=' + str(np.min([allocated_cpu_count(), ncpu_max])) + \
          ' msin=' + ms + ' msout=. '
    
    if solve_msinnchan != 'all':
        SMconstraint = 0.0  # set SMconstraint to 0 so that DP3 does not solve for frequency dependence
        nchan = 0  # set nchan to 0 so that DP3 does not solve for frequency dependence

    if soltype == 'rotation+diagonal':
        cmd += 'ddecal.rotationdiagonalmode=diagonal '
    if soltype == 'rotation+diagonalamplitude':
        cmd += 'ddecal.rotationdiagonalmode=diagonalamplitude '
    if soltype == 'rotation+diagonalphase':
        cmd += 'ddecal.rotationdiagonalmode=diagonalphase '
    if soltype == 'rotation+scalar':  # =scalarcomplexgain
        cmd += 'ddecal.rotationdiagonalmode=scalar '
    if soltype == 'rotation+scalaramplitude':
        cmd += 'ddecal.rotationdiagonalmode=scalaramplitude '
    if soltype == 'rotation+scalarphase':
        cmd += 'ddecal.rotationdiagonalmode=scalarphase '

    if soltype == 'faradayrotation+diagonal':
        cmd += 'ddecal.faradaydiagonalmode=diagonal '
    if soltype == 'faradayrotation+diagonalamplitude':
        cmd += 'ddecal.faradaydiagonalmode=diagonalamplitude '
    if soltype == 'faradayrotation+diagonalphase':
        cmd += 'ddecal.faradaydiagonalmode=diagonalphase '
    if soltype == 'faradayrotation+scalar':
        cmd += 'ddecal.faradaydiagonalmode=scalar '
    if soltype == 'faradayrotation+scalaramplitude':
        cmd += 'ddecal.faradaydiagonalmode=scalaramplitude '
    if soltype == 'faradayrotation+scalarphase':
        cmd += 'ddecal.faradaydiagonalmode=scalarphase '


    # deal with the special cases because DP3 only knows soltype rotation+diagonal (it uses rotationdiagonalmode)
    if soltype in ['rotation+diagonalamplitude', 'rotation+diagonalphase', \
                   'rotation+scalar', 'rotation+scalaramplitude', 'rotation+scalarphase']:
        cmd += 'ddecal.mode=rotation+diagonal '
        # cmd += 'ddecal.rotationreference=True '
    elif soltype in ['faradayrotation+diagonalamplitude', 'faradayrotation+diagonalphase', \
                   'faradayrotation+scalar', 'faradayrotation+scalaramplitude', 'faradayrotation+scalarphase']:
        cmd += 'ddecal.mode=faradayrotation '  # 
    elif soltype == 'treemf':  # solved by DP3_Python_treeMF, see the command swap before run(cmd)
        cmd += 'ddecal.mode=tec+phase+delay '
    else:
        cmd += 'ddecal.mode=' + soltype + ' '

    # note there are two things to check before we can use ddecal.datause=single/dual
    # 1 current solve needs to be of the correct type
    # 2 previous solves should not violate the assumptions of the current single/dual solve
    # treemfphasediff forms RR conj(LL) from the data column: on linear data that needs all four
    # correlations (DP3 default datause=full), on circular data RR and LL (dual) are enough
    # (with solve_msinnchan it reads DATA_CIRCULAR_PHASEDIFF, which holds the phasor in XX and YY)
    pdiff_needs_full = soltypein == 'treemfphasediff' and solve_msinnchan == 'all' and is_linear_ms(ms)
    # a treemf solve with --treemf-fr writes a rotation (linear data) or different RR and LL
    # phases (circular data): later solves must not reduce the data to dual or single
    treemf_fr_before = (soltype_list is not None
                        and any(treemf_fr_of(dict(args, soltype_list=soltype_list), i) != 'none'
                                for i in range(soltypenumber)))
    if soltype_list is not None:
        terminal_print(f"soltype_list slice: {soltype_list[0:soltypenumber]}")
        terminal_print('Solution type:', soltype, 'Solution type list:', soltype_list)
        if DP3_dual_single:
            if soltype in ['complexgain', 'amplitudeonly', 'phaseonly'] and not pdiff_needs_full \
                    and 'fulljones' not in soltype_list[0:soltypenumber] \
                    and 'leakage' not in soltype_list[0:soltypenumber] \
                    and 'leakageamplitude' not in soltype_list[0:soltypenumber] \
                    and 'rotation' not in soltype_list[0:soltypenumber] \
                    and 'rotation+diagonalphase' not in soltype_list[0:soltypenumber] \
                    and 'rotation+diagonalamplitude' not in soltype_list[0:soltypenumber] \
                    and 'rotation+scalar' not in soltype_list[0:soltypenumber] \
                    and 'rotation+scalaramplitude' not in soltype_list[0:soltypenumber] \
                    and 'rotation+scalarphase' not in soltype_list[0:soltypenumber] \
                    and 'rotation+diagonal' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+diagonalphase' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+diagonalamplitude' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+scalar' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+scalaramplitude' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+scalarphase' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+diagonal' not in soltype_list[0:soltypenumber] \
                    and not treemf_fr_before:
                cmd += 'ddecal.datause=dual '
            if soltype in ['scalarcomplexgain', 'scalaramplitude', \
                           'tec', 'tecandphase', 'scalarphase','tec+phase', \
                           'tec+delay', 'tec+phase+delay', 'treemf', 'delay'] \
                    and 'fulljones' not in soltype_list[0:soltypenumber] \
                    and 'leakage' not in soltype_list[0:soltypenumber] \
                    and 'leakageamplitude' not in soltype_list[0:soltypenumber] \
                    and 'rotation' not in soltype_list[0:soltypenumber] \
                    and 'rotation+diagonalphase' not in soltype_list[0:soltypenumber] \
                    and 'rotation+diagonalamplitude' not in soltype_list[0:soltypenumber] \
                    and 'rotation+scalar' not in soltype_list[0:soltypenumber] \
                    and 'rotation+scalaramplitude' not in soltype_list[0:soltypenumber] \
                    and 'rotation+scalarphase' not in soltype_list[0:soltypenumber] \
                    and 'rotation+diagonal' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+diagonalphase' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+diagonalamplitude' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+scalar' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+scalaramplitude' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+scalarphase' not in soltype_list[0:soltypenumber] \
                    and 'faradayrotation+diagonal' not in soltype_list[0:soltypenumber] \
                    and 'complexgain' not in soltype_list[0:soltypenumber] \
                    and 'amplitudeonly' not in soltype_list[0:soltypenumber] \
                    and 'phaseonly' not in soltype_list[0:soltypenumber] \
                    and not treemf_fr_before:
                    cmd += 'ddecal.datause=single '

    cmd += 'msin.weightcolumn=' + weight_spectrum + ' '
    if bdaaverager and pixelscale is not None and imsize is not None:
        cmd += 'steps=[bda,ddecal] ddecal.type=ddecal bda.type=bdaaverager '
    else:
        cmd += 'steps=[ddecal] ddecal.type=ddecal '
    if dysco:
        cmd += dp3_dysco_args(16)

    modeldatacolumns_solve = []  # empty, will be filled below if applicable
    dir_id_kept = []  # empty, will be filled below if applicable
    if len(modeldatacolumns) > 0:
        if DDE_predict == 'DP3' and soltypelist_includedir is not None:
            terminal_print('DDE_predict with soltypelist_includedir is not supported')
            raise Exception('DDE_predict with soltypelist_includedir is not supported')

        if soltypelist_includedir is not None:
            modeldatacolumns_solve, sourcedir_removed, dir_id_kept = updatemodelcols_includedir(modeldatacolumns,
                                                                                                soltypelist_includedir,
                                                                                                ms, modelstoragemanager=modelstoragemanager)

        if DDE_predict == 'DP3':
            cmd += 'ddecal.sourcedb=' + dde_skymodel + ' '
            if telescope == 'LOFAR':  # predict with array factor for LOFAR data
                cmd += 'ddecal.usebeammodel=True '
                cmd += 'ddecal.usechannelfreq=True ddecal.beammode=array_factor '
                cmd += 'ddecal.beamproximitylimit=' + str(beamproximitylimit) + ' '
        else:
            if len(modeldatacolumns_solve) > 0:  # >0 (and not > 1 because we can have 1 direction left)
                cmd += "ddecal.modeldatacolumns='[" + ','.join(map(str, modeldatacolumns_solve)) + "]' "
            else:
                cmd += "ddecal.modeldatacolumns='[" + ','.join(map(str, modeldatacolumns)) + "]' "
        if len(modeldatacolumns) > 1:  # so we are doing a dde solve
            cmd += 'ddecal.solveralgorithm=' + solveralgorithm_dde + ' '
        else:  # in case the list still has length 1
            cmd += 'ddecal.solveralgorithm=' + solveralgorithm + ' '
    else:
        cmd += "ddecal.modeldatacolumns='[" + modeldata + "]' "
        cmd += 'ddecal.solveralgorithm=' + solveralgorithm + ' '

    cmd += 'ddecal.maxiter=' + str(int(maxiter)) + ' ddecal.propagatesolutions=True '
    # important to avoid propagating very bad solutions which then screw all subsequent solutions
    cmd += 'ddecal.propagateconvergedonly=True '
    # Do list comprehension if solint is a list
    if antenna_averaging_factors is not None:
        max_aaf = max(int(x.split(':')[1]) for x in antenna_averaging_factors.split(','))
    if type(solint) != list:
        solint = [solint] # convert to list for easier handling below
    if type(solint) == list and len(solint) > 1:
        if len(dir_id_kept) > 0:
            terminal_print('Solution interval(s):', solint)
            terminal_print('Retained direction indices:', dir_id_kept)
            solint = [solint[i] for i in dir_id_kept]  # overwrite solint, selecting on the directions kept
        solints = [int(format_solint(x, ms)) for x in solint]
        solints = tweak_solints(solints, ms_ntimes=ms_ntimes)
        lcm = math.lcm(*solints)
        if antenna_averaging_factors is not None: # also means max_aaf is defined
            if max_aaf > max([int(lcm / i) for i in solints]):     
                upscale_factor = int(np.ceil(max_aaf/max([int(lcm / i) for i in solints])))
                if lcm * upscale_factor < 4096: # avoid too large solints
                    lcm = lcm * upscale_factor
                    terminal_print('Updated divisors and lcm:', [int(lcm / i) for i in solints], lcm)
                else:     
                    terminal_print('max_aaf', max_aaf, 'is too large for the divisors (=solutions_per_direction)')
                    terminal_print('divisors', [int(lcm / i) for i in solints], 'lcm', lcm)
                    terminal_print('This is not allowed by DP3')
                    sys.exit(1)
        divisors = [int(lcm / i) for i in solints]
        cmd += 'ddecal.solint=' + str(lcm) + ' '
        cmd += 'ddecal.solutions_per_direction=' + "'" + str(divisors).replace(' ', '') + "' "
    else: # in this case we just have a single solint value
        solints =format_solint(solint[0], ms)  # create the integer str
        solints =[int(tweak_solints_single(int(solints), ms_ntimes))]
        lcm = math.lcm(*solints)
        if antenna_averaging_factors is not None: # also means max_aaf is defined
            terminal_print('max_aaf', max_aaf, 'udating lcm')
            lcm = lcm * max_aaf  # increase the lcm by the maximum antenna averaging factor
        divisors = [int(lcm / i) for i in solints] # divisors
        cmd += 'ddecal.solint=' + str(lcm) + ' '
        cmd += 'ddecal.solutions_per_direction=' + "'" + str(divisors).replace(' ', '') + "' "
    cmd += 'ddecal.nchan=' + format_nchan(nchan, ms) + ' '
    cmd += 'ddecal.h5parm=' + parmdb + ' '


    # format antenna_averaging_factors
    if antenna_averaging_factors is not None:
        antenna_averaging_factors_splitstr = antenna_averaging_factors.split(',')
        groupstr_all = []
        antenna_averaging_factors_new = [] 
        for antgroup in antenna_averaging_factors_splitstr:
            groupstr = antenna_factor_group(antgroup.split(':')[0], 'antenna_averaging_factors group')
            if groupstr is None:
                continue  # its antennas get factor 1 (complement below)
            groupstr_all = groupstr_all + groupstr
            antenna_averaging_factors_new.append('[' + ','.join(map(str, groupstr)) + ']:' + antgroup.split(':')[1])
                
        if len(groupstr_all) != len(set(groupstr_all)):
            terminal_print('There are duplicate antennas in antenna_averaging_factors, please check your input')
            raise Exception('There are duplicate antennas in antenna_averaging_factors, please check your input')
        groupstr_complement = list(set(groupstr_all) ^ set (antennasms))  # get the complement of the antenna group
        if len(groupstr_complement) > 0: 
            antenna_averaging_factors_new.append('[' + ','.join(map(str, groupstr_complement)) + ']:1')  # add the complement antennas with average factor 1
            
        cmd += 'ddecal.antenna_averaging_factors=' + '[' + ','.join(antenna_averaging_factors_new) + '] '

    if bdaaverager  and pixelscale is not None and imsize is not None:
        cmd += 'bda.frequencybase= ' + 'bda.minchannels=' + format_nchan(nchan, ms) + ' '
        cmd += 'bda.timebase= ' + 'bda.maxinterval=' + int(lcm / np.max(divisors)) + ' '
        

    # preapply H5 from previous pertubation for DDE solves with DP3
    if (len(modeldatacolumns) > 1) and (len(preapplyH5_dde) > 0):
        if DDE_predict == 'DP3':
            cmd += build_applycal_dde_cmd(preapplyH5_dde) + ' '
        else:
            cmd += 'msin.datacolumn=DATA '  # to prevent solving out of CORRECTED_PREAPPLY$N
    else:
        cmd += 'msin.datacolumn=' + incol + ' '

    # SET UVMIN
    if soltypein in ['scalarphasediff', 'scalarphasediffFR', 'treemfphasediff']:
        if uvminscalarphasediff is not None:
            cmd += 'ddecal.uvlambdamin=' + str(uvminscalarphasediff) + ' '
        else:
            if uvmin != 0:
                cmd += 'ddecal.uvlambdamin=' + str(uvmin) + ' '
    else:
        if uvmin != 0:
            cmd += 'ddecal.uvlambdamin=' + str(uvmin) + ' '
        if uvmax is not None:  # no need to see uvlambdamax for scalarphasediff solves since there we always solve against a point source
            cmd += 'ddecal.uvlambdamax=' + str(uvmax) + ' '

    if antennaconstraint is not None:
        cmd += 'ddecal.antennaconstraint=' + antennaconstraintstr(antennaconstraint, antennasms, HBAorLBA,
                                                                  telescope=telescope) + ' '

    # format antenna_smoothness_factors
    if antenna_smoothness_factors is not None:
        antenna_smoothness_factors_splitstr = antenna_smoothness_factors.split(',')
        groupstr_all = []
        smoothness_factors = []
        for antgroup in antenna_smoothness_factors_splitstr:
            smoothness_factors.append(antgroup.split(':')[1])
        terminal_print('smoothness_factors', smoothness_factors)
        smoothness_factors_float = list(map(float, smoothness_factors))
        antenna_smoothness_factors_new = [] 
        for antgroup in antenna_smoothness_factors_splitstr:
            groupstr = antenna_factor_group(antgroup.split(':')[0], 'antenna_smoothness_factors group')
            if groupstr is None:
                continue  # its antennas join the complement group below
            groupstr_all = groupstr_all + groupstr
            if np.max(smoothness_factors_float) <= 1.0:
                antenna_smoothness_factors_new.append('[' + ','.join(map(str, groupstr)) + ']:' + antgroup.split(':')[1])
            elif (np.max(smoothness_factors_float) > 1.0) and args["DDE"]:
                antenna_smoothness_factors_new.append('[' + ','.join(map(str, groupstr)) + ']:' + \
                                                      str(float(antgroup.split(':')[1])/np.max(smoothness_factors_float)))
            elif (np.max(smoothness_factors_float) > 1.0) and (not args["DDE"]):
                antenna_smoothness_factors_new.append('[' + ','.join(map(str, groupstr)) + ']:' + antgroup.split(':')[1])
                  
        if len(groupstr_all) != len(set(groupstr_all)):
            terminal_print('There are duplicate antennas in antenna_smoothness_factors, please check your input')
            raise Exception('There are duplicate antennas in antenna_smoothness_factors, please check your input')
        groupstr_complement = list(set(groupstr_all) ^ set (antennasms))  # get the complement of the antenna group
        if len(groupstr_complement) > 0: 
            if (np.max(smoothness_factors_float) <= 1.0):
                antenna_smoothness_factors_new.append('[' + ','.join(map(str, groupstr_complement)) + ']:1.0')  # add the complement antennas with factor 1.0
            elif (np.max(smoothness_factors_float) > 1.0) and args["DDE"]:
                antenna_smoothness_factors_new.append('[' + ','.join(map(str, groupstr_complement)) + ']:'
                                                      + str(1.0/np.max(smoothness_factors_float)))  # add the complement antennas with factor 1.0/maximum smooth
            elif (np.max(smoothness_factors_float) > 1.0) and (not args["DDE"]):
                antenna_smoothness_factors_new.append('[' + ','.join(map(str, groupstr_complement)) + ']:'
                                                      + str(np.max(smoothness_factors_float)))  # add the complement antennas with factor maximum smooth
            
        if args["DDE"] and (np.max(smoothness_factors_float) > 1.0): # handle the case where the smoothness factors are larger than 1.0
            if type(SMconstraint) == list:
                SMconstraint = [sf*np.max(smoothness_factors_float) for sf in SMconstraint]  # increase SMconstraint with the maximum smoothness factor
            else:
                SMconstraint = np.max(smoothness_factors_float) * SMconstraint  # increase SM

        cmd += 'ddecal.antenna_smoothness_factors=' + '[' + ','.join(antenna_smoothness_factors_new) + '] '


    if np.max(SMconstraint) > 0.0 and nchan != 0:
        if type(SMconstraint) == list:
            if len(dir_id_kept) > 0:
                terminal_print('Smoothness constraints:', SMconstraint)
                terminal_print('Retained direction indices:', dir_id_kept)
                SMconstraint = [SMconstraint[i] for i in dir_id_kept]  # overwrite SMconstraint, selecting on the directions kept
            max_smconstraint = float(np.max(SMconstraint))
            smoothness_dd_factors = [float(ddsf) / max_smconstraint for ddsf in SMconstraint]  
            cmd += 'ddecal.smoothness_dd_factors=' + "'" + str(smoothness_dd_factors).replace(' ', '') + "' "
        cmd += 'ddecal.smoothnessconstraint=' + str(np.max(SMconstraint) * 1e6) + ' '
        cmd += 'ddecal.smoothnessreffrequency=' + str(SMconstraintreffreq * 1e6) + ' '
        cmd += 'ddecal.smoothnessspectralexponent=' + str(SMconstraintspectralexponent) + ' '
        cmd += 'ddecal.smoothnessrefdistance=' + str(SMconstraintrefdistance * 1e3) + ' '  # input units in km

    if soltype in ['phaseonly', 'scalarphase', 'tecandphase', 'tec', 'rotation', 'tec+phase', \
                   'tec+delay', 'tec+phase+delay', 'treemf', 'delay', 'rotation+scalarphase', \
                   'rotation+diagonalphase', 'faradayrotation+scalarphase', \
                   'faradayrotation+diagonalphase', 'faradayrotation']:
        cmd += 'ddecal.tolerance=' + str(tolerance) + ' '
        if soltype in ['tecandphase', 'tec']:
            cmd += 'ddecal.approximatetec=True '
            cmd += 'ddecal.stepsize=0.2 '
            cmd += 'ddecal.maxapproxiter=45 '
            cmd += 'ddecal.approxtolerance=6e-3 '
        if soltype in ['tec+delay', 'tec+phase+delay']: 
            cmd += 'ddecal.max_tec_delay_wraps=' + str(max_tec_delay_wraps) + ' '
    if soltype in ['complexgain', 'scalarcomplexgain', 'scalaramplitude', 'amplitudeonly', \
                   'rotation+diagonal', 'fulljones', 'rotation+scalar', \
                   'rotation+diagonalamplitude', 'rotation+scalaramplitude', \
                   'faradayrotation+diagonal', 'faradayrotation+scalar', \
                   'faradayrotation+diagonalamplitude', 'faradayrotation+scalaramplitude', \
                   'leakage', 'leakageamplitude']:
        cmd += 'ddecal.tolerance=' + str(tolerance) + ' '  # for now the same as phase soltypes
    # cmd += 'ddecal.detectstalling=False '


    # DETERMINE IF WE CAN USE SOLUTIONS FROM PREVIOUS SELFCAL CYCLE
    if args['startfrominitialsolutions']:
        terminal_print('Checking if a solution file from a previous selfcalcycle is present...')
        # update_sourcedir_h5_dde() will cause issues? 
        initialsolutions_exist = False
        initialsolutions_directions_equal = False
        current_ndir = len(modeldatacolumns)
        if (len(modeldatacolumns_solve) > 0) and (len(modeldatacolumns) != len(modeldatacolumns_solve)):
            # means that we require parmdb + .backup 
            # number directions being solved for is different as soltypelist_includedir functionality is used    
            current_ndir = len(modeldatacolumns_solve)
            parmdbtmp = parmdb + '.backup'
        else:
            parmdbtmp = parmdb
            
        if selfcalcycle == 0:  # do deal with the "skyselfcalcycle if it exists"
            previous_parmdb = parmdbtmp.replace('selfcalcycle'+str(0).zfill(3),'skyselfcalcycle'+str(0).zfill(3))
            if os.path.isfile(previous_parmdb): initialsolutions_exist = True
                    
        else:
            previous_parmdb = parmdbtmp.replace('selfcalcycle'+str(selfcalcycle).zfill(3), 'selfcalcycle'+str(selfcalcycle-1).zfill(3))
            if os.path.isfile(previous_parmdb): initialsolutions_exist = True
                
        if initialsolutions_exist: # we autatically guarantee that the soltype is the same because we check for the parmdb name which contains the soltype in there 
        # check n_dir equals current number of dirctions to solve
            terminal_print('Found initial solution file:',previous_parmdb)
            with tables.open_file(previous_parmdb) as Hprev:
                for soltab in Hprev.root.sol000._v_groups.keys():
                    previous_ndir = len(Hprev.root.sol000._f_get_child(soltab).dir[:])
                terminal_print('Number of directions in ' + previous_parmdb + ':', 'Previous ndir:', previous_ndir)     
            if previous_ndir <= 1 and current_ndir <=1: #this is a DI solve
                initialsolutions_directions_equal = True
            else:
               if previous_ndir == current_ndir:
                   initialsolutions_directions_equal = True # this is a DD solve
                   # number of directions did not change from previous selfcalcycle     

        if initialsolutions_exist and initialsolutions_directions_equal: 
            # if we get here it means we can can use ddecal.initialsolutions
            cmd += 'ddecal.initialsolutions.h5parm=' + previous_parmdb + ' '
            if soltypein == 'fulljones' or soltypein == 'leakage' or soltypein == 'leakageamplitude': 
                # just for extra safety 
                # cmd += 'ddecal.initialsolutions.gaintype=fulljones ' 
                # for all soletypes DP3 should be able to figure it out in principle by itself 
                if soltypein == 'leakageamplitude':
                    cmd += 'initialsolutions.soltab=[amplitude000] '
                else:    
                    cmd += 'initialsolutions.soltab=[amplitude000,phase000] '
            # set ddecal.initialsolutions.soltab
            else:
                with tables.open_file(previous_parmdb) as Hprev:
                   soltabs = list(Hprev.root.sol000._v_groups.keys())
                   if 'error000' in soltabs: soltabs.remove('error000')
                   
                cmd += "ddecal.initialsolutions.soltab='[" + ','.join(map(str, soltabs)) + "]' "
    #print('^^^^^^^^^^^')
    #print('^^^^^^^^^^^')
    #print(soltypein)
    #if soltypein == 'tec+phase+delay':
    #    cmd += "ddecal.initialsolutions.h5parm=h5_solutions/scalarphase1_skyselfcalcycle000_J174713+653236_DI.concat.ms.avg.phaseup.h5 ddecal.initialsolutions.soltab='phase000' "

    # closure chi^2 of the model against the data, in the first solve of each cycle per MS: a convergence
    # measure the gains cannot change (not for solves against a point source, a modified model (phase-only,
    # phase slope) or a DP3-predicted sky model, behind a BDA averager, or when the solve uses only some of
    # the model directions, nor when the solve weights are not inverse noise variances, e.g. WEIGHT_SPECTRUM_SOLVE)
    if args['closure_chi2'] and (ms, selfcalcycle) not in _closurechi2_done and soltype != 'treemf' \
            and weight_spectrum == 'WEIGHT_SPECTRUM' \
            and soltypein not in ['scalarphasediff', 'scalarphasediffFR', 'treemfphasediff'] \
            and 'steps=[ddecal] ' in cmd \
            and (len(modeldatacolumns) > 0 or modeldata == 'MODEL_DATA') \
            and not (len(modeldatacolumns) > 0 and DDE_predict == 'DP3') \
            and not (len(modeldatacolumns_solve) > 0 and len(modeldatacolumns_solve) != len(modeldatacolumns)) \
            and dp3_version() >= (6, 6):
        _closurechi2_done.add((ms, selfcalcycle))
        cmd = cmd.replace('steps=[ddecal] ', 'steps=[ddecal,closurechi2] ', 1)
        cmd += closurechi2_step(ms, modeldatacolumns if len(modeldatacolumns) > 0 else [modeldata], selfcalcycle)

    ms_tmp = None # set to None so that we can check if it is created later
    if solve_msinnchan != 'all':
        # if we are solving for aa select channel range, we need to create a temporary MS with the average function
        
        # create a list of the same columns as in the original MS 
        columns_to_create = []
        if incol != 'DATA':
            columns_to_create.append(incol)
        if len(modeldatacolumns) == 0:
            columns_to_create.append(modeldata)    
        else:
            if len(modeldatacolumns_solve) > 0:
                for mdc in modeldatacolumns_solve:
                    columns_to_create.append(mdc)
            else:
                for mdc in modeldatacolumns:
                    columns_to_create.append(mdc)
        columns_to_create.append('DATA') # to create DATA because XY and YX were set to zero above
        
        ms_tmp = create_splitted_ms(ms, columns_to_create, solve_msinnchan=solve_msinnchan, 
                                    solve_msinstartchan=solve_msinstartchan, dysco=dysco, 
                                    modelstoragemanager=modelstoragemanager, incol=incol, 
                                    metadata_compression=args['metadata_compression'])

        # now replace the MS in the cmd command string with the new temporary MS
        cmd = cmd.replace('msin=' + ms, 'msin=' + ms_tmp)
        
    
    if soltype == 'treemf':  # same arguments, solved by the Python treeMF solver instead of DP3
        treemf_dirs = None
        if len(modeldatacolumns) > 1:  # direction-dependent: the facet directions of the solved columns
            ncol = len(modeldatacolumns_solve) if len(modeldatacolumns_solve) > 0 else len(modeldatacolumns)
            treemf_dirs = facet_dirs(ncol, dir_id_kept)
            if treemf_dirs is None:
                logger.warning('treemf: no facet direction coordinates for the ' + str(ncol)
                               + ' model data columns (facet_regions/facetdirections.p)')
        cmd = treemf_command(cmd, args, dirs=treemf_dirs, soltypenumber=soltypenumber)
    if soltypein == 'treemfphasediff':  # RM fit to RR conj(LL) by the Python treeMF solver
        # a temporary MS (solve_msinnchan) only has the phase-difference column
        cmd = treemfphasediff_command(cmd, args, pdiff_source_column if ms_tmp is None else None)

    # RUN THE SOLVE WITH DP3
    terminal_print('DP3 solve:', cmd)
    logger.info('DP3 solve: ' + cmd)
    run(cmd)

    if soltype == 'treemf':
        with tables.open_file(parmdb) as H:
            soltabs = list(H.root.sol000._v_groups.keys())
            phase_axes = H.root.sol000.phase000.val.attrs['AXES'].decode() if 'phase000' in soltabs else ''
        if 'rotationmeasure000' in soltabs:
            # --treemf-fr on linear data: per-channel scalar phases and a rotationmeasure000
            # soltab, the layout of DP3's faradayrotation+scalarphase solve
            soltype = 'faradayrotation+scalarphase'
        elif 'pol' in phase_axes.split(','):
            # --treemf-fr on circular data: per-channel RR and LL phases (DP3's phaseonly layout)
            soltype = 'phaseonly'
            onepol = False
        elif 'tec000' not in soltabs:
            # third-order ionospheric term (--treemf-tec3): the solutions are per-channel phases
            # in the scalarphase layout, checked, plotted and merged as scalarphase
            soltype = 'scalarphase'

    # name the polarizations of the solutions in the basis they were solved in: phase-difference solves
    # (RR conj(LL)) are circular, the others have the basis of the data
    solution_basis = 'circular' if incol == 'DATA_CIRCULAR_PHASEDIFF' or soltypein == 'treemfphasediff' \
        else ms_pol_basis(ms)
    if solution_basis is not None and os.path.isfile(parmdb) and set_h5_pol_basis(parmdb, solution_basis):
        logger.info(f'Polarizations of {parmdb} named in the {solution_basis} basis')

    if ms_tmp is not None:
        # remove the temporary MS
        terminal_print('Removing temporary MS:', ms_tmp)
        shutil.rmtree(ms_tmp, ignore_errors=True)

    if selfcalcycle == 0 and soltypein in ["scalarphasediffFR", "scalarphasediff", "treemfphasediff"] and not args['phasediff_only']:
        shutil.copy(parmdb, parmdb + '.scbackup')

    if (len(modeldatacolumns_solve) > 0) and (len(modeldatacolumns) != len(modeldatacolumns_solve)) \
            and soltypein == 'treemf':
        # treemf: copy the closest solved direction into each skipped one on the solver's own
        # soltabs, which keep their types (tec000, delay000 and phase000 together, or with
        # --treemf-fr a rotationmeasure000 that would become fulljones in the merge route below,
        # and per-direction fulljones tables cannot be merged back into one h5parm)
        update_sourcedir_h5_dde(parmdb, 'facet_regions/facetdirections.p', dir_id_kept=dir_id_kept)
        shutil.copy(parmdb, parmdb + '.backup')
        fill_skipped_directions(parmdb, 'facet_regions/facetdirections.p', dir_id_kept)
        update_sourcedirname_h5_dde(parmdb, modeldatacolumns)
    elif (len(modeldatacolumns_solve) > 0) and (len(modeldatacolumns) != len(modeldatacolumns_solve)):
        # fix coordinates otherwise h5merge will merge all directions into one when add_directions is done (as all coordinates are the same up to this point)
        update_sourcedir_h5_dde(parmdb, 'facet_regions/facetdirections.p', dir_id_kept=dir_id_kept)

        # we need to add back the extra direction into the h5 file
        outparmdb = 'h5_solutions/' + 'adddirback' + os.path.basename(parmdb)
        if os.path.isfile(outparmdb):
            Path(outparmdb).unlink(missing_ok=True)  # remove the file if it exists
        merge_h5(h5_out=outparmdb, h5_tables=parmdb, add_directions=sourcedir_removed.tolist(), propagate_weights=False, convert_tec=False)

        # now we split them all into separate h5 per direction so we can reorder and fill them
        terminal_print('Splitting directions into separate h5')
        split_multidir(outparmdb)

        # fill the added emtpy directions with the closest ones that were solved for
        terminal_print('Copy over solutions from skipped directions')
        copy_over_solutions_from_skipped_directions(modeldatacolumns, dir_id_kept)

        # create backup of parmdb and remove orginal and cleanup
        shutil.copy(parmdb, parmdb + '.backup')
        Path(parmdb).unlink(missing_ok=True)
        Path(outparmdb).unlink(missing_ok=True)

        # merge h5 files in order of the directions in facet_regions/facetdirections.p and recreate parmdb
        # clean up previously splitted directions inside this function
        terminal_print('Merge h5 files in correct order and recreate parmdb')
        merge_splitted_h5_ordered(modeldatacolumns, parmdb, clean_up=True)

        # fix direction names
        update_sourcedirname_h5_dde(parmdb, modeldatacolumns)
        # sys.exit()

    if len(modeldatacolumns) > 1:  # and DDE_predict == 'WSCLEAN':
        update_sourcedir_h5_dde(parmdb, 'facet_regions/facetdirections.p')

    if has0coordinates(parmdb):
        logger.warning('Direction coordinates are zero in: ' + parmdb)

    # Rotation checking
    if soltype in ['rotation', 'rotation+diagonal', 'rotation+diagonalphase', 'rotation+diagonalamplitude',
                   'rotation+scalar', 'rotation+scalaramplitude', 'rotation+scalarphase']:
        remove_nans(parmdb, 'rotation000')
        fix_weights_rotationh5(parmdb)
        refant = findrefant_core(parmdb, telescope=telescope)
        force_close(parmdb)
        fix_rotationreference(parmdb, refant)

    # Faraday rotation checking
    if soltype in ['faradayrotation', 'faradayrotation+diagonal', 'faradayrotation+diagonalphase', 'faradayrotation+diagonalamplitude',
                   'faradayrotation+scalar', 'faradayrotation+scalaramplitude', 'faradayrotation+scalarphase']:
        remove_nans(parmdb, 'rotationmeasure000')
        fix_weights_rotationmeasureh5(parmdb)
        refant = findrefant_core(parmdb, telescope=telescope)
        force_close(parmdb)
        fix_rotationmeasurereference(parmdb, refant)

    # tec checking
    if soltype in ['tec', 'tecandphase', 'tec+phase', 'tec+delay', 'tec+phase+delay', 'treemf']:
        remove_nans(parmdb, 'tec000')
        refant = findrefant_core(parmdb, telescope=telescope)
        fix_tecreference(parmdb, refant)
        force_close(parmdb)

    # delay checking
    if soltype in ['tec+delay', 'tec+phase+delay', 'treemf', 'delay']:
        remove_nans(parmdb, 'delay000')
        refant = findrefant_core(parmdb, telescope=telescope)
        fix_delayreference(parmdb, refant)
        force_close(parmdb)    

    # phase checking
    if soltype in ['rotation+diagonal', 'rotation+diagonalphase',
                   'rotation+scalar', 'rotation+scalarphase',
                   'scalarcomplexgain', 'complexgain', 'scalarphase',
                   'phaseonly', 'faradayrotation+diagonal', 'faradayrotation+scalar', 'faradayrotation+diagonalphase', 'faradayrotation+scalarphase']:
        remove_nans(parmdb, 'phase000')
        refant = findrefant_core(parmdb, telescope=telescope)
        fix_phasereference(parmdb, refant)
        force_close(parmdb)

    if int(maxiter) == 1:  # this is a template solve only
        terminal_print('Template solve, not going to make plots or do solution flagging')
        return

    outplotname = parmdb.split('_' + os.path.basename(ms) + '.h5')[0]

    if incol == 'DATA_CIRCULAR_PHASEDIFF':
        terminal_print('Manually updating H5 to get the phase difference correct')
        refant = findrefant_core(parmdb, telescope=telescope)  # phase matrix plot
        force_close(parmdb)
        makephasediffh5(parmdb, refant)
    if incol == 'DATA_CIRCULAR_PHASEDIFF' and soltypein == 'scalarphasediffFR':
        terminal_print('Fiting for Faraday Rotation with losoto on the phase differences')
        # work with copies H5 because losoto changes the format splitting off the length 1 direction axis creating issues
        # with H5merge (also add additional solution talbes which we do not want)
        frcopy = os.path.join(os.path.dirname(parmdb), 'FRcopy' + os.path.basename(parmdb))
        shutil.copy(parmdb, frcopy)
        losoto_parsetFR = create_losoto_FRparset(ms, refant=findrefant_core(parmdb, telescope=telescope), outplotname=outplotname,dejump=dejumpFR,skip_solution_plotting=args["skip_solution_plotting"])
        run(losoto_command() + ' ' + frcopy + ' ' + losoto_parsetFR)
        rotationmeasure_to_phase(frcopy, parmdb, dejump=dejumpFR)
        if not args["skip_solution_plotting"]:
            run(losoto_command() + ' ' + parmdb + ' ' + create_losoto_FRparsetplotfit(ms, refant=findrefant_core(parmdb, telescope=telescope),
                                                                     outplotname=outplotname))
        force_close(parmdb)

    if resetsols is not None and resetsols != 'all':
        # if resetsols == 'all' we postpone the reset to after the  autoauto_flag_antennas step further below
        if soltype in ['phaseonly', 'scalarphase', 'tecandphase', 'tec', 'rotation', 'fulljones', \
                       'complexgain', 'scalarcomplexgain', 'rotation+diagonal', \
                       'rotation+diagonalamplitude', 'rotation+diagonalphase', \
                       'rotation+scalar', 'rotation+scalarphase', 'rotation+scalaramplitude', \
                       'faradayrotation', 'faradayrotation+diagonal', \
                       'faradayrotation+diagonalphase', 'faradayrotation+diagonalamplitude', \
                       'faradayrotation+scalar', 'faradayrotation+scalaramplitude', \
                       'faradayrotation+scalarphase', 'leakage', 'tec+phase', 'tec+delay', \
                       'tec+phase+delay', 'treemf', 'delay']:
            refant = findrefant_core(parmdb, telescope=telescope)
            force_close(parmdb)
        else:
            refant = None
        resetsolsforstations(parmdb, antennaconstraintstr(resetsols, antennasms, HBAorLBA, useforresetsols=True,
                                                          telescope=telescope), refant=refant, telescope=telescope)

    if resetdir is not None:
        if soltype in ['phaseonly', 'scalarphase', 'tecandphase', 'tec', 'rotation', 'fulljones', \
                       'complexgain', 'scalarcomplexgain', 'rotation+diagonal', \
                       'rotation+diagonalamplitude', 'rotation+diagonalphase', \
                       'rotation+scalar', 'rotation+scalarphase', 'rotation+scalaramplitude', \
                       'faradayrotation', 'faradayrotation+diagonal', \
                       'faradayrotation+diagonalphase', 'faradayrotation+diagonalamplitude',\
                       'faradayrotation+scalar', 'faradayrotation+scalaramplitude', \
                       'faradayrotation+scalarphase', 'leakage', 'tec+phase', 'tec+delay', 'tec+phase+delay', 'treemf', 'delay']:
            refant = findrefant_core(parmdb, telescope=telescope)
            force_close(parmdb)
        else:
            refant = None

        resetsolsfordir(parmdb, resetdir, refant=refant, telescope=telescope)

    if number_freqchan_h5(parmdb) > 1:
        onechannel = False
    else:
        onechannel = True

    # Check for bad values (amplitudes/fulljones)
    if soltype in ['scalarcomplexgain', 'complexgain', 'amplitudeonly', 'scalaramplitude', \
                   'fulljones', 'rotation+diagonal', 'rotation+diagonalamplitude', \
                   'rotation+scalar', 'rotation+scalaramplitude', 'faradayrotation+diagonal', \
                   'faradayrotation+scalaramplitude', 'faradayrotation+diagonalamplitude', \
                   'faradayrotation+scalar', 'leakage', 'leakageamplitude']:
        if resetdir is not None or resetsols is not None:
            flag_bad_amps(parmdb, setphases=includesphase, flagamp1=False,
                          flagampxyzero=False)  # otherwise it flags the solutions which where reset
        else:
            # if leakage or leakageamplitude we set flagamp1=False
            flag_bad_amps(parmdb, setphases=includesphase, flagamp1=(not (soltype == 'leakage' or soltype == 'leakageamplitude')))
        if soltype == 'fulljones' or soltype =='leakage': 
            removenans_fulljones(parmdb)
        elif soltype == 'leakageamplitude':
            removenans_amplitude_leakage(parmdb)
        else:
            remove_nans(parmdb, 'amplitude000')
        medamp = get_median_amp(parmdb)

        if soltype != 'amplitudeonly' and soltype != 'scalaramplitude' and soltype != 'leakageamplitude' \
                and soltype != 'rotation+diagonalamplitude' \
                and soltype != 'rotation+scalaramplitude' \
                and soltype != 'faradayrotation+scalaramplitude' \
                and soltype != 'faradayrotation+diagonalamplitude' :
            remove_nans(parmdb, 'phase000')

        if soltype == 'fulljones' or soltype == 'leakage' or soltype == 'leakageamplitude':
            # if normamps: #and all(rsl is None for rsl in resetsols_list) and all(rdl is None for rdl in resetdir_list):
            # otherwise you get too much setting to 1 due to large amp deviations, in particular fullones on raw data which has very high correlator amps (with different ILT vals), also resets in that case cause issues (resets are ok if the amplitudes are close to 1). Hence using the normamps test seems the most logical choice
            flaglowamps_fulljones(parmdb, lowampval=medamp / ampresetvalfactor, flagging=(flagging or flag_ampresetvalfactor),
                                  setphases=includesphase)
            flaghighamps_fulljones(parmdb, highampval=medamp * ampresetvalfactor, flagging=(flagging or flag_ampresetvalfactor),
                                   setphases=includesphase)
        else:
            # if normamps: #and all(rsl is None for rsl in resetsols_list) and all(rdl is None for rdl in resetdir_list):
            # otherwise you get too much setting to 1 due to large amp deviations, in particular fullones on raw data which has very high correlator amps (with different ILT vals), also resets in that case cause issues (resets are ok if the amplitudes are close to 1).  Hence using the normamps test seems the most logical choice
            flaglowamps(parmdb, lowampval=medamp / ampresetvalfactor, flagging=(flagging or flag_ampresetvalfactor), setphases=includesphase)
            flaghighamps(parmdb, highampval=medamp * ampresetvalfactor, flagging=(flagging or flag_ampresetvalfactor),
                         setphases=includesphase)

        if (soltype == 'fulljones' or soltype == 'leakage' or soltype == 'leakageamplitude') and clipsolutions:
            terminal_print('Fulljones/leakage/leakageamplitude and solution clipping not supported')
            raise Exception('Fulljones/leakage/leakageamplitude and clipsolutions not implemtened')
        if clipsolutions:
            flaglowamps(parmdb, lowampval=clipsollow, flagging=True, setphases=True)
            flaghighamps(parmdb, highampval=clipsolhigh, flagging=True, setphases=True)

    # find bad antennas based on solution stats
    if auto_flag_antennas:
        if telescope == 'MeerKAT': # only MeerKAT for now
            if soltype in ['scalarcomplexgain', 'complexgain', 'amplitudeonly', 'scalaramplitude']:
                flag_ant_list = find_bad_deviating_antennas(parmdb, ms)
                for ant in flag_ant_list:
                    logger.info('Auto-flagging bad MeerKAT antenna based on solution stats: ' + str(ant) + ' in ' + ms)
                    # print in orange color to make it more visible in the logs
                    terminal_print('\033[33mAuto-flagging bad MeerKAT antennas based on solution stats: ' + str(ant) + ' in ' + ms + '\033[0m')
                    # use taql function to flag antennas
                    flag_antenna_taql(ms, ant)
            # take take care of outliers in the solutions here as well
            # in particular for data near zero  declination which might be affected by geostationary RFI which causes high amplitude outliers in the solutions
            if soltype in ['scalarcomplexgain', 'complexgain', 'amplitudeonly', 'scalaramplitude']:
                medamp = get_median_amp(parmdb)
                flaglowamps(parmdb, lowampval=medamp / 1.5, flagging=False, setphases=True)
                flaghighamps(parmdb, highampval=medamp * 1.5, flagging=False, setphases=True)        

    if resetsols == 'all':
        if soltype in ['phaseonly', 'scalarphase', 'tecandphase', 'tec', 'rotation', 'fulljones', \
                       'leakage', 'leakageamplitude', 'complexgain', 'scalarcomplexgain', \
                       'rotation+diagonal', 'rotation+diagonalamplitude', \
                       'rotation+diagonalphase', 'rotation+scalar', 'rotation+scalarphase',\
                       'rotation+scalaramplitude', 'faradayrotation', 'faradayrotation+diagonal', \
                       'faradayrotation+diagonalphase', 'faradayrotation+diagonalamplitude', \
                       'faradayrotation+scalar', 'faradayrotation+scalaramplitude', \
                       'faradayrotation+scalarphase', 'tec+phase', 'tec+delay', 'tec+phase+delay', 'treemf', 'delay']:
            refant = findrefant_core(parmdb, telescope=telescope)
            force_close(parmdb)
        else:
            refant = None
       
        # if requested do flagging of solutions here before resetting all solutions (because then no bad solution will be found anymore)
        # in this way the flags will make it to the merged solution file so that bad visibilities will be flagged for DI solves
        # only do this for DI solve types
        if not args['DDE'] and flagging and not onechannel and ntimesH5(parmdb) > 1 and \
            soltype in ['scalarcomplexgain', 'complexgain', 'amplitudeonly', \
            'scalaramplitude','rotation+diagonal', 'rotation+diagonalamplitude', \
            'rotation+scalar', 'rotation+scalaramplitude', 'faradayrotation+diagonal', \
            'faradayrotation+diagonalamplitude', 'faradayrotation+scalar', \
            'faradayrotation+scalaramplitude'] and args['flagsolutionsbeforeresetsolsall']:
        
            losotoparset = create_losoto_flag_ap_only(ms, maxrms=flagslowamprms,
                                                      maxrmsphase=flagslowphaserms,
                                                      includesphase=includesphase, onechannel=onechannel,
                                                      flagphases=flagslowphases, onetime=ntimesH5(parmdb)==1)
  
            shutil.copy(parmdb, parmdb + '.allresetsolbackup_gridflagging')
            terminal_print(losoto_command() + ' ' + parmdb + ' ' + losotoparset)
            run(losoto_command() + ' ' + parmdb + ' ' + losotoparset, log=True)

        # make a backup of the parmdb before resetting all solutions
        shutil.copy(parmdb, parmdb + '.allresetsolbackup')
        resetsolsforstations(parmdb, antennaconstraintstr(resetsols, antennasms, HBAorLBA, useforresetsols=True,
                                                          telescope=telescope), refant=refant, telescope=telescope)

    # ---------------------------------
    # ---------------------------------
    # makes plots and do LOSOTO flagging
    # losoto cannot plot one time slot with one channel, use plot_single_solution instead
    single_solution_plot = False
    if soltype in ['rotation', 'rotation+diagonal', 'rotation+diagonalamplitude',
                   'rotation+scalar', 'rotation+scalaramplitude',
                   'rotation+scalarphase', 'rotation+diagonalphase'] and not args["skip_solution_plotting"]:
            losotoparset_rotation = create_losoto_rotationparset(ms, onechannel=onechannel, outplotname=outplotname + 'ROT',
                                                                 refant=findrefant_core(parmdb, telescope=telescope))  # phase matrix plot
            force_close(parmdb)
            cmdlosoto = losoto_command() + ' ' + parmdb + ' ' + losotoparset_rotation
            if onechannel and (ntimesH5(parmdb) == 1): 
                single_solution_plot = True
            else:
                terminal_print('LoSoTo command:', cmdlosoto)
                logger.info(cmdlosoto)
                run(cmdlosoto)

    if soltype in ['rotation+scalarphase', 'rotation+diagonalphase', 'faradayrotation+scalarphase','faradayrotation+diagonalphase'] and not args["skip_solution_plotting"]:
            losotoparset_phase = create_losoto_fastphaseparset(ms, onechannel=onechannel, onepol=onepol,
                                                               outplotname=outplotname,
                                                               refant=findrefant_core(parmdb, telescope=telescope), onetime=ntimesH5(parmdb)==1,markersize=compute_markersize(parmdb))  # phase matrix plot
            cmdlosoto = losoto_command() + ' ' + parmdb + ' ' + losotoparset_phase
            force_close(parmdb)

            # cannot plot if only one time AND one frequency channel
            if onechannel and (ntimesH5(parmdb) == 1): 
                single_solution_plot = True
            else:
                terminal_print('LoSoTo command:', cmdlosoto)
                logger.info(cmdlosoto)
                run(cmdlosoto)

    if soltype in ['phaseonly', 'scalarphase'] and not args['phasediff_only'] and not args["skip_solution_plotting"]:
            losotoparset_phase = create_losoto_fastphaseparset(ms, onechannel=onechannel, onepol=onepol,
                                                               outplotname=outplotname,
                                                               refant=findrefant_core(parmdb, telescope=telescope), onetime=ntimesH5(parmdb)==1,markersize=compute_markersize(parmdb))  # phase matrix plot
            cmdlosoto = losoto_command() + ' ' + parmdb + ' ' + losotoparset_phase
            force_close(parmdb)
            if onechannel and (ntimesH5(parmdb) == 1): 
                single_solution_plot = True
            else:
                terminal_print('LoSoTo command:', cmdlosoto)
                logger.info(cmdlosoto)
                run(cmdlosoto)

    if soltype in ['tecandphase', 'tec', 'tec+phase', 'tec+delay', 'tec+phase+delay', 'treemf', 'delay'] and not args['skip_solution_plotting']:
        tecandphaseplotter(parmdb, ms, telescope=telescope,
                           outplotname=outplotname)  # use own plotter because losoto cannot add tec and phase

    if soltypein == 'treemf' and not args['skip_solution_plotting']:  # soltype is remapped after a rotation fit
        try:  # the fitted parameters (TEC, offset, delay, rotation measure) per station, for the report
            plot_treemf_solutions(parmdb, ms, outplotname)
        except Exception as e:  # a missing plot should not stop the calibration
            logger.warning('treeMF parameter plots failed for ' + parmdb + ': ' + str(e))

    if soltype in ['tec'] and not args["skip_solution_plotting"]:
        losotoparset_tec = create_losoto_tecparset(ms, outplotname=outplotname,
                                                   refant=findrefant_core(parmdb, telescope=telescope),
                                                   markersize=compute_markersize(parmdb))
        cmdlosoto = losoto_command() + ' ' + parmdb + ' ' + losotoparset_tec
        terminal_print('LoSoTo command:', cmdlosoto)
        logger.info(cmdlosoto)
        run(cmdlosoto)
        force_close(parmdb)

    if soltype in ['scalarcomplexgain', 'complexgain', 'amplitudeonly', 'scalaramplitude', \
                   'fulljones', 'rotation+diagonal', 'rotation+diagonalamplitude', \
                   'rotation+scalar', 'rotation+scalaramplitude', 'faradayrotation+diagonal', \
                   'faradayrotation+diagonalamplitude', 'faradayrotation+scalar', \
                   'faradayrotation+scalaramplitude', 'leakage', 'leakageamplitude']:
        terminal_print('Do flagging?:', flagging)
        if flagging and not onechannel and ntimesH5(parmdb) > 1 :
            if soltype == 'fulljones' or soltype == 'leakage' or soltype == 'leakageamplitude':
                terminal_print('Fulljones/leakage/leakageamplitude and flagging not implemtened')
                raise Exception('Fulljones/leakage/leakageamplitude and flagging not implemtened')
            else:
                losotoparset = create_losoto_flag_apgridparset(ms, flagging=True, maxrms=flagslowamprms,
                                                               maxrmsphase=flagslowphaserms,
                                                               includesphase=includesphase, onechannel=onechannel,
                                                               medamp=medamp, flagphases=flagslowphases, onepol=onepol,
                                                               outplotname=outplotname, refant=findrefant_core(parmdb, telescope=telescope), onetime=ntimesH5(parmdb)==1, markersize=compute_markersize(parmdb), skip_solution_plotting=args["skip_solution_plotting"])
                force_close(parmdb)
        else:
            losotoparset = create_losoto_flag_apgridparset(ms, flagging=False, includesphase=includesphase,
                                                           onechannel=onechannel, medamp=medamp, onepol=onepol,
                                                           outplotname=outplotname,
                                                           refant=findrefant_core(parmdb, telescope=telescope),
                                                           fulljones=(fulljonesparmdb(parmdb) or amplitude_leakage_paramdb(parmdb)),onetime=ntimesH5(parmdb)==1,markersize=compute_markersize(parmdb), skip_solution_plotting=args["skip_solution_plotting"])
            force_close(parmdb)

        # MAKE losoto command
        if flagging:
            shutil.copy(parmdb, parmdb + '.backup')
        cmdlosoto = losoto_command() + ' ' + parmdb + ' ' + losotoparset
        if onechannel and (ntimesH5(parmdb) == 1):
            single_solution_plot = not args["skip_solution_plotting"]
        else:
            terminal_print('LoSoTo command:', cmdlosoto)
            logger.info(cmdlosoto)
            run(cmdlosoto)

    if single_solution_plot:
        outfile = 'solution_plots_' + os.path.basename(ms) + '/' + os.path.basename(outplotname) + '_nolosoto.png'
        terminal_print('Only one time slot and one frequency channel, losoto cannot plot this; plotting per antenna:', outfile)
        logger.info('Single time/channel solutions, plotting per antenna: ' + outfile)
        try:
            plot_single_solution(parmdb, outfile, refant=findrefant_core(parmdb, telescope=telescope))
        except Exception as e:  # a missing plot should not stop the calibration
            logger.warning('Per-antenna solution plot failed for ' + parmdb + ': ' + str(e))
        force_close(parmdb)

    if is_multidir(parmdb):
        same_weights_multidir(parmdb)
    
    if len(tables.file._open_files.filenames) >= 1:  # for debugging
        terminal_print('End runDPPPbase, some HDF5 files are not closed:', tables.file._open_files.filenames)
        force_close(parmdb)

    # remove any add_dir*.h5 files that might have been created by h5_merger.py
    for h5add in glob.glob("add_dir_*.h5") + glob.glob("add_dir.h5"):
        Path(h5add).unlink(missing_ok=True)
    return


def run_blcal(mslist, selfcalcycle, h5list=None):
    """
    Baseline-based calibration (closure-error correction) after the antenna-based calibration of a cycle.

    The model of this cycle is predicted again into MODEL_DATA (after the solves it can hold the model
    corrupted with the first solutions), then for every MS of the selected telescopes (--blcal-telescopes)
    the DP3 Python step blcal.py solves one complex factor per baseline and parallel hand (per
    --blcal-solint and --blcal-nchan) from CORRECTED_DATA against MODEL_DATA, and divides the factors
    into DATA and CORRECTED_DATA. The factors are time-constant within a solution interval and per baseline,
    so they commute with the antenna gains: later cycles solve and image on the corrected DATA.

    With --DDE the solutions of this cycle are not applied to the data, so the model is predicted with the
    facet solutions applied (WSClean -apply-facet-solutions, the corrupted model of all facets in
    MODEL_DATA) and the factors are solved from DATA; they are divided into DATA (and CORRECTED_DATA if
    present). The facet solutions of this cycle stay valid, because the factors multiply the corrupted
    model of all directions together.

    Parameters
    ----------
    mslist : list of str
        Measurement Sets of the run.
    selfcalcycle : int
        Current selfcal cycle (its model images are used).
    h5list : list of str or None
        With --DDE: the merged h5parms of this cycle, one per MS (as used in the imaging).
    """
    dde = bool(args['DDE'])
    if dde and not h5list:
        terminal_print('Baseline-based calibration with --DDE needs the facet solutions of this cycle, skipped')
        logger.warning('Baseline-based calibration with --DDE skipped: no facet solutions in cycle ' + str(selfcalcycle))
        return
    telescopes = args['blcal_telescopes']
    blcal_mslist = [ms for ms in mslist if telescopes is None or telescope_of(ms) in telescopes]
    if len(blcal_mslist) == 0:
        terminal_print('Baseline-based calibration: no MS of telescope(s)', telescopes)
        return
    imagebase = args['imagename'] + str(selfcalcycle).zfill(3)
    # predict the model of this cycle into MODEL_DATA, for all MSs together so the channel division is
    # the same as in the imaging (the model images were gzipped after the imaging)
    gunzip_model_images(imagebase)  # also -model-pb (facet predict)
    channelsout = max(1, len(glob.glob(imagebase + '-????-model.fits')))
    if dde:
        # corrupted predict of all facets into MODEL_DATA (as for the residual data in the DDE imaging)
        makeimage(mslist, imagebase, args['pixelscale'], args['imsize'], channelsout, onlypredict=True,
                  squarebox='keepall', idg=False, h5list=h5list, facetregionfile='facet_regions/facets.reg',
                  DDE_predict='WSCLEAN', disable_primarybeam_predict=args['disable_primary_beam'],
                  fulljones_h5_facetbeam=not args['single_dual_speedup'],
                  parallelgridding=args['parallelgridding'])
    else:
        makeimage(mslist, imagebase, args['pixelscale'], args['imsize'], channelsout, onlypredict=True, idg=False)
    gzip_model_images(imagebase)
    solve_column = 'DATA' if dde else 'CORRECTED_DATA'

    os.makedirs('blcal', exist_ok=True)
    step = 'bl.type=PythonDPPP bl.python.module=blcal bl.python.class=BlCal '
    for ms in blcal_mslist:
        base = 'blcal_selfcalcycle' + str(selfcalcycle).zfill(3)
        suffix = ''
        rerun = 0
        while os.path.exists('blcal/' + base + suffix + '_' + os.path.basename(ms) + '.h5'):
            rerun += 1  # restart of this cycle: the data are already corrected, keep the first solutions
            suffix = '_rerun' + str(rerun)
        solfile = 'blcal/' + base + suffix + '_' + os.path.basename(ms) + '.h5'
        solint = 0 if args['blcal_solint'] is None else int(format_solint(args['blcal_solint'], ms))
        cmd = 'DP3 msin=' + ms + ' msin.datacolumn=' + solve_column + ' msin.extradatacolumns=[MODEL_DATA] msout= '
        cmd += 'steps=[bl] ' + step + 'bl.mode=solve bl.solutions=' + solfile + ' '
        cmd += 'bl.solint=' + str(solint) + ' bl.nchan=' + str(args['blcal_nchan']) + ' '
        cmd += 'bl.minsnr=' + str(args['blcal_minsnr']) + ' bl.maxdev=' + str(args['blcal_maxdev']) + ' '
        cmd += 'bl.uvlambdamin=' + str(1e3 * args['blcal_uvmin'])
        terminal_print('Baseline-based calibration solve:', cmd)
        run(cmd)
        sol = read_blcal_solutions(solfile)
        valid = sol['valid']
        summary = ('Baseline-based calibration ' + os.path.basename(ms) + ': ' + str(int(valid.sum())) + ' of '
                   + str(int(np.isfinite(sol['raw']).sum())) + ' factors applied')
        if valid.any():
            summary += ', median |B-1| amplitude {:.3f}%, phase {:.3f} deg'.format(
                100 * np.median(np.abs(np.abs(sol['gain'][valid]) - 1)),
                np.degrees(np.median(np.abs(np.angle(sol['gain'][valid])))))
        terminal_print(summary)
        logger.info(summary)
        try:
            os.makedirs('solution_plots_' + os.path.basename(ms), exist_ok=True)
            plot_blcal_solutions(solfile, 'solution_plots_' + os.path.basename(ms) + '/' + base + suffix + '.png')
        except Exception as e:  # a missing plot should not stop the calibration
            logger.warning('Baseline-based calibration plot failed for ' + solfile + ': ' + str(e))
        with table(ms, readonly=True, ack=False) as t:
            columns = [c for c in ['DATA', 'CORRECTED_DATA'] if c in t.colnames()]
        for column in columns:
            cmd = 'DP3 msin=' + ms + ' msin.datacolumn=' + column + ' msout=. msout.datacolumn=' + column + ' '
            cmd += 'steps=[bl] ' + step + 'bl.mode=apply bl.solutions=' + solfile
            terminal_print('Baseline-based calibration apply:', cmd)
            run(cmd)
    _refresh_html_overview()


def label_facets_for_wsclean(facetregionfile, h5list, ms):
    """
    Name the facets of facetregionfile after the h5parm directions they contain, so that WSClean
    -apply-facet-solutions takes the solutions of each facet by name instead of from the direction
    nearest to the facet centroid (see ds9facetgenerator.label_facet_regions). The region file is
    left without names when the facets and directions do not match one to one.
    """
    try:
        _, message = label_facet_regions(facetregionfile, [str(h5) for h5 in h5list], ms)
    except Exception as e:
        message = f'Could not name the facets of {facetregionfile} after the h5parm directions: {e}'
    terminal_print(message)
    logger.info(message)


def facet_beam_model_base(modelbase, imagebase, facetregionfile, outbase):
    """
    WSClean -name to predict from with -apply-facet-beam and the facets of facetregionfile.

    The -model-fpb images of an image are normalised per facet of that image. When the image was
    made with other facets (directions added, removed or moved since, or a restart with other
    directions), this writes -model-fpb images rescaled to the beams of the predict facets as
    <outbase>[-NNNN]-model-fpb.fits (see facet_beam_models.rescale_fpb_models) and returns outbase;
    otherwise, or when the facets of the image were not recorded, it returns modelbase.
    """
    record = layout_record(imagebase)
    if not os.path.isfile(record):
        return modelbase
    out, message = rescale_fpb_models(modelbase, imagebase, record, facetregionfile, outbase)
    terminal_print(message)
    logger.info(message)
    return modelbase if out is None else out


def _predict_ms_groups(mslist, maxms):
    """
    Split the MSs of a WSClean predict into groups of at most ``maxms`` MSs.

    WSClean -channels-out divides the channels of the MSs given in one call, so every group must
    cover the same channel frequencies as the full list. The MSs are therefore sorted by their
    channel frequencies and dealt out over the groups in turn: MSs with the same channels (e.g.
    time chunks of one observation) end up in different groups, so every group gets the full band
    as long as each set of channels occurs in at least as many MSs as there are groups.

    Parameters
    ----------
    mslist : list of str
        Measurement Sets of the predict.
    maxms : int or None
        Maximum number of MSs per group; None means one group.

    Returns
    -------
    list of list of int
        Indices into ``mslist`` of the MSs in every group (in the order of ``mslist``).

    Raises
    ------
    Exception
        If a group does not cover the same channel frequencies as the full list.
    """
    if maxms is None or maxms >= len(mslist):
        return [list(range(len(mslist)))]
    ngroups = -(-len(mslist) // maxms)  # ceil, the group sizes then differ by at most one MS
    freqs = []
    for ms in mslist:
        with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
            freqs.append(np.ravel(t.getcol('CHAN_FREQ')))
    # MSs with the same channels (to 1 Hz) next to each other, then deal them out over the groups
    keys = [tuple(np.round(f).astype(np.int64)) for f in freqs]
    order = sorted(range(len(mslist)), key=lambda i: (keys[i], i))
    groups = [sorted(order[g::ngroups]) for g in range(ngroups)]
    allfreqs = np.unique(np.concatenate(freqs))
    for group in groups:
        groupfreqs = np.unique(np.concatenate([freqs[i] for i in group]))
        if len(groupfreqs) != len(allfreqs) or not np.allclose(groupfreqs, allfreqs, rtol=0.0, atol=1.0):
            msg = ('--remove-outside-center-predict-maxms: the MSs ' + ' '.join(mslist[i] for i in group)
                   + ' do not cover all channel frequencies of the full list of MSs, so WSClean would '
                   + 'divide the channels differently in this predict. Every group of MSs must cover the '
                   + 'full band: use a larger value (fewer groups), so that every set of channels occurs '
                   + 'in at least as many MSs as there are groups.')
            terminal_print(msg)
            raise Exception(msg)
    return groups


def merged_h5_of_cycle(mslist, selfcalcycle):
    """Merged h5parm of every MS for a selfcal cycle (h5_solutions/merged_selfcalcycleNNN_<ms>.h5)."""
    return ['h5_solutions/merged_selfcalcycle' + str(selfcalcycle).zfill(3) + '_' + os.path.basename(ms) + '.h5'
            for ms in mslist]


def remove_outside_box(mslist, imagebasename, pixsize, imsize,
                       channelsout, single_dual_speedup=True,
                       outcol='SUBTRACTED_DATA', dysco=True, userbox=None,
                       idg=False, h5list=[], facetregionfile=None,
                       disable_primary_beam=False, ddcor=True, parallelgridding=1,
                       metadata_compression=True, avgfreqstep=1, avgtimestep=1,
                       predict_maxms=None, corrected_h5list=None):
    """
    Removes emission outside a specified box region from measurement sets (MS) by predicting and subtracting the model
    within the defined region. Optionally applies direction-dependent calibration corrections and manages output columns.
    Parameters
    ----------
    mslist : list of str
        List of measurement set file paths to process.
    imagebasename : str
        Basename for the image FITS file (expects '-MFS-image.fits' suffix).
    pixsize : float
        Pixel size for imaging (arcseconds or degrees, depending on context).
    imsize : int
        Image size (number of pixels per side).
    channelsout : int
        Number of output channels for imaging.
    single_dual_speedup : bool, optional
        If True, enables speedup for single/dual polarization (default: True).
    outcol : str, optional
        Name of the output data column to store subtracted/extracted data (default: 'SUBTRACTED_DATA').
    dysco : bool, optional
        If True, uses DYSCO storage manager for output (default: True).
    userbox : float, str, or None, optional
        User-specified box size in degrees, a region file, 'keepall', or None to use default (default: None).
    idg : bool, optional
        If True, uses IDG for imaging (default: False).
    h5list : list of str, optional
        List of H5 calibration tables for DDE calibration (default: []).
    facetregionfile : str or None, optional
        Path to facet region file for DDE calibration (default: None).
    disable_primary_beam : bool, optional
        If True, disables primary beam correction during prediction (default: False).
    ddcor : bool, optional
        If True, applies direction-dependent corrections after subtraction (default: True).
    corrected_h5list : list of str or None, optional
        Merged h5parm per MS whose solutions are in CORRECTED_DATA (direction-independent extract).
        When it contains polalign solutions, or when DATA or the applied h5list do, the extracted MS
        gets the POLALIGN_APPLIED keyword.
    parallelgridding : int, optional
        Number of parallel gridding threads (default: 1).
    metadata_compression : bool, optional
        If True, enables metadata compression for output (default: True).
    avgfreqstep : int, optional
        Step size for frequency averaging (default: 1).
    avgtimestep : int, optional
        Step size for time averaging (default: 1).
    predict_maxms : int or None, optional
        Maximum number of MSs in one WSClean predict; None predicts all MSs at once (default: None).
    Returns
    -------
    None
    Notes
    -----
    - If `userbox` is a float, it is interpreted as the box size in degrees.
    - If `userbox` is a region file or 'keepall', it controls the region to keep or disables subtraction, respectively.
    - The function creates a region file for the box if needed, predicts the model, subtracts it from the data, and averages the result.
    - If DDE calibration tables are provided (`h5list`), direction-dependent corrections are applied.
    - Temporary columns and files may be created and removed to manage disk space.
    """
    # get imageheader to check frequency (no -MFS- image for a single output channel)
    mfsimage = imagebasename + '-MFS-image.fits'
    if not os.path.isfile(mfsimage) and os.path.isfile(imagebasename + '-image.fits'):
        mfsimage = imagebasename + '-image.fits'
    hdul = fits.open(mfsimage)
    header = hdul[0].header

    if len(h5list) != 0:
        datacolumn = 'DATA'  # for DDE
    else:
        datacolumn = 'CORRECTED_DATA'

    if (header['CRVAL3'] < 500e6):  # means we have LOFAR?, just a random value here
        boxsize = 1.5  # degr
    if (header['CRVAL3'] > 500e6) and (header['CRVAL3'] < 1.0e9):  # UHF-band
        boxsize = 3.0  # degr
    if (header['CRVAL3'] >= 1.0e9) and (header['CRVAL3'] < 1.7e9):  # L-band
        boxsize = 2.0  # degr
    if (header['CRVAL3'] >= 1.7e9) and (header['CRVAL3'] < 4.0e9):  # S-band
        boxsize = 1.5  # degr
        
    try:
        boxsize = float(userbox) # userbox is a number
        # overwrite boxsize value here with user specified number
        userbox = 'templatebox.reg' # set this as we are going to use the template region file                 
    except (TypeError, ValueError):  # None (no --remove-outside-center-box), a region file, 'keepall' or 'auto'
        if userbox is not None and userbox != 'keepall' and userbox != 'auto':
            # so we have a user provided regionfile
            if not os.path.isfile(userbox):
                raise Exception('User provided region file ' + userbox + ' does not exist')
            boxsize = getregionsize(userbox)  # get the boxsize from the user provided region file    
        
    if userbox == 'auto':
        if args['remove_outside_center_auto_minboxsize'] is not None:
            min_extract_size = args['remove_outside_center_auto_minboxsize']
        elif not is_mixed(mslist):
            min_extract_size = primary_beam_fwhm_deg(telescope_of(mslist[0]), header['CRVAL3'])
        else:
            # several telescopes: the largest primary beam, each telescope at its own frequency
            min_extract_size = max(primary_beam_fwhm_deg(telescope, np.median([np.median(get_frequencies_from_ms(ms))
                                                                                for ms in group]))
                                   for telescope, group in group_by_telescope(mslist).items())
        boxsize = auto_determine_extractregion(mfsimage, min_extract_size=min_extract_size)
        userbox = 'templatebox.reg' # set this as we are going to use the template region file
    # create square box file templatebox.reg

    region_string = """
    # Region file format: DS9 version 4.1
    global color=green dashlist=8 3 width=1 font="helvetica 10 normal roman" select=1
    fk5
    box(137.2868914,-9.6412498,7200.000",7200.000",0)
    """
    r = pyregion.parse(region_string)
    r.write('templatebox.reg')
    r = pyregion.open('templatebox.reg')
    r[0].coord_list[0] = header['CRVAL1']  # units degr
    r[0].coord_list[1] = header['CRVAL2']  # units degr
    r[0].coord_list[2] = boxsize  # units degr
    r[0].coord_list[3] = boxsize  # units degr
    r.write('templatebox.reg')
    hdul.close()
    # predict the model non-DDE case
    if len(h5list) == 0:
        if userbox is None:
            makeimage(mslist, imagebasename, pixsize, imsize,
                      channelsout, onlypredict=True, squarebox='templatebox.reg',
                      idg=idg, disable_primarybeam_predict=disable_primary_beam,
                      fulljones_h5_facetbeam=not single_dual_speedup, parallelgridding=parallelgridding,
                      predict_maxms=predict_maxms)
            phaseshiftbox = 'templatebox.reg'
        else:
            if userbox != 'keepall':
                makeimage(mslist, imagebasename, pixsize, imsize,
                          channelsout, onlypredict=True, squarebox=userbox,
                          idg=idg, disable_primarybeam_predict=disable_primary_beam,
                          fulljones_h5_facetbeam=not single_dual_speedup, parallelgridding=parallelgridding,
                          predict_maxms=predict_maxms)
                phaseshiftbox = userbox
            else:
                phaseshiftbox = None  # so option keepall was set by the user
    else:  # so this we are in DDE mode as h5list is not empty
        if userbox is None:
            makeimage(mslist, imagebasename, pixsize, imsize,
                      channelsout, onlypredict=True, squarebox='templatebox.reg',
                      idg=idg, h5list=h5list, facetregionfile=facetregionfile,
                      disable_primarybeam_predict=disable_primary_beam,
                      fulljones_h5_facetbeam=not single_dual_speedup, parallelgridding=parallelgridding,
                      predict_maxms=predict_maxms)
            phaseshiftbox = 'templatebox.reg'
        else:
            if userbox != 'keepall':
                makeimage(mslist, imagebasename, pixsize, imsize,
                          channelsout, onlypredict=True, squarebox=userbox,
                          idg=idg, h5list=h5list, facetregionfile=facetregionfile,
                          disable_primarybeam_predict=disable_primary_beam,
                          fulljones_h5_facetbeam=not single_dual_speedup, parallelgridding=parallelgridding,
                          predict_maxms=predict_maxms)
                phaseshiftbox = userbox
            else:
                phaseshiftbox = None  # so option keepall was set by the user
    # write new data column (if keepall was not set) where rest of the field outside the box is removed
    if phaseshiftbox is not None:
        stepsize = 100000
        
        for ms in mslist:
            # check if outcol exists, if not create it with DP3
            t = table(ms, ack=False)
            colnames = t.colnames()
            t.close()
            if outcol not in colnames:
                cmd = 'DP3 msin=' + ms + ' msout=. steps=[] msout.datacolumn=' + outcol + ' '
                cmd += 'msin.datacolumn=' + datacolumn + ' '
                if dysco:
                    cmd += dp3_dysco_args(16)
                terminal_print('Command:', cmd)
                run(cmd)
            t = table(ms, readonly=False, ack=False)
            if t.nrows() < stepsize: stepsize = t.nrows()
            for row in range(0, t.nrows(), stepsize):
                terminal_print("Doing {} out of {}, (step: {})".format(row, t.nrows(), stepsize))
                data = t.getcol(datacolumn, startrow=row, nrow=stepsize, rowincr=1)
                model = t.getcol('MODEL_DATA', startrow=row, nrow=stepsize, rowincr=1)
                t.putcol(outcol, data - model, startrow=row, nrow=stepsize, rowincr=1)
            t.close()
        # do not average here in case we are applying the DD solutions later, so if len(h5list) != 0 and ddcor and userbox != 'keepall' (because otherwise we apply the solution on averaged data later which is less ideal)
        average(mslist, args=args, freqstep=([1] * len(mslist) if len(h5list) != 0 and ddcor and userbox != 'keepall' else [avgfreqstep] * len(mslist)), timestep=(1 if len(h5list) != 0 and ddcor and userbox != 'keepall' else avgtimestep), \
                phaseshiftbox=phaseshiftbox, dysco=dysco, make_extract=True,
                dataincolumn=outcol, metadata_compression=metadata_compression)
        remove_column_ms(mslist, outcol) # remove SUBTRACTED_DATA to free up space
    else:  # so have have "keepall", no subtract, just a copy
        average(mslist, args=args, freqstep=[avgfreqstep] * len(mslist), timestep=avgtimestep,
                phaseshiftbox=phaseshiftbox, dysco=dysco, make_extract=True,
                dataincolumn=datacolumn, metadata_compression=metadata_compression)
        # applycal of closest direction (in multidir h5)
        
    if len(h5list) != 0 and not ddcor and userbox != 'keepall':
    # in this case we do not apply the solutions, however, the flagging information in the merged solution files need to be applied to the extracted MS to make sure that bad data is flagged
    # we apply the clostest direction in the multidir h5 into a temporary column and then remove the column afterwards so that the flags are applied but the original data is kept
    # the temporary column is called DATA_TMP and is removed at the end of this step to free up space
        for ms_id, ms in enumerate(mslist):
            applycal(os.path.basename(ms) + '.extracted', h5list[ms_id], find_closestdir=True, \
                     dysco=dysco, metadata_compression=metadata_compression, msoutcol='DATA_TMP')
            # remove DATA_TMP column to free up space
            remove_column_ms([os.path.basename(ms) + '.extracted'], 'DATA_TMP')

    
    # applycal of closest direction (in multidir h5)
    if len(h5list) != 0 and ddcor and userbox != 'keepall':
        for ms_id, ms in enumerate(mslist):
            ms = os.path.basename(ms)
            if os.path.isdir(ms + '.extracted_ddcor'):
                shutil.rmtree(ms + '.extracted_ddcor', ignore_errors=True)
                time.sleep(2)  # wait for the directory to be removed
            applycal(ms + '.extracted',h5list[ms_id], find_closestdir=True, 
                     msout=ms + '.extracted_ddcor', dysco=dysco, metadata_compression=metadata_compression)
            with table(ms + '.extracted', ack=False) as t:
                if 'WEIGHT_SPECTRUM_SOLVE' in t.colnames():  # check if WEIGHT_SPECTRUM_SOLVE is present otherwise this is not needed
                    terminal_print('Going to copy over WEIGHT_SPECTRUM_SOLVE')
                    # Make a WEIGHT_SPECTRUM from WEIGHT_SPECTRUM_SOLVE
                    with table(ms + '.extracted_ddcor', readonly=False, ack=False) as t2:
                        terminal_print('Adding WEIGHT_SPECTRUM_SOLVE')
                        addcol(t2, 'WEIGHT_SPECTRUM', 'WEIGHT_SPECTRUM_SOLVE')
                        imweights = t.getcol('WEIGHT_SPECTRUM_SOLVE')
                        t2.putcol('WEIGHT_SPECTRUM_SOLVE', imweights)
            # remove uncorrected file to save disk space
            shutil.rmtree(ms + '.extracted', ignore_errors=True)
            if avgfreqstep > 1 or avgtimestep > 1:
                average([ms + '.extracted_ddcor'], args=args, freqstep=[avgfreqstep], timestep=avgtimestep, \
                         dysco=dysco, metadata_compression=metadata_compression)
                shutil.rmtree(ms + '.extracted_ddcor', ignore_errors=True)
                os.rename(ms + '.extracted_ddcor.avg', ms + '.extracted_ddcor')            
     
    # print the imsize for the user
    if userbox is not None and userbox != 'keepall':
        terminal_print('Box size used for remove-outside-center: {} degrees'.format(boxsize))
        # round up the the nearest even integer
        imsize_to_use = int(boxsize * 3600.0 / pixsize)
        if imsize_to_use % 2 != 0:
            imsize_to_use += 1
        if imsize_to_use > imsize:
            # print in orange because this is a warning
            terminal_print('\033[33mWarning: the box size used for remove-outside-center is larger than the original image size, using original image size instead\033[0m')
            imsize_to_use = imsize
        terminal_print('Imsize to use after this extract step: {}'.format(imsize_to_use))
    elif userbox == 'keepall':
        terminal_print('No box used for remove-outside-center, entire field kept as per user request')
        terminal_print('Imsize to use after this extract step: {}'.format(imsize))
    else: # --remove-outside-center-box was not set
        terminal_print('Box size used for remove-outside-center: {} degrees'.format(boxsize))
        # round up the the nearest even integer
        imsize_to_use = int(boxsize * 3600.0 / pixsize)
        if imsize_to_use % 2 != 0:
            imsize_to_use += 1
        if imsize_to_use > imsize:
            # print in orange because this is a warning
            terminal_print('\033[33mWarning: the box size used for remove-outside-center is larger than the original image size, using original image size instead\033[0m')
            imsize_to_use = imsize    
        terminal_print('Imsize to use after this extract step: {}'.format(imsize_to_use))   
    
    # write imsize_to_use to a file so that it can be used in the next steps of the pipeline
    with open('misc/imsize_after_extract.txt', 'w') as f:
        if userbox == 'keepall':
            f.write(str(imsize))
        else:
            f.write(str(imsize_to_use))

    output_suffix = (
        '.extracted_ddcor'
        if len(h5list) != 0 and ddcor and userbox != 'keepall'
        else '.extracted'
    )
    with open('misc/extracted_ms.txt', 'w') as f:
        for ms in mslist:
            f.write(os.path.basename(ms) + output_suffix + '\n')

    # the extracted data contain a polalign correction: from DATA, from CORRECTED_DATA (solutions of
    # this run) or from the applied direction-dependent solutions
    for ms_id, ms in enumerate(mslist):
        out = os.path.basename(ms) + output_suffix
        mark = polalign_applied(ms)
        if mark is None and len(h5list) == 0 and corrected_h5list is not None and \
                os.path.isfile(corrected_h5list[ms_id]):
            mark = h5_polalign(corrected_h5list[ms_id])
        if mark is None and output_suffix == '.extracted_ddcor':
            mark = h5_polalign(h5list[ms_id])
        if mark is not None and os.path.isdir(out):
            mark_polalign_applied(out, mark)
  
    # remove templatebox.reg if it exists to clean things up
    if os.path.exists('templatebox.reg'):
        os.remove('templatebox.reg')

    # gzip model images back
    gzip_model_images(imagebasename)

    return


@_track_resource_phase("imaging")
def makeimage(mslist, imageout, pixsize, imsize, channelsout, niter=100000, robust=-0.5,
              uvtaper=None, multiscale=False, predict=True, onlypredict=False, fitsmask=None,
              idg=False, uvminim=80, fitspectralpol=3,
              restoringbeam=15, automask=2.5,
              removenegativecc=True, usewgridder=True, paralleldeconvolution=0,
              parallelgridding=1, forced_imcol=None,
              fullpol=False, selfcalcycle=None,
              uvmaxim=None, h5list=[], facetregionfile=None, squarebox=None,
              DDE_predict='WSCLEAN', DDEimaging=False,
              nosmallinversion=False,
              stack=False, disable_primarybeam_predict=False, disable_primarybeam_image=False,
              facet_beam_update_time=120,
              singlefacetpredictspeedup=True, forceimagingwithfacets=True,
              fulljones_h5_facetbeam=False, sharedfacetreads=False,
              dirtypsfonly=False, wrnnls_model=None, shift_override=None, psfonly=False,
              predict_maxms=None, dirtyonly=False):
    """
    Image Measurement Sets using WSClean or DDFacet.

    Parameters
    ----------
    mslist : list of str
        List of Measurement Sets to image.
    imageout : str
        Output image basename.
    pixsize : float
        Pixel size in arcseconds.
    imsize : int or list of int
        Image dimensions in pixels.
    channelsout : int
        Number of output channels.
    niter : int
        Number of clean iterations.
    robust : float
        Briggs robust weighting parameter.
    uvtaper : float
        Outer uv taper in arcseconds.
    multiscale : bool
        Use multiscale deconvolution.
    predict : bool
        Run predict on model.
    onlypredict : bool
        Only predict without imaging.
    fitsmask : str
        Path to FITS mask.
    idg : bool
        Use Image Domain Gridder.
    uvminim : float
        Minimum uv cut in lambda.
    fitspectralpol : int
        Fit spectral polynomial order.
    restoringbeam : str
        Restoring beam specification.
    automask : float
        Automask threshold.
    removenegativecc : bool
        Remove negative clean components.
    usewgridder : bool
        Use W-gridder.
    paralleldeconvolution : int
        Parallel deconvolution sub-image size.
    parallelgridding : int
        Parallel gridding setting.
    forced_imcol : str
        Force imaging of this data column.
    fullpol : bool
        Image all 4 polarizations.
    selfcalcycle : int
        Current self-calibration cycle number.
    uvmaxim : float
        Maximum uv cut in lambda.
    h5list : list of str
        List of H5Parm solution files.
    facetregionfile : str
        DS9 region file defining facets.
    squarebox : bool
        Use square bounding box.
    DDE_predict : str
        Predict method ('DP3' or 'WSCLEAN').
    DDEimaging : bool
        Perform DDE facet imaging.
    nosmallinversion : bool
        Disable small inversion in WSClean.
    stack : bool
        Image stacked MS.
    disable_primarybeam_predict : bool
        Disable primary beam in predict.
    disable_primarybeam_image : bool
        Disable primary beam in imaging.
    facet_beam_update_time : float
        Beam update interval for facet beam.
    singlefacetpredictspeedup : bool
        Speed up single facet predict.
    forceimagingwithfacets : bool, optional
        Force imaging with facetregionfile even if len(h5list) == 0.
    fulljones_h5_facetbeam : bool, optional
        Apply FullJones solutions in facet beam.
    sharedfacetreads : bool, optional
        Share facet visibility reads.
    dirtypsfonly : bool, optional
        Only make dirty images and PSFs, with the given weighting, uv range and tapers but without
        masks, multiscale or baseline averaging, and no predict; for the fit of WR-NNLS-CLEAN.
    wrnnls_model : numpy.ndarray or None, optional
        Positive model per output channel (--auto-wrnnls). The CLEAN is then of the data
        minus this model; the model is restored into the images and added to the CLEAN model
        before the predict.
    shift_override : str or None, optional
        WSClean -shift option for the imaging instead of the WR-NNLS grid shift (the dirty image
        and PSF of the WR-NNLS fit, centred on the brightest source).
    psfonly : bool, optional
        With ``dirtypsfonly``: make only the full-size PSF, without the direction-dependent PSF
        grid (-dd-psf-grid), for the coupling between the parts of the WR-NNLS region.
    dirtyonly : bool, optional
        With ``dirtypsfonly``: make only the dirty images, without PSF and without -dd-psf-grid (the
        WR-NNLS run that determines the grid shift needs the peak of the dirty image only).
    predict_maxms : int or None, optional
        Only for the predict-only runs without the facet loop (--remove-outside-center): maximum
        number of MSs in one WSClean predict; with more MSs the predict is run per group of MSs
        (each with its own h5parms). None predicts all MSs at once.

    Returns
    -------
    list of str or None
        Model-data column names created for prediction, or ``None`` when no
        model columns are produced.
    """
    
    # the telescopes of the MSs imaged together. A run can combine telescopes; WSClean (EveryBeam)
    # then applies the beam of each MS, which is only possible if every telescope has a beam model.
    image_telescopes = unique_telescopes(mslist)
    beam_telescopes = everybeam_telescopes(mslist)
    beam_supported = image_telescopes <= beam_telescopes
    has_lofar = 'LOFAR' in image_telescopes
    if not beam_supported and len(image_telescopes) > 1 and image_telescopes & beam_telescopes \
            and not (disable_primarybeam_image and disable_primarybeam_predict):
        terminal_print('No primary beam correction in WSClean for this combination of telescopes ('
                       + describe_telescopes(image_telescopes) + '): not all have a beam model in EveryBeam')
        logger.warning('No WSClean primary beam for telescopes ' + describe_telescopes(image_telescopes))

    if image_telescopes <= {'MeerKAT', 'GMRT'}:
        # static primary beam, this should speed up the imaging
        facet_beam_update_time = 12*3600 # set an 12 hr

    # since the addition of the -model-storage-manager the option -model-column can be used without hitting a DP3 error 
    #Related to this was that WSClean up to now uses the same storage manager (read: file) for multiple model columns. While this is 'legal', it turned out that Dp3's DDECal with those model columns as input didn't work with this (due to complicated multi-threading issues).
    if '-model-storage-manager' in subprocess.check_output(['wsclean'], text=True):
        predict_inmodelcol = True
    else:
        predict_inmodelcol = False

    # -shared-facet-reads/-writes crash in WSClean < 3.8; from 3.8 they speed up the facet predict
    wsclean_help = subprocess.check_output(['wsclean'], text=True)
    sharedfacetreads = wsclean_version() >= (3, 8) and '-shared-facet-reads' in wsclean_help \
        and '-shared-facet-writes' in wsclean_help
    # the per-facet DDE predicts can share one reordering of the MSs
    reusereorder = '-reuse-reordered' in wsclean_help and '-save-reordered' in wsclean_help
    
    if args['modelstoragemanager'] == 'stokes_i':
        modelstoragemanagerwsclean = 'stokes-i' # because WSclean uses a different name than DP3
    elif args['modelstoragemanager'] == 'sisco_stokes_i':
        modelstoragemanagerwsclean = 'sisco-stokes-i' # because WSclean uses a different name than DP3
    elif args['modelstoragemanager'] == 'sisco_diagonal':
        modelstoragemanagerwsclean = 'sisco-diagonal' # because WSclean uses a different name than DP3
    else:
        modelstoragemanagerwsclean =  args['modelstoragemanager']

    fitspectrallogpol = False  # for testing
    msliststring = ' '.join(map(str, mslist))
    if idg:
        parallelgridding = 1
    
    # update the fitsmask if user provided DS9cleanmaskregionfile-exclude
    if fitsmask is not None and args['DS9cleanmaskregionfile_exclude'] is not None:
        # make a new fitsmask with the excluded regions masked out
        # input is overwritten
        terminal_print('Updating fitsmask', fitsmask, 'with excluded regions from', args['DS9cleanmaskregionfile_exclude'])
        logging.info('Updating fitsmask {} with excluded regions from {}'.format(fitsmask, args['DS9cleanmaskregionfile_exclude']))
        mask_region(fitsmask, args['DS9cleanmaskregionfile_exclude'], fitsmask)


    # Full-resolution grid (-no-min-grid-resolution) for non-LOFAR data, and for facet imaging and facet
    # predicts: with facets, the Nyquist grid (WSClean's default) makes aliasing ghosts of bright sources in
    # the predict (also in the major cycles), compact features of ~2e-4 of the peak along the source's row
    # and column. Costs about 10% in a facet predict and nothing measurable in facet imaging.
    if image_telescopes != {'LOFAR'} or facetregionfile is not None:
        nosmallinversion = True

    #  --- DI predict only without facets ---
    # for example to subtract region of sky for the --remove-outside-center option
    if onlypredict and facetregionfile is None:
        if predict:
            if squarebox is not None:
                for model in model_images(imageout):
                    terminal_print(
                        'Model image:',
                        model,
                        'Output box mask:',
                        'fits_images/box_' + os.path.basename(model),
                    )
                    mask_region(model, squarebox, 'fits_images/box_' + os.path.basename(model))

            cmd = 'wsclean -predict '
            if args['ncpu_max_WSClean'] is not None:
                cmd += '-j ' + str(args['ncpu_max_WSClean']) + ' '
            if channelsout > 1:

                if args['fix_model_frequencies']: # Implementing model manipulation
                    freq_string, freqs = frequencies_from_models(args['wscleanskymodel']) # Get frequency info from models
                    mod_freq_string, mod_freqs = modify_freqs_from_ms(mslist, freqs, args) # Adjust models to fit incoming ms
                    #Overwrite relevant args if needed 
                    if len(glob.glob("tmp_" + args['wscleanskymodel'] + "*")) > 0:
                        args['wscleanskymodel'] = "tmp_" + args['wscleanskymodel']
                        imageout = args['wscleanskymodel']
                    channelsout = len(mod_freqs)
                    cmd += '-channel-division-frequencies ' + mod_freq_string + ' '
                
                cmd += '-channels-out ' + str(channelsout) + ' '
                if args['gapchanneldivision']:
                    cmd += '-gap-channel-division '
            if idg:
                cmd += '-gridder idg -idg-mode cpu '
                if not disable_primarybeam_predict:
                    if image_telescopes == {'LOFAR'}:
                        cmd += '-grid-with-beam -use-differential-lofar-beam '
                        cmd += '-beam-aterm-update ' + str(facet_beam_update_time) + ' '
                # cmd += '-pol iquv '
                cmd += '-pol i '
                cmd += '-padding 1.8 '
            else:
                if usewgridder:
                    cmd += '-gridder wgridder '
                    cmd += '-wgridder-accuracy ' + str(args['wgridderaccuracy']) + ' '
                    if nosmallinversion:
                        cmd += '-no-min-grid-resolution '  # '-no-small-inversion '
                if parallelgridding > 1:
                    cmd += '-parallel-gridding ' + str(parallelgridding) + ' '
            
            if args['modelstoragemanager'] is not None:
                cmd += '-model-storage-manager ' + modelstoragemanagerwsclean + ' '

            cmd += wrnnls.wsclean_shift_for_model(imageout, mslist, args.get('image_shift'))
            if squarebox is None:
                cmd += '-name ' + imageout + ' '
            else:
                cmd += '-name ' + 'fits_images/box_' + os.path.basename(imageout) + ' '
            groups = _predict_ms_groups(mslist, predict_maxms)
            for group_id, group in enumerate(groups):
                cmdgroup = cmd + ' '.join(str(mslist[i]) for i in group)
                label = 'PREDICT STEP' if len(groups) == 1 else f'PREDICT STEP (group {group_id + 1}/{len(groups)})'
                terminal_print(label + ': ', cmdgroup)
                logger.info(label + ': ' + cmdgroup)
                _run_predict_command(cmdgroup)

            # remove box_ model files to save space
            if squarebox is not None:
                for model in model_images('fits_images/box_' + os.path.basename(imageout)):
                    Path(model).unlink(missing_ok=True)
        return
    #  --- end predict only ---

    #  --- DDE-NO-FACET-LOOP CORRUPT-predict, so everything ends up in MODEL_DATA and is corrupted
    # for example for --remove-outside-center option with --DDE
    if onlypredict and facetregionfile is not None and predict and squarebox is not None:
        predict_name = imageout if squarebox == 'keepall' else 'fits_images/box_' + os.path.basename(imageout)
        # do the masking
        for model in model_images(imageout):
            if squarebox != 'keepall':
                terminal_print(
                    'Square mask region:',
                    squarebox,
                    'Model image:',
                    model,
                    'Output box mask:',
                    'fits_images/box_' + os.path.basename(model),
                )
                mask_region(model, squarebox, 'fits_images/box_' + os.path.basename(model))

            # predict with wsclean
        cmd = 'wsclean -predict '
        if args['ncpu_max_WSClean'] is not None:
            cmd += '-j ' + str(args['ncpu_max_WSClean']) + ' '
        if channelsout > 1:
            cmd += '-channels-out ' + str(channelsout) + ' '
            if args['gapchanneldivision']:
                cmd += '-gap-channel-division '
        if idg:
            cmd += '-gridder idg -idg-mode cpu '
            if not disable_primarybeam_predict:
                if image_telescopes == {'LOFAR'}:
                    cmd += '-grid-with-beam -use-differential-lofar-beam '
                    cmd += '-beam-aterm-update ' + str(facet_beam_update_time) + ' '
            # cmd += '-pol iquv '
            cmd += '-pol i '
            cmd += '-padding 1.8 '
        else:
            if usewgridder:
                cmd += '-gridder wgridder '
                cmd += '-wgridder-accuracy ' + str(args['wgridderaccuracy']) + ' '
                if nosmallinversion:
                    cmd += '-no-min-grid-resolution '  # '-no-small-inversion '
            if parallelgridding > 1:
                cmd += '-parallel-gridding ' + str(parallelgridding) + ' '

        cmd += '-facet-regions ' + facetregionfile + ' '
        if sharedfacetreads: cmd += '-shared-facet-reads -shared-facet-writes '
        if DDE_predict == 'WSCLEAN':
            label_facets_for_wsclean(facetregionfile, h5list, mslist[0])

        # full-Jones solutions (e.g. a phase difference solved on linear data) need all correlations
        if not fulljones_h5_facetbeam and not any(fulljonesparmdb(h5) for h5 in h5list):
            if not is_scalar_array_for_wsclean(h5list):
                cmd += '-diagonal-visibilities '  # different XX and YY solutions
            else:
                cmd += '-scalar-visibilities '  # scalar solutions

        # historical VLA data ('VLA', CASA importvla) get a WSClean beam only if the installed EveryBeam
        # has the classic VLA beam (everybeam_telescopes); otherwise the images are corrected afterwards
        # with the AIPS VLA beam (VLA_pbcor)
        if beam_supported:
            if not disable_primarybeam_predict:
                cmd += '-apply-facet-beam -facet-beam-update ' + str(facet_beam_update_time) + ' '
                if has_lofar: cmd += '-use-differential-lofar-beam '

        if args['modelstoragemanager'] is not None:
            cmd += '-model-storage-manager ' + modelstoragemanagerwsclean + ' '

        if DDE_predict == 'WSCLEAN' and beam_supported and not disable_primarybeam_predict:
            # -model-fpb of an image made with other facets: rescale to the facets of this predict
            predict_name = facet_beam_model_base(
                predict_name, imageout, facetregionfile,
                predict_name if squarebox != 'keepall' else
                os.path.join(os.path.dirname(imageout), 'facetbeam_' + os.path.basename(imageout)))

        cmd += wrnnls.wsclean_shift_for_model(imageout, mslist, args.get('image_shift'))
        cmd += '-name ' + predict_name + ' '

        if DDE_predict == 'WSCLEAN':
            # one h5parm per MS, so each group of MSs gets its own h5parms
            groups = _predict_ms_groups(mslist, predict_maxms)
            for group_id, group in enumerate(groups):
                cmdgroup = cmd + '-apply-facet-solutions ' + ','.join(str(h5list[i]) for i in group) \
                    + ' amplitude000,phase000 ' + ' '.join(str(mslist[i]) for i in group)
                label = 'DDE PREDICT STEP' if len(groups) == 1 else f'DDE PREDICT STEP (group {group_id + 1}/{len(groups)})'
                terminal_print(label + ': ', cmdgroup)
                logger.info(label + ': ' + cmdgroup)
                _run_predict_command(cmdgroup)
        # remove box_ model files and rescaled -model-fpb copies to save space
        if predict_name != imageout:
            for model in model_images(predict_name):
                Path(model).unlink(missing_ok=True)
        return
        #  --- NO-FACET-LOOP end DDE CORRUPT-predict only ---

    #  --- DDE-FACET-LOOP predict, so all facets are predicted  ---
    #  --- each facet gets its own model column ---
    if onlypredict and facetregionfile is not None and predict:
        # step 1 open facetregionfile
        modeldatacolumns_list = []
        r = pyregion.open(facetregionfile)
        dirofinput = os.path.dirname(facetregionfile)
        if dirofinput == '':
            dirofinput = '.'
        # These predicts apply no facet solutions. Without a beam in the predict, -model is not in sky
        # units for an image made with facet solutions (it carries WSClean's facet normalisation, the
        # mean |gain|^2 of the previous solutions), so predict from the -model-pb images instead.
        facet_beam = singlefacetpredictspeedup and beam_supported and not disable_primarybeam_predict
        predictbase = imageout
        if DDE_predict == 'WSCLEAN' and not idg and not facet_beam:
            predictbase = sky_unit_models(imageout)
        elif DDE_predict == 'WSCLEAN' and facet_beam:
            # -model-fpb of an image made with other facets: rescale to the facets of this predict
            predictbase = facet_beam_model_base(
                imageout, imageout, facetregionfile,
                os.path.join(os.path.dirname(imageout), 'facetbeam_' + os.path.basename(imageout)))
        # Every facet predict reads and reorders the same MSs; only the model region and the output
        # column differ. Reorder once (-save-reordered) and let the next facets reuse those files
        # (-reuse-reordered); the last facet lets WSClean remove them. This needs -facet-regions:
        # WSClean then zeroes the reordered model files before each predict, so no facet model leaks
        # into the next column.
        nfacets = len(r)
        reorder_tmpdir = work_path('wsclean_reorder_ddpredict')
        reuse_reorder = reusereorder and singlefacetpredictspeedup and DDE_predict == 'WSCLEAN' and nfacets > 1
        if reuse_reorder:
            shutil.rmtree(reorder_tmpdir, ignore_errors=True)  # never reuse files of an interrupted run
            os.makedirs(reorder_tmpdir)
            terminal_print('DDE predict: reordering the MSs once and reusing it for', nfacets, 'facets')
            logger.info('DDE predict: reordering the MSs once and reusing it for ' + str(nfacets) + ' facets')
        try:
            for facet_id, facet in enumerate(r):
                r[facet_id:facet_id + 1].write(dirofinput + '/facet' + str(facet_id) + '.reg')  # split facet from region file

                # step 2 mask outside of region file
                if not singlefacetpredictspeedup:  # not needed, because WSClean will do the facet cutting
                    for model in model_images(predictbase):
                        modelout = 'fits_images/facet_' + os.path.basename(model)
                        if DDE_predict == 'WSCLEAN':
                            terminal_print('Model image:', model, 'Output model:', modelout)
                            mask_region_inv(model, dirofinput + '/facet' + str(facet_id) + '.reg', modelout)

                # step 3 predict with wsclean
                cmd = 'wsclean -predict '
                if args['ncpu_max_WSClean'] is not None:
                    cmd += '-j ' + str(args['ncpu_max_WSClean']) + ' '
                if predict_inmodelcol:  # directly predict the right column name
                    cmd += '-model-column MODEL_DATA_DD' + str(facet_id) + ' '
                if args['modelstoragemanager'] is not None:
                    cmd += '-model-storage-manager ' + modelstoragemanagerwsclean + ' '
                if reuse_reorder:
                    if facet_id > 0:
                        cmd += '-reuse-reordered '
                    if facet_id < nfacets - 1:
                        cmd += '-save-reordered '
                    cmd += '-temp-dir ' + reorder_tmpdir + ' '
                # if not usewgridder and not idg:
                #  cmd += '-padding 1.8 '
                if channelsout > 1:
                    cmd += '-channels-out ' + str(channelsout) + ' '
                    if args['gapchanneldivision']:
                        cmd += '-gap-channel-division '
                if idg:
                    cmd += '-gridder idg -idg-mode cpu '
                    if not disable_primarybeam_predict:
                        if image_telescopes == {'LOFAR'}:
                            cmd += '-grid-with-beam -use-differential-lofar-beam '
                            cmd += '-beam-aterm-update ' + str(facet_beam_update_time) + ' '
                    # cmd += '-pol iquv '
                    cmd += '-pol i '
                    cmd += '-padding 1.8 '
                else:
                    if usewgridder:
                        cmd += '-gridder wgridder '
                        cmd += '-wgridder-accuracy ' + str(args['wgridderaccuracy']) + ' '
                        if nosmallinversion:
                            cmd += '-no-min-grid-resolution '  # '-no-small-inversion '
                    if parallelgridding > 1:
                        cmd += '-parallel-gridding ' + str(parallelgridding) + ' '

                # NEW CODE FOR SPEEDUP
                if singlefacetpredictspeedup:
                    cmd += '-facet-regions ' + dirofinput + '/facet' + str(facet_id) + '.reg' + ' '
                    if beam_supported:
                        if not disable_primarybeam_predict:
                            # check if -model-fpb.fits is there for image000 (in case image000 was made without facets)
                            if selfcalcycle == 0:
                                fix_fpb_images(imageout)    
                            cmd += '-apply-facet-beam -facet-beam-update ' + str(facet_beam_update_time) + ' '
                            if has_lofar: cmd += '-use-differential-lofar-beam '
                            if not fulljones_h5_facetbeam:
                                # cmd += '-diagonal-visibilities ' # different XX and YY solutions
                                cmd += '-scalar-visibilities '  # scalar solutions

                    cmd += wrnnls.wsclean_shift_for_model(predictbase, mslist, args.get('image_shift'))
                    cmd += '-name ' + predictbase + ' ' + msliststring
                else:
                    cmd += wrnnls.wsclean_shift_for_model(predictbase, mslist, args.get('image_shift'))
                    cmd += '-name facet_' + predictbase + ' ' + msliststring

                if DDE_predict == 'WSCLEAN':
                    terminal_print('DDE PREDICT STEP: ', cmd)
                    logger.info('DDE PREDICT STEP: ' + cmd)
                    _run_predict_command(cmd)

                # step 4 copy over to MODEL_DATA_DDX
                for ms in mslist:
                    cmddppp = 'DP3 msin=' + ms + ' msin.datacolumn=MODEL_DATA msout=. steps=[] '
                    cmddppp += 'msout.datacolumn=MODEL_DATA_DD' + str(facet_id)
                    if DDE_predict == 'WSCLEAN' and not predict_inmodelcol:
                        run(cmddppp)
                modeldatacolumns_list.append('MODEL_DATA_DD' + str(facet_id))
        finally:
            if reuse_reorder:  # WSClean keeps the files when a predict fails or is interrupted
                shutil.rmtree(reorder_tmpdir, ignore_errors=True)

        if predictbase != imageout:  # remove the sky-unit or rescaled copies of the model images
            for model in glob.glob(predictbase + '-*model*.fits'):
                Path(model).unlink(missing_ok=True)
        return modeldatacolumns_list
    #  --- end DDE predict only ---

    # ----- MAIN IMAGING PART ------
    for file_path in Path('.').glob(imageout + '-*.fits'):
        file_path.unlink(missing_ok=True)
    imcol = 'CORRECTED_DATA'
    # check for all ms in mslist
    # situation can be that only some ms have CORRECTED_DATA based on what happens in the beamcor
    # so some ms can have a beam correction and others not
    # for example because of different directions where the beam was applied
    for ms in mslist:
        t = table(ms, readonly=True, ack=False)
        colnames = t.colnames()
        if 'CORRECTED_DATA' not in colnames:  # for first imaging run
            imcol = 'DATA'
        t.close()
    
    # if set explicitly by user override
    if forced_imcol is not None:
        imcol = forced_imcol

    baselineav = str(1.5e3 * 60000. * 2. * np.pi * 1.5 / (24. * 60. * 60 * float(imsize)))

    if args['imager'] == 'WSCLEAN':
        cmd = 'wsclean '
        if args['ncpu_max_WSClean'] is not None:
            cmd += '-j ' + str(args['ncpu_max_WSClean']) + ' '
        cmd += '-no-update-model-required '
        cmd += '-minuv-l ' + str(uvminim) + ' '
        if uvmaxim is not None:
            cmd += '-maxuv-l ' + str(uvmaxim) + ' '
        cmd += '-size ' + str(int(imsize)) + ' ' + str(int(imsize)) + ' -reorder '
        if type(robust) is not str:
            cmd += '-weight briggs ' + str(robust)
        else:
            cmd += '-weight ' + str(robust)
        # cmd += ' -clean-border 1 ' # not needed anymore for WSCleand
        cmd += ' -parallel-reordering 4 '
        # -weighting-rank-filter 3 -fit-beam
        cmd += '-mgain ' + str(args['mgain']) + ' -data-column ' + imcol + ' '
        # if not usewgridder and not idg:
        #  cmd += '-padding 1.4 '
        if channelsout > 1:
            if args['fix_model_frequencies']: # Implementing model manipulation
                freq_string, freqs = frequencies_from_models(args['wscleanskymodel']) # Get frequency info from models
                mod_freq_string, mod_freqs = modify_freqs_from_ms(mslist, freqs, args) # Adjust models to fit incoming ms
                #Overwrite relevant args
                if len(glob.glob("tmp_" + args['wscleanskymodel'] + "*")) > 0:
                    args['wscleanskymodel'] = "tmp_" + args['wscleanskymodel']
                    imageout = args['wscleanskymodel']
                channelsout = len(mod_freqs)
                cmd += '-channel-division-frequencies ' + mod_freq_string + ' '
            cmd += ' -join-channels -channels-out ' + str(channelsout) + ' '
            if args['gapchanneldivision']:
                cmd += '-gap-channel-division '
        if paralleldeconvolution > 0:
            cmd += '-parallel-deconvolution ' + str(paralleldeconvolution) + ' '
        if parallelgridding > 1:
            cmd += '-parallel-gridding ' + str(parallelgridding) + ' '
        if args['deconvolutionchannels'] > 0 and channelsout > 1:
            cmd += '-deconvolution-channels ' + str(args['deconvolutionchannels']) + ' '
        if automask > 0.5 and not dirtypsfonly:
            cmd += '-auto-mask ' + str(automask) + ' -auto-threshold 0.5 '  # to avoid automask 0
        if args['localrmswindow'] > 0 and not dirtypsfonly:
            cmd += '-local-rms-window ' + str(args['localrmswindow']) + ' '

        if args['ddpsfgrid'] is not None and not psfonly and not dirtyonly:
            cmd += '-dd-psf-grid ' + str(args['ddpsfgrid']) + ' ' + str(args['ddpsfgrid']) + ' '

        if multiscale and not dirtypsfonly:
            # cmd += '-multiscale '+' -multiscale-scales 0,4,8,16,32,64 -multiscale-scale-bias 0.6 '
            # cmd += '-multiscale '+' -multiscale-scales 0,6,12,16,24,32,42,64,72,128,180,256,380,512,650 '
            cmd += '-multiscale '
            cmd += '-multiscale-scale-bias ' + str(args['multiscalescalebias']) + ' '
            if args['multiscalemaxscales'] == 0:
                cmd += '-multiscale-max-scales ' + str(int(np.rint(np.log2(float(imsize)) - 3))) + ' '
            else:  # use value set by user
                cmd += '-multiscale-max-scales ' + str(int(args['multiscalemaxscales'])) + ' '
        if fitsmask is not None and fitsmask != 'nofitsmask' and not dirtypsfonly:
            if os.path.isfile(fitsmask):
                shape = get_image_size(fitsmask)
                if (shape[0] == int(imsize)) and (shape[1] == int(imsize)): # to allow for a restart with different imsize
                    cmd += '-fits-mask ' + fitsmask + ' '
            else:
                terminal_print('fitsmask: ', fitsmask, 'does not exist')
                raise Exception('fitsmask does not exist')
        if uvtaper is None and args['tapergaussian'] is not None:  # an explicit uvtaper (ILT 1.2" image) wins
            uvtaper = str(args['tapergaussian']) + 'asec'
        if uvtaper is not None:
            cmd += '-taper-gaussian ' + uvtaper + ' '
        if args['taperinnertukey'] is not None:
            cmd += '-taper-inner-tukey ' + str(args['taperinnertukey']) + ' '
        if args['tapertukey'] is not None and uvmaxim is not None:  # WSClean applies it inside -maxuv-l
            cmd += '-taper-tukey ' + str(args['tapertukey']) + ' '
        if dirtypsfonly and not dirtyonly:
            cmd += '-make-psf-only ' if psfonly else '-make-psf '

        if (fitspectralpol > 0) and not (fullpol):
            cmd += '-save-source-list '

        if (fitspectralpol > 0) and (channelsout > 1) and not (fullpol):
            if fitspectrallogpol:
                cmd += '-fit-spectral-log-pol ' + str(fitspectralpol) + ' '
            else:
                cmd += '-fit-spectral-pol ' + str(fitspectralpol) + ' '
        if idg:
            cmd += '-gridder idg -idg-mode cpu '
            if not disable_primarybeam_image:
                if image_telescopes == {'LOFAR'}:
                    cmd += '-grid-with-beam -use-differential-lofar-beam '
                    cmd += '-beam-aterm-update ' + str(facet_beam_update_time) + ' '
            # cmd += '-pol iquv -link-polarizations i '
            cmd += '-pol i '
            cmd += '-padding 1.4 '
        else:
            if fullpol:
                cmd += '-pol iquv -join-polarizations '
            else:
                cmd += '-pol i '
            if len(h5list) == 0 and not args['groupms_h5facetspeedup'] and not dirtypsfonly:  # only use baseline-averaging if there are no h5 facet-solutions
                # if not forceimagingwithfacets:
                if facetregionfile is None: # do not allow baseline-averaging with facets
                    # facet imaging works with  baseline-averaging but is very slow/inefficient there is no speedup, rather an order of magnitude slow down
                    cmd += '-baseline-averaging ' + baselineav + ' '
            if usewgridder:
                cmd += '-gridder wgridder '
                # the fit of WR-NNLS-CLEAN needs a more accurate dirty image and PSF
                wgridderaccuracy = min(args['wgridderaccuracy'], 1e-5) if dirtypsfonly else args['wgridderaccuracy']
                cmd += '-wgridder-accuracy ' + str(wgridderaccuracy) + ' '
                if nosmallinversion:
                    cmd += '-no-min-grid-resolution '  # '-no-small-inversion '

        if len(h5list) > 0:
            cmd += '-facet-regions ' + facetregionfile + ' '
            if sharedfacetreads: cmd += '-shared-facet-reads -shared-facet-writes '
            if args['groupms_h5facetspeedup'] and len(mslist) > 1:
                mslist_concat, h5list_concat = concat_ms_wsclean_facetimaging(mslist, h5list=h5list, concatms=selfcalcycle is not None and ((selfcalcycle+1 in args['aoflagger_correcteddata_selfcalcycle_list']) or (selfcalcycle+1 in args['aoflagger_residualdata_selfcalcycle_list'])))
                cmd += '-apply-facet-solutions ' + ','.join(map(str, h5list_concat)) + ' '
                cmd += ' amplitude000,phase000 '
                label_facets_for_wsclean(facetregionfile, h5list_concat, mslist_concat[0])
            else:
                cmd += '-apply-facet-solutions ' + ','.join(map(str, h5list)) + ' amplitude000,phase000 '
                label_facets_for_wsclean(facetregionfile, h5list, mslist[0])

            # full-pol and full-Jones solutions (e.g. a phase difference solved on linear data) need all correlations
            if not fulljones_h5_facetbeam and not fullpol and not any(fulljonesparmdb(h5) for h5 in h5list):
                if not is_scalar_array_for_wsclean(h5list):
                    cmd += '-diagonal-visibilities '  # different XX and YY solutions
                else:
                    cmd += '-scalar-visibilities '  # scalar solutions

            if beam_supported:
                if not disable_primarybeam_image:
                    cmd += '-apply-facet-beam -facet-beam-update ' + str(facet_beam_update_time) + ' '
                    if has_lofar: cmd += '-use-differential-lofar-beam '
        elif forceimagingwithfacets and facetregionfile is not None:  # so h5list is zero, but we still want facet imaging
            if args['groupms_h5facetspeedup'] and len(mslist) > 1:
                mslist_concat, h5list_concat_tmp = concat_ms_wsclean_facetimaging(mslist, concatms=selfcalcycle is not None and ((selfcalcycle+1 in args['aoflagger_correcteddata_selfcalcycle_list']) or (selfcalcycle+1 in args['aoflagger_residualdata_selfcalcycle_list'])))
            cmd += '-facet-regions ' + facetregionfile + ' '
            if sharedfacetreads: cmd += '-shared-facet-reads -shared-facet-writes '
            if beam_supported and not disable_primarybeam_image:
                cmd += '-apply-facet-beam -facet-beam-update ' + str(facet_beam_update_time) + ' '
                if has_lofar: cmd += '-use-differential-lofar-beam '
                if not fulljones_h5_facetbeam and not fullpol:  # full-pol needs all correlations
                    # cmd += '-diagonal-visibilities ' # different XX and YY solutions
                    cmd += '-scalar-visibilities '  # scalar solutions
        else:
            if beam_supported and has_lofar and not idg:
                # no beam for phased-up LOFAR stations (superstation)
                if not any(check_phaseup_station(ms) for ms in mslist if telescope_of(ms) == 'LOFAR'):
                    if not disable_primarybeam_image:
                        cmd += '-apply-primary-beam -use-differential-lofar-beam '
                        cmd += '-facet-beam-update ' + str(facet_beam_update_time) + ' '
            elif beam_supported and not idg and not disable_primarybeam_image:
                cmd += '-apply-primary-beam '


        if shift_override:  # WR-NNLS fit: dirty image and PSF centred on the brightest source
            cmd += shift_override
        elif args.get('image_shift'):  # WR-NNLS: brightest compact source on a pixel centre
            cmd += args['image_shift']
        cmd += '-name ' + imageout + ' -scale ' + str(pixsize) + 'arcsec '
        if not dirtypsfonly and not psfonly and niter > 0:  # --auto-niter after a restart: keep or reset the earlier run's niter
            niter = restart_settings_check(cmd, imageout, selfcalcycle, niter, args)
        nmiter = args['nmiter']
        if isinstance(nmiter, list):  # one value per self-calibration cycle, the last one for later cycles
            nmiter = nmiter[min(selfcalcycle, len(nmiter) - 1)] if selfcalcycle is not None else nmiter[-1]
        # keep the visibilities in memory instead of reordering to disk if they fit on this node;
        # off by default; 'auto' only for a WSClean version in which -in-memory is known to be faster
        inmemory_mode = str(args.get('wsclean_in_memory', 'False'))
        if inmemory_mode == 'auto' and not in_memory_verified(wsclean_version()):
            logger.info('WSClean -in-memory: no (not known to be faster for this WSClean version)')
        if '-in-memory' in wsclean_help and (inmemory_mode == 'True' or (
                inmemory_mode == 'auto' and in_memory_verified(wsclean_version()))):
            imaging_mslist = mslist_concat if (args['groupms_h5facetspeedup'] and len(mslist) > 1
                                               and facetregionfile is not None) else mslist
            ddpsf_count = int(args['ddpsfgrid']) ** 2 if '-dd-psf-grid' in cmd and args['ddpsfgrid'] else 1
            inmemory, inmemory_msg = decide_in_memory(
                inmemory_mode, cmd, imaging_mslist, imsize, channelsout,
                parallel_gridding=parallelgridding, ddpsf_count=ddpsf_count, parallel_reordering=4,
                user_limit_gb=args.get('max_memory_GB'))
            logger.info(inmemory_msg)
            if inmemory:
                cmd += '-in-memory '
        if args['groupms_h5facetspeedup'] and len(mslist) > 1 and facetregionfile is not None:
            imaging_msstring = ' '.join(map(str, mslist_concat))
        else:
            imaging_msstring = msliststring
        # Full-pol: WSClean deconvolves in Faraday depth (-rm-deconvolution) only with -pol QU, so
        # Stokes I/V and Q/U are imaged in two runs with the same name (same output file names as IQUV).
        # Not with -multiscale and -parallel-deconvolution together: WSClean 3.8 hangs in -rm-deconvolution then.
        # Not with a primary-beam correction in WSClean: it needs all four polarisations in one run.
        polruns = [(cmd, imageout)]
        if fullpol and '-pol iquv -join-polarizations ' in cmd and channelsout > 1 \
                and polalign_rm_deconvolution_available() \
                and not ('-multiscale ' in cmd and '-parallel-deconvolution ' in cmd) \
                and not any(opt in cmd for opt in ('-apply-primary-beam', '-apply-facet-beam', '-grid-with-beam')):
            polruns = [(cmd.replace('-pol iquv ', '-pol iv '), imageout),
                       (cmd.replace('-pol iquv -join-polarizations ',
                                    '-pol qu -join-polarizations -squared-channel-joining -rm-deconvolution '),
                        imageout + '-QU')]
        for polcmd, logname in polruns:
            fullcmd = polcmd + ' -nmiter ' + str(nmiter) + ' -niter ' + str(niter) + ' ' + imaging_msstring
            terminal_print('WSCLEAN IMAGING: ', fullcmd)
            logger.info('WSCLEAN IMAGING: ' + fullcmd)
            run(fullcmd, logfile=None if dirtypsfonly else wsclean_logfile(logname))

        if dirtypsfonly:  # dirty images and PSFs for WR-NNLS-CLEAN fit, nothing else to do
            return None

        # the facets of a facet-beam image, for predicts with other facets (facet_beam_model_base)
        record_facet_layout(imageout, facetregionfile if ('-facet-regions ' in cmd and '-apply-facet-beam ' in cmd)
                            else None)

        clean_up_images(imageout)

        # WR-NNLS: add the restored positive model to the images of the core-subtracted CLEAN
        if wrnnls_model is not None:
            wrnnls.restore_wrnnls_images(imageout, channelsout, wrnnls_model)

        # do manual pbcor for MeerKAT/GMRT/VLA images if -applybeam or -apply-facet-beam was not used.
        # Only possible if all MSs share one correction (e.g. VLA + EVLA); an image that combines
        # telescopes with different primary beams cannot be corrected with one beam.
        pbcor_name = pbcor_function_name(image_telescopes)
        if '-apply-facet-beam' not in cmd and '-apply-primary-beam' not in cmd and \
                pbcor_name is None and len(image_telescopes) > 1:
            terminal_print('No manual primary beam correction for an image that combines '
                           + describe_telescopes(image_telescopes))
        if pbcor_name is not None:
            if '-apply-facet-beam' not in cmd and '-apply-primary-beam' not in cmd:
                terminal_print('Doing manual primary beam correction for the ' + describe_telescopes(image_telescopes) + ' image')
                pbcor = {'MeerKAT_pbcor': MeerKAT_pbcor, 'uGMRT_pbcor': uGMRT_pbcor, 'VLA_pbcor': VLA_pbcor}[pbcor_name]
                if os.path.isfile(imageout + '-MFS-image-pb.fits'):
                    suffixes = ['image-pb']
                else:  # so this must be a run without facets
                    suffixes = ['I-image', 'Q-image', 'U-image', 'V-image'] if fullpol else ['image']
                for suffix in suffixes:
                    # WSClean writes <name>-MFS-<suffix>.fits, or <name>-<suffix>.fits for a single output channel
                    infile = imageout + '-MFS-' + suffix + '.fits'
                    if not os.path.isfile(infile) and os.path.isfile(imageout + '-' + suffix + '.fits'):
                        infile = imageout + '-' + suffix + '.fits'
                    outfile = infile.replace('-image-pb.fits', '-image-manualpb.fits') if suffix == 'image-pb' \
                        else infile.replace('-image.fits', '-image-manualpb.fits')
                    pbcor(infile, outfile, ms=mslist[0])

        # write info about how the primary beam correction was done to the FITS header and processing history
        write_processing_history(' '.join(map(str, sys.argv)), facetselfcal_version, imageout)
        write_primarybeam_info(cmd, imageout, telescope=image_telescopes)
        
        # REMOVE nagetive model components, these are artifacts (only for Stokes I)
        if removenegativecc:
            removenegativefrommodel(model_images(imageout))

        # Remove NaNs from array (can happen if certain channels from channels-out are flagged, or from -apply-facet-beam far into the sidelobes)
        removeneNaNfrommodel(model_images(imageout))

        # WR-NNLS: add the positive model to the CLEAN model (for the predicts)
        if wrnnls_model is not None:
            wrnnls.combine_wrnnls_models(imageout, channelsout, wrnnls_model)

        # Check is anything was cleaned. If not, stop the selfcal to avoid obscure errors later
        model_allzero = checkforzerocleancomponents(model_images(imageout))
        if model_allzero:
            logger.error("All channel maps models were zero: Stopping the selfcal")
            terminal_print("All channel maps models were zero: Stopping the selfcal")
            sys.exit(1)

        if predict and len(h5list) == 0 and not DDEimaging:
            # We check for DDEimaging to avoid a predict for image000 in a --DDE run
            # because at that moment there is no h5list yet, avoiding an unnecessary DI-type predict
            cmd = 'wsclean -predict '  # -size '
            if args['ncpu_max_WSClean'] is not None:
                cmd += '-j ' + str(args['ncpu_max_WSClean']) + ' '
            if channelsout > 1:
                if args['fix_model_frequencies']: # Implementing model manipulation
                    freq_string, freqs = frequencies_from_models(args['wscleanskymodel']) # Get frequency info from models
                    mod_freq_string, mod_freqs = modify_freqs_from_ms(mslist, freqs, args) # Adjust models to fit incoming ms
                    #Overwrite relevant args
                    if len(glob.glob("tmp_" + args['wscleanskymodel'] + "*")) > 0:
                        args['wscleanskymodel'] = "tmp_" + args['wscleanskymodel']
                        imageout = args['wscleanskymodel']
                    channelsout = len(mod_freqs)
                    cmd += '-channel-division-frequencies ' + mod_freq_string + ' '

                cmd += '-channels-out ' + str(channelsout) + ' '
                if args['gapchanneldivision']:
                    cmd += '-gap-channel-division '
            if idg:
                cmd += '-gridder idg -idg-mode cpu '
                if image_telescopes == {'LOFAR'}:
                    if not disable_primarybeam_predict:
                        cmd += '-grid-with-beam -use-differential-lofar-beam '
                        cmd += '-beam-aterm-update ' + str(facet_beam_update_time) + ' '
                # cmd += '-pol iquv '
                cmd += '-pol i '
                cmd += '-padding 1.8 '
            else:
                if usewgridder:
                    cmd += '-gridder wgridder '
                    cmd += '-wgridder-accuracy ' + str(args['wgridderaccuracy']) + ' '
                    if nosmallinversion:
                        cmd += '-no-min-grid-resolution '  # '-no-small-inversion '
                if parallelgridding > 1:
                    cmd += '-parallel-gridding ' + str(parallelgridding) + ' '

                # Needs multi-col predict
                # if h5 is not None:
                #     cmd += '-facet-regions ' + facetregionfile + ' '
                #     cmd += '-apply-facet-solutions ' + h5 + ' amplitude000,phase000 '
                #     if image_telescopes == {'LOFAR'}:
                #         cmd += '-apply-facet-beam -facet-beam-update 600 -use-differential-lofar-beam '
                #         cmd += '-diagonal-solutions '
                if args['modelstoragemanager'] is not None:
                    cmd += '-model-storage-manager ' + modelstoragemanagerwsclean + ' '

                cmd += wrnnls.wsclean_shift_for_model(imageout, mslist, args.get('image_shift'))
                cmd += '-name ' + imageout + ' -scale ' + str(pixsize) + 'arcsec ' + msliststring
                terminal_print('PREDICT STEP: ', cmd)
                logger.info('PREDICT STEP: ' + cmd)
                _run_predict_command(cmd)

        if args['imager'] == 'DDFACET':
            makemslist(mslist)
            # restoringbeam = '15'
            cmd = 'DDF.py --Data-MS=mslist.txt --Deconv-PeakFactor=0.001 --Data-ColName=' + imcol + ' ' + \
                  '--Parallel-NCPU=32 --Output-Mode=Clean --Deconv-CycleFactor=0 ' + \
                  '--Deconv-MaxMinorIter=' + str(niter) + ' --Deconv-MaxMajorIter=5 ' + \
                  '--Deconv-Mode=SSD --Weight-Robust=' + str(robust) + ' --Image-NPix=' + str(int(imsize)) + ' ' + \
                  '--CF-wmax=50000 --CF-Nw=100 --Beam-Model=None --Beam-LOFARBeamMode=A --Beam-NBand=1 ' + \
                  '--Output-Also=onNeds --Image-Cell=' + str(pixsize) + ' --Facets-NFacets=1 --Freq-NDegridBand=1 ' + \
                  '--Deconv-RMSFactor=3.0 --Deconv-FluxThreshold=0.0 --Data-Sort=1 --Cache-Dir=. --Freq-NBand=2 ' + \
                  '--GAClean-MinSizeInit=10 --Facets-DiamMax=1.5 --Facets-DiamMin=0.1 ' + \
                  '--Cache-Dirty=auto --Weight-ColName=WEIGHT_SPECTRUM --Output-Name=' + imageout + ' ' + \
                  '--Comp-BDAMode=1 --DDESolutions-DDModeGrid=AP --DDESolutions-DDModeDeGrid=AP --Cache-Reset=1 ' + \
                  '--RIME-ForwardMode=BDA-degrid --Predict-ColName=MODEL_DATA --Selection-UVRange=[0.1,2000.] ' + \
                  '--Output-RestoringBeam=' + str(restoringbeam) + ' --Mask-SigTh=5.0 '
            if fitsmask is not None and fitsmask != 'nofitsmask':
                cmd += '--Mask-External=' + fitsmask + ' --Mask-Auto=0 '
            else:
                cmd += '--Mask-Auto=1 '

            terminal_print('Command:', cmd)
            run(cmd)


# print getdeclinationms('1E216.dysco.sub.shift.avg.weights.set0.ms')


# to remove H5/h5 and other files out of a wildcard selection if needed


def default_uvmin(telescope, freq, LBA, longbaseline):
    """
    Default inner uv-cut (in lambda) for the solves.

    Parameters
    ----------
    telescope : str
        Telescope name.
    freq : float
        Central frequency in Hz.
    LBA : bool
        LOFAR LBA data.
    longbaseline : bool
        LOFAR data with international stations.

    Returns
    -------
    float
        uvmin in lambda.
    """
    if longbaseline:
        return 20000.
    if LBA:
        return 80. if freq >= 40e6 else 60.
    if telescope in ['EVLA', 'VLA']:
        return 1.  # assume we can use all baselines
    if telescope == 'MWA':
        return 250.
    return 350.


def solve_uvmin(ms, soltypenumber):
    """
    Inner uv-cut (in lambda) of one solve on one MS: the --uvmin value of the solve (a single value
    or its list entry), else the default for the telescope of the MS (which --auto and
    --update-uvmin may have changed).

    Parameters
    ----------
    ms : str
        Measurement Set.
    soltypenumber : int
        Index of the solve in --soltype-list.

    Returns
    -------
    float
        uvmin in lambda.
    """
    value = per_solve_value(args['uvmin'], soltypenumber)
    if value is not None:
        return value
    return args['uvmin_per_telescope'][telescope_of(ms)]


def solve_uvmax(soltypenumber):
    """
    Outer uv-cut (in lambda) of one solve: the --uvmax value of the solve (a single value or its
    list entry), or None for no outer cut.

    Parameters
    ----------
    soltypenumber : int
        Index of the solve in --soltype-list.

    Returns
    -------
    float or None
        uvmax in lambda.
    """
    return per_solve_value(args['uvmax'], soltypenumber)


def default_pixelscale(telescope, freq, LBA, longbaseline, vla_configuration=None):
    """
    Default pixel scale for imaging the data of one telescope.

    Parameters
    ----------
    telescope : str
        Telescope name.
    freq : float
        Central frequency in Hz.
    LBA : bool
        LOFAR LBA data.
    longbaseline : bool
        LOFAR data with international stations.
    vla_configuration : str or None
        VLA array configuration ('A', 'B', 'C' or 'D'), needed for the VLA and EVLA.

    Returns
    -------
    float or None
        Pixel scale in arcsec, or None if it cannot be determined.
    """
    if telescope == 'LOFAR':
        if LBA:
            return 0.08 if longbaseline else np.rint(3.0 * 54e6 / freq)
        return 0.04 if longbaseline else 1.5
    if telescope == 'MeerKAT':
        if freq < 1e9:  # UHF-band
            return 1.8
        elif freq < 2e9:  # L-band
            return 1.
        elif freq < 4e9:  # S-band
            return 0.5
        return None
    if telescope == 'ASKAP':
        if freq < 1e9:  # UHF-band
            return 2.0
        elif freq < 1.4e9:  # L-band-low
            return 1.5
        elif freq < 2.0e9:  # L-band-high
            return 1.0
        return None
    if telescope == 'GMRT':
        if freq < 250e6:  # band2
            return 3.0
        elif freq >= 250e6 and freq < 500e6:  # band3
            return 1.25
        elif freq >= 500e6 and freq < 1e9:  # band4
            return 0.75
        return 0.35  # band5
    if telescope in ['EVLA', 'VLA']:
        # get the configuration
        res_factor = {'A': 1.0, 'B': 3.0, 'C': 9.0, 'D': 27.0}[vla_configuration]
        if freq > 50e6 and freq < 100e6:  # 4-band, 74 MHz centre
            return 6.0*res_factor
        elif freq > 200e6 and freq < 500e6:  # P-band, 350 MHz centre
            return 1.3*res_factor
        elif freq > 1e9 and freq < 2e9:  # L-band, 1.5 GHz centre
            return 0.3*res_factor
        elif freq >= 2e9 and freq < 4e9:  # S-band, 3.0 GHz centre
            return 0.15*res_factor
        elif freq >= 4e9 and freq < 8e9:  # C-band, 6.0 GHz centre
            return 0.075*res_factor
        elif freq >= 8e9 and freq < 12e9:  # X-band, 10 GHz centre
            return 0.045*res_factor
        elif freq >= 12e9 and freq < 18e9:  # Ku-band, 15 GHz centre
            return 0.03*res_factor
        elif freq >= 18e9 and freq < 26e9:  # K-band, 22 GHz centre
            return 0.020*res_factor
        elif freq >= 26e9 and freq < 40e9:  # Ka-band, 33 GHz centre
            return 0.014*res_factor
        elif freq >= 40e9 and freq < 50e9:  # Q-band, 45 GHz centre
            return 0.01*res_factor
        return None
    return None


def default_pixelscales_per_ms(mslist, LBA, longbaseline):
    """
    Default pixel scale of each MS, from its own telescope and central frequency.

    Parameters
    ----------
    mslist : list of str
        The MSs of the run.
    LBA : bool
        LOFAR LBA data.
    longbaseline : bool
        LOFAR data with international stations.

    Returns
    -------
    dict
        Telescope -> {central frequency in MHz: pixel scale in arcsec, or None if it cannot be
        determined}. The VLA configuration is taken from all MSs of the VLA.
    """
    pixelscales = {}
    for tel, group in group_by_telescope(mslist).items():
        vla_configuration = get_vla_maxconfiguration(group) if tel in ['EVLA', 'VLA'] else None
        for ms in group:
            ms_freq = float(np.median(get_frequencies_from_ms(ms)))
            pixelscales.setdefault(tel, {})[round(ms_freq / 1e6, 1)] = \
                default_pixelscale(tel, ms_freq, LBA, longbaseline, vla_configuration)
    return pixelscales


# default Briggs robust of a run that combines telescopes, or bands of one telescope
MULTIBAND_ROBUST = -0.5


def default_robust(telescope, freq):
    """
    Default Briggs robust weighting for the data of one telescope.

    Parameters
    ----------
    telescope : str
        Telescope name.
    freq : float
        Central frequency in Hz.

    Returns
    -------
    float
        Briggs robust value.
    """
    if telescope == 'LOFAR':
        return -0.5
    if telescope == 'MeerKAT':
        return 0.0 if freq > 1.7e9 else -0.5  # S-band: 0.0
    if telescope == 'ASKAP':
        return -0.5
    if telescope == 'GMRT':
        return -0.0
    if telescope in ['EVLA', 'VLA']:
        return 0.0
    if telescope == 'MWA':
        return -0.5
    return 0.0


def add_auto_polalign(mslist, freq, telescope, log=True):
    """
    --auto (MeerKAT DI): add soltype polalign as the last solve when the data allow it (see
    --auto-polalign and submods/polalign_run.auto_blocker). Called after the --auto solve lists and
    --stop are set; sets args['polalign_auto_added'].

    Parameters
    ----------
    mslist : list of str
        Measurement Sets.
    freq : float
        Central frequency (Hz).
    telescope : str or None
        Telescope of the run.
    log : bool, optional
        Write the decision to the log and terminal (False for the preview of the settings).
    """
    args['polalign_auto_added'] = False
    if args['auto_polalign'] is False:
        return
    solint = polalign_auto_solint(freq, [b - a for a, b in (polalign_time_range(ms) for ms in mslist)])
    reason = polalign_auto_blocker(args, mslist, freq, telescope, polalign_hpbw(mslist), solint,
                                   forced=args['auto_polalign'] is True)
    if reason is not None:
        if log:
            message = 'polalign (polarisation-angle alignment) not added by --auto: ' + reason
            logger.info(message)
            # shown for --meerkatcal outputs, for which it would be expected, or when asked for
            if args['auto_polalign'] is True or all(meerkatcal_applied(ms) for ms in mslist):
                terminal_print(message)
        return
    # the --auto lists have one entry per soltype; polalign is the last solve
    nsol = len(args['soltype_list'])
    args['soltype_list'] = args['soltype_list'] + ['polalign']
    args['soltypecycles_list'] = args['soltypecycles_list'] + [polalign_last_cycles_start(args['stop'], 0, 999)]
    args['solint_list'] = args['solint_list'] + [solint]
    args['smoothnessconstraint_list'] = args['smoothnessconstraint_list'] + [0.0]
    args['resetsols_list'] = args['resetsols_list'] + [None]
    if len(args['nchan_list']) == nsol:
        args['nchan_list'] = args['nchan_list'] + [1]
    args['polalign_auto_added'] = True
    if log:
        message = ('--auto: polalign (polarisation-angle alignment) added as the last solve, solution interval '
                   + solint + ', in the last 2 cycles (from cycle ' + str(args['soltypecycles_list'][-1])
                   + ' with --stop ' + str(args['stop']) + ')')
        logger.info(message)
        terminal_print(message)


def update_auto_polalign_start(selfcalcycle, mslist, soltypecycles_list):
    """
    --auto polalign: keep it in the last two cycles when --stop changed (high dynamic range data,
    misc/stop request), as long as it has not been solved yet. Called before the solves of a cycle.

    Parameters
    ----------
    selfcalcycle : int
        Current cycle.
    mslist : list of str
        Measurement Sets.
    soltypecycles_list : list
        Start cycle per soltype and MS (updated in place).
    """
    if not args.get('polalign_auto_added') or 'polalign' not in args['soltype_list']:
        return
    k = args['soltype_list'].index('polalign')
    current = min(soltypecycles_list[k][ms_id] for ms_id in range(len(mslist)))
    start = polalign_last_cycles_start(args['stop'], selfcalcycle, current)
    if start != current:
        message = ('polalign (--auto): first polalign cycle %d instead of %d (--stop %d)'
                   % (start, current, args['stop']))
        logger.info(message)
        terminal_print(message)
        for ms_id in range(len(mslist)):
            soltypecycles_list[k][ms_id] = start


def basicsetup(mslist, spectral_window_metadata=None, create_directories=True):
    """
    Perform basic setup and metadata checks for input MSs.

    Parameters
    ----------
    mslist : list
        Measurement Set paths.

    Returns
    -------
    None
        Setup state is recorded in the workflow context.
    """
    
    if create_directories:
        os.makedirs('losoto_parsets', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
        os.makedirs('facet_regions', exist_ok=True)
        os.makedirs('directions', exist_ok=True)
        os.makedirs('h5_solutions', exist_ok=True)
        os.makedirs('fits_images', exist_ok=True)
        os.makedirs('clean_masks', exist_ok=True)
        os.makedirs('errormaps_dd', exist_ok=True)
        os.makedirs('misc', exist_ok=True)

    if args['compute_weightspectrum']:
        args['createresidualdatacolumn'] = True  # force creation of residual data column if weight spectrum is computed

    # a run can combine MSs from different telescopes; the defaults below are then derived per
    # telescope (from the MSs of that telescope) and combined. telescope is None for such a run, so
    # the single-telescope presets (auto modes, which inputchecker refuses for a mixed run) are skipped.
    telescopes = unique_telescopes(mslist)
    telescope = single_telescope(mslist)
    mixed_telescopes = len(telescopes) > 1
    lofar_mslist = mslist_of_telescope(mslist, 'LOFAR')

    longbaseline = checklongbaseline(lofar_mslist[0]) if len(lofar_mslist) > 0 else False
    if args['removeinternational']:
        terminal_print('Forcing longbaseline to False as --removeinternational has been specified')
        longbaseline = False
        # Determine HBA or LBA
    if spectral_window_metadata is None:
        t = table(mslist[0] + '::SPECTRAL_WINDOW', ack=False)
        freqs = t.getcol('CHAN_FREQ')[0]
        chan_width = np.median(t.getcol('CHAN_WIDTH')[0])
        t.close()
    else:
        freqs, chan_widths = spectral_window_metadata
        chan_width = np.median(chan_widths)
    freq = np.median(freqs)

    # central frequency per telescope (of its first MS, as freq is for the first MS of the run)
    freq_telescope = {tel: (freq if group[0] == mslist[0] else np.median(get_frequencies_from_ms(group[0])))
                      for tel, group in group_by_telescope(mslist).items()}

    if args['multiscale'] is not None:
        # do not allow update_multiscale to be set automatically further below if multiscale is specified
        args['update_multiscale'] = False
   
    if 'LOFAR' in telescopes:
        if freq_telescope['LOFAR'] < 100e6:
            LBA = True
            HBAorLBA = 'LBA'
        else:
            LBA = False
            HBAorLBA = 'HBA'
    else:
        HBAorLBA = 'other'
        LBA = False
        HBA = False

    if args['DDE']: args['forwidefield'] = True  # force widefield imaging if DDE

    if telescope != 'LOFAR':
        args['noarchive'] = True  # force noarchive for these telescopes (and for a mixed-telescope run)

    # set some default values if not provided
    # the inner uv-cut of the solves without a --uvmin value, per telescope (each MS gets the default
    # of its telescope, see solve_uvmin); --auto and --update-uvmin change only this default
    if not mixed_telescopes:
        args['uvmin_per_telescope'] = {telescope: default_uvmin(telescope, freq, LBA, longbaseline)}
    else:
        args['uvmin_per_telescope'] = {tel: default_uvmin(tel, freq_telescope[tel], LBA and tel == 'LOFAR',
                                                          longbaseline and tel == 'LOFAR')
                                       for tel in telescopes}
        if args['uvmin'] is None or isinstance(args['uvmin'], list):
            terminal_print('Default uvmin for the solves per telescope:', args['uvmin_per_telescope'])

    if type(args['uvminim']) is not list:
        if args['uvminim'] is None:
            if telescope == 'LOFAR':
                if args['DDE']:
                    args['uvminim'] = 10.  # for DDE we want to go to smaller scales
                else:
                    args['uvminim'] = 80.  # the default since a long time so keep it for now, but could be reduced for HBA in the future 
            else:
                args['uvminim'] = 10.  # MeerKAT/uGMRT/EVLA/ASKAP for example, and a mixed-telescope run

    pixelscales = default_pixelscales_per_ms(mslist, LBA, longbaseline)
    all_pixelscales = [value for values in pixelscales.values() for value in values.values()]
    # a run that combines telescopes or bands of one telescope (for example MeerKAT UHF, L and S)
    multiband = mixed_telescopes or len(set(all_pixelscales)) > 1

    if args['pixelscale'] is None:
        # the finest default pixel scale of the MSs, so a multi-band run gets that of its highest band
        undetermined = ['%s (%.1f MHz)' % (tel, f) for tel, values in pixelscales.items()
                        for f, value in values.items() if value is None]
        if undetermined:
            terminal_print('pixelscale not set and cannot be determined for', ', '.join(undetermined))
            raise Exception('pixelscale not set and cannot be determined for ' + ', '.join(undetermined))
        args['pixelscale'] = min(all_pixelscales)
        if multiband:
            terminal_print('Default pixelscale per telescope and central frequency [MHz]:', pixelscales,
                           '-> using', args['pixelscale'])

    if args['robust'] is None:
        args['robust'] = default_robust(telescope, freq) if not multiband else MULTIBAND_ROBUST
        if multiband:
            terminal_print('Default robust for a run that combines bands or telescopes:', args['robust'])


    # if imsize is a filename (so a string) then read the imsize for there
    if isinstance(args['imsize'], str):
        with open(args['imsize'], 'r') as f:
            args['imsize'] = int(f.read().strip())

    if (args['delaycal'] or args['auto']) and longbaseline and not LBA:
        if args['imsize'] is None:
            args['imsize'] = 2048

    if args['boxfile'] is not None:
        if args['DDE']:
            args['imsize'] = getimsize(args['boxfile'], args['pixelscale'], increasefactor=1.025)
        else:
            args['imsize'] = getimsize(args['boxfile'], args['pixelscale'])
    
    if args['auto'] and telescope == 'MeerKAT' and not args['DDE']:
        if args['imsize'] is None:
            if args['bandpass']: 
                args['imsize'] = 1024 # default for MeerKAT when doing bandpass
            else:
                args['imsize'] = 12000 # default for MeerKAT in DI auto mode 

    if args['auto'] and telescope == 'GMRT' and not args['DDE'] and not args['bandpass'] and args['imsize'] is None:
        args['imsize'] = auto_gmrt.AUTO_IMSIZE

    # the input check lets long-baseline LOFAR data through without --imsize/--boxfile, but a default
    # is set above only for HBA with --auto or --delaycal (and the check is skipped with --testing)
    if args['imsize'] is None:
        msg = ('Incomplete input detected, either boxfile or imsize is required (a default image size '
               'is only set for LOFAR HBA long-baseline data with --auto or --delaycal, and for MeerKAT '
               'and the GMRT with --auto without --DDE)')
        terminal_print(msg)
        raise Exception(msg)

    if args['paralleldeconvolution'] == 0: # means determine automatically
        if args['imsize'] > 1600 and telescopes & {'MeerKAT', 'GMRT'}:
            args['paralleldeconvolution'] = 1200
        elif args['imsize'] > 1600: 
            args['paralleldeconvolution'] =  np.min([1800, int(args['imsize'] / 2)])

    if args['niter'] is None:
        args['niter'] = niter_from_imsize(args['imsize'], args['paralleldeconvolution'])

    if args['auto'] and telescope == 'LOFAR' and not longbaseline:
        if args['update_uvmin'] is None: # so not set by user, so we can set it to True in auto
            args['update_uvmin'] = True
        args['usemodeldataforsolints'] = True
        args['forwidefield'] = True
        if args['autofrequencyaverage'] is None: # so not set by user, so we can set it to True in auto
            args['autofrequencyaverage'] = True
        if args['start'] == 0 and args['stop'] is None:
            args['stop'] = 10
        if LBA:
            args['BLsmooth_list'] = [True] * len(args['soltype_list'])
        else:
            if args['update_multiscale'] is None: # so not set by user, so we can set it to True in auto
                args['update_multiscale'] = True  # HBA only
        if args['DDE']:
            args['usemodeldataforsolints'] = False
            if args['facetdirections'] is None: # allow auto mode with user-provided facet directions
                args['auto_directions'] = True  
            if args['mask_extended'] is None: # so not set by user, so we can set it to True in auto
                args['mask_extended'] = True 
            if args['update_multiscale'] is None: # so not set by user, so we can set it to True in auto
                args['update_multiscale'] = False  # always use multiscale for DDE if not set by user
            if args['multiscale'] is None: # so not set by user, so we can set it to True in auto
                args['multiscale'] = True
            args['multiscale_start'] = 0
            args['soltypecycles_list'] = [0, 2, 4, 999]
            args['soltype_list'] = ['scalarphase', 'scalarcomplexgain', 'scalarphase', 'scalarcomplexgain'] 
            args['solint_list']  = ["'32sec'","'20min'","'192sec'","'60min'"]
            args['smoothnessconstraint_list'] = [25,15,25,15]
         
            args['antenna_averaging_factors_list'] = ['superterp:8,corebutsuperterp:4,closeremote:2,mediumremote:1,distantremote:1',None,None,None]
            args['antenna_smoothness_factors_list'] = ['core:1,remote:0.5',None,None,None]
            args['antennaconstraint_list'] = [None,None,'core',None]
            args['forwidefield'] = True

    # GMRT auto settings, direction-independent selfcal only
    if args['auto'] and telescope == 'GMRT' and not args['DDE'] and not args['bandpass']:
        gmrt_applied = all(gmrtcal_applied(ms) for ms in mslist)
        gmrt_phases = all(gmrtcal_applied(ms, phases=True) for ms in mslist)
        gmrt_changed = auto_gmrt.auto_settings(args, freq, gmrt_applied, build_parser().get_default, gmrt_phases)
        if create_directories:  # not in the preview of check_frequency_averaging_steps
            auto_gmrt.report(args, gmrt_changed, gmrt_applied, gmrt_phases)

    # MeerkAT auto settings
    if args['auto'] and telescope == 'MeerKAT':
        if isinstance(args['channelsout'], str) and args['channelsout'] == 'auto':
            args['channelsout'] = set_channelsout(mslist, args)
        if isinstance(args['fitspectralpol'], str) and args['fitspectralpol'] == 'auto':
            args['fitspectralpol'] = set_fitspectralpol(args['channelsout'])
        
        args['update_uvmin'] = False
        args['usemodeldataforsolints'] = False
        args['forwidefield'] = True
        if args['auto_flag_antennas'] is None: # so not set by user, so we can set it to True in auto
            args['auto_flag_antennas'] = True # will be invoked for soltype scalarcomplexgain, complexgain, scalaramplitude, amplitudeonly
        if not args['bandpass']: 
            if args['autofrequencyaverage'] is None: # so not set by user, so we can set it to True in auto
                args['autofrequencyaverage'] = True
        if not args['bandpass']: 
            if args['multiscale'] is None: # so not set by user, so we can set it to True in auto
                args['multiscale'] = True
        args['multiscale_start'] = 0
        args['noarchive'] = True
        if args['uvminim'] is None: # so not set by user, so we can set it to 10 in auto
            args['uvminim'] = 10.
        if not args['bandpass']: 
            if args['mask_extended'] is None: # so not set by user, so we can set it to True in auto
                args['mask_extended'] = True
        
        # set the start and end frequencies for the self-calibration based on the central frequency of the observation, so we can determine the channels to use for self-calibration if not set by user
        # channels outside these ranges will be removed from the MS
        if not args['DDE']:
            if (freq >= 1.0e9) and (freq < 1.6e9):  # L-band
                startfreq = 906e6
                endfreq = 1655e6
            elif freq < 1.0e9:  # UHF-band 
                startfreq = 595e6
                endfreq = 1049e6
            # for S0 to S4 bands
            elif freq < 2.3e9:  # S0 
                startfreq = 1.90e9 # might need some tuning
                endfreq   = 2.50e9 # might need some tuning
            elif freq < 2.52e9:  # S1
                startfreq = 2.046e9 # tuning done
                endfreq   = 2.773e9 # tuning done
            elif freq < 2.73e9:  # S2
                startfreq = 2.25e9 # might need some tuning
                endfreq   = 2.95e9 # might need some tuning
            elif freq < 2.95e9:  # S3
                startfreq = 2.45e9 # might need some tuning
                endfreq   = 3.15e9 # might need some tuning
            else:  # S4
                startfreq = 2.65e9 # might need some tuning
                endfreq   = 3.35e9 # might need some tuning
            args['msinstartchan'], args['msinnchan'] = get_startchan_nchan(freqs, startfreq, endfreq)
        
        
        if not args['DDE'] and not args['bandpass']:
            args['flag_ampresetvalfactor'] = True       
            if args['aoflagger'] is None: # so no set by user, so we can set it to True in auto
                # --meerkatcal target outputs were flagged with this strategy already (after calibration),
                # so skip the second pass when all MSs are such outputs
                args['aoflagger'] = not all(meerkatcal_applied(ms) for ms in mslist)
                if not args['aoflagger'] and create_directories:  # not in the preview of check_frequency_averaging_steps
                    terminal_print('All input MSs are --meerkatcal outputs (already flagged with AOFlagger): '
                                   'skipping AOFlagger (use --aoflagger to run it anyway)')
            if args['aoflagger_strategy'] is None: # so not set by user, so we can set it to default strategy in auto
                args['aoflagger_strategy'] = 'defaultMeerKAT_StokesQUV.lua' #'default_StokesQUV.lua'
            if args['preapplybandpassH5_list'][0] is None:
                args['soltype_list'] = ['scalarphase', 'scalarcomplexgain', 'scalarcomplexgain', 'scalarcomplexgain']
            else: 
                args['soltype_list'] = ['phaseonly', 'complexgain', 'scalarcomplexgain', 'complexgain'] # becuause XX and YY may not be perfectly calibrated
            args['soltypecycles_list'] = [0, 999, 999, 1] # will be updated automatically in case highDR is detected
            args['solint_list'] = ['1min', '10min', '2min', '30min']
            args['resetsols_list'] = [None, None, None, 'all'] 
            
            # last (fourth) entry just of soltype_list is for auto_flag_antennas 
            # all solutions will be reset, so nothing happens apart from possible flagging of bad antennas
            # if highDR is detected then args['soltypecycles_list'] = [0, 2, 3, 999]

            if args['start'] == 0 and args['stop'] is None:
                if args['preapplybandpassH5_list'][0] is None: # SDP-fully-calibrated data
                    args['stop'] = 3 # this means we can do restarting runs as well
                else:   
                    args['stop'] = 4 # one extra cycle because we are using bandpass solutions without full SDP-calibrated products
            
            if freq < 1.0e9:  # UHF-band
                args['smoothnessconstraint_list'] = [50., 5.0, 50., 50.]
            if (freq >= 1.0e9) and (freq < 1.7e9):  # L-band
                args['smoothnessconstraint_list'] = [100., 5.0, 75., 75.] 
            if (freq >= 1.7e9) and (freq < 4.0e9):  # S-band
                args['smoothnessconstraint_list'] = [150., 7.5, 100., 100.] 

            # polarisation-angle alignment (soltype polalign) in the last cycles for --meerkatcal targets
            add_auto_polalign(mslist, freq, telescope, log=create_directories)
            
 
            # tmp
            #args['flagsolutionsbeforeresetsolsall'] = True
            #args['nchan_list'] = [1, 1, 1, 4]
            #args['solint_list'] = ['1min', '10min', '2min', '4min']
            #args['smoothnessconstraint_list'] = [100., 5.0, 75., 0.]
            #args['clipsolutions'] = True
            #args['clipsolhigh'] = 1.2
            #args['clipsollow'] = 1/1.2
            #args['flagslowamprms'] = 10.0
            #args['doflagging'] = True
            #args['forwidefield'] = False
            #args['doflagslowphases'] = False
            
        else: # so this is a DDE run  
            #if args['aoflagger_residualdata'] is None:
            #    args['aoflagger_residualdata'] = True
            #    args['aoflagger_strategy_residualdata'] = 'default_StokesI.lua'
            #    args['aoflagger_residualdata_selfcalcycle_list'] = [2]

            args['soltype_list'] = ['scalarphase','scalarcomplexgain']
            if args['start'] == 0 and args['stop'] is None:
                args['stop'] = 5 # this means we can do restarting runs as well
            args['soltypecycles_list'] = [0,0]
            args['solint_list'] = ['1min','30min']
            args['nchan_list'] = [1,1]
            args['smoothnessconstraint_list'] = [100.,100.]
            if args['facetdirections'] is None: # allow auto mode with user-provided facet directions
                args['auto_directions'] = True
            args['normamps_list'] = [None,'normamps']
        if args['bandpass']:
            args['keepusingstartingskymodel'] = True
            args['solint_list'] = ['8sec','2min','2min']
            args['soltype_list'] = ['phaseonly','complexgain']
            args['smoothnessconstraint_list'] = [50.,0.0]
            args['soltypecycles_list'] = [0,0]
            args['imsize'] = 1024
            args['niter'] = 10000
            if args['aoflagger'] is None: # so no set by user, so we can set it to True in auto
                args['aoflagger'] = True
            if args['aoflagger_strategy'] is None: # so not set by user, so we can set it to default strategy in auto
                args['aoflagger_strategy'] = 'defaultMeerKAT_StokesQUV.lua'
            args['nchan_list'] = [1,1]

    if args['auto'] and longbaseline and not args['delaycal']:
        args['update_uvmin'] = False
        args['usemodeldataforsolints'] = True
        args['forwidefield'] = True
        if args['autofrequencyaverage'] is None: # so not set by user, so we can set it to True in auto
            args['autofrequencyaverage'] = True
        if args['update_multiscale'] is None: # so not set by user, so we can set it to True in auto
            args['update_multiscale'] = True
        if args['start'] == 0 and args['stop'] is None:
            args['stop'] = 10
        args['soltypecycles_list'] = [0, 3]
        args['soltype_list'] = [args['targetcalILT'], 'scalarcomplexgain']
        if args['targetcalILT'] == 'tec' or args['targetcalILT'] == 'tecandphase':
            args['smoothnessconstraint_list'] = [0.0, 5.0]
        else:
            args['smoothnessconstraint_list'] = [10.0, 5.0]
            args['smoothnessreffrequency_list'] = [120.0, 0.0]
            args['smoothnessspectralexponent_list'] = [-1.0, -1.0]
            args['smoothnessrefdistance_list'] = [0.0, 0.0]
        set_default_uvmin(args, 20000)

        if LBA:
            args['BLsmooth_list'] = [True] * len(args['soltype_list'])

    if args['delaycal'] and LBA:
        terminal_print('Option automated delaycal can only be used for HBA')
        raise Exception('Option automated delaycal can only be used for HBA')
    if args['delaycal'] and not longbaseline:
        terminal_print('Option automated delaycal can only be used for longbaseline data')
        raise Exception('Option automated delaycal can only be used for longbaseline data')

    if args['delaycal'] and longbaseline and not LBA:
        args['update_uvmin'] = False
        # args['usemodeldataforsolints'] = True # NEEDS SPECIAL SETTINGS to be implemented
        args['solint_list'] = ['5min','32sec','1hr']
        args['forwidefield'] = True
        if args['autofrequencyaverage'] is None: # so not set by user, so we can set it to True here
            args['autofrequencyaverage'] = True
        args['update_multiscale'] = True

        args['soltypecycles_list'] = [0, 0, 3]
        args['soltype_list'] = ['scalarphasediff', 'scalarphase', 'scalarcomplexgain']
        args['smoothnessconstraint_list'] = [8.0, 2.0, 15.0]
        args['smoothnessreffrequency_list'] = [120., 144., 0.0]
        args['smoothnessspectralexponent_list'] = [-2.0, -1.0, -1.0]
        args['smoothnessrefdistance_list'] = [0.0, 0.0, 0.0]
        args['antennaconstraint_list'] = ['alldutch', None, None]
        args['nchan_list'] = [1, 1, 1]
        set_default_uvmin(args, 40000)
        if args['start'] == 0 and args['stop'] is None:
            args['stop'] = 8
        args['maskthreshold'] = [5]
        args['docircular'] = True

    # reset tecandphase -> tec for LBA
    if LBA and args['usemodeldataforsolints']:
        args['soltype_list'][1] = 'tec'
        # args['soltype_list'][0] = 'tec'

        if freq < 30e6:
            # args['soltype_list'] = ['tecandphase','tec']    # no scalarcomplexgain in the list, do not use "tec" that gives rings around sources for some reason
            args['soltype_list'] = ['tecandphase', 'tecandphase']  # no scalarcomplexgain in the list

    if args['forwidefield']:
        args['doflagging'] = False
        args['clipsolutions'] = False

    # set stop in case it was not set above
    if args['start'] == 0 and args['stop'] is None:
        args['stop'] = 10
 
    args['imagename'] = 'fits_images/' + os.path.basename(args['imagename']) + '_'
    if args['fitsmask'] is not None:
        fitsmask = args['fitsmask']
    else:
        if args['fitsmask_start'] is not None and args['start'] == 0:
            fitsmask = args['fitsmask_start']
        else:    
            fitsmask = None

    if args['boxfile'] is not None:
        outtarname = (args['boxfile'].split('/')[-1]).split('.reg')[0] + '.tar.gz'
    else:
        outtarname = 'calibrateddata' + '.tar.gz'

    # per-cycle (auto-)mask thresholds, one extra in case of an extract step
    maskthreshold_selfcalcycle, automaskthreshold_selfcalcycle = mask_threshold_lists(args)

    # idgin = args['idg'] # store here as we update args['idg'] at some point to made image000 for selfcalcycle 0 in when --DDE is enabled

    if isinstance(args['channelsout'], str) and args['channelsout'] == 'auto':
        args['channelsout'] = set_channelsout(mslist, args)

    if type(args['fitspectralpol']) is str:
        if args['fitspectralpol'] == 'auto':
            args['fitspectralpol'] = set_fitspectralpol(args['channelsout'])
        else:
            raise Exception("fitspectralpol needs to be an integer or 'auto'")

    if args['parallelgridding'] == 0: # means the user asks to set it out automatically
        if args['imsize'] > 20000:
            args['parallelgridding'] = 1
        if args['imsize'] < 18000:
            args['parallelgridding'] = 2
        if args['imsize'] < 12500:
            args['parallelgridding'] = 4
        if args['imsize'] < 6000:
            args['parallelgridding'] = 6

    if args['wgridderaccuracy'] is None:
        args['wgridderaccuracy'] = 1e-4

    # set flagging paramters explicitly here to False if not set by user (to avoid they are left at None which can cause issues in some functions if not checked properly)
    if args['aoflagger'] is None:
        args['aoflagger'] = False
    if args['aoflagger_correcteddata'] is None:
        args['aoflagger_correcteddata'] = False
    if args['aoflagger_residualdata'] is None:
        args['aoflagger_residualdata'] = False
    if args['flag_constant_interference'] is None:
        args['flag_constant_interference'] = False
    if args['aoflagger_afterbandpassapply'] is None:
        args['aoflagger_afterbandpassapply'] = False
    if args['auto_flag_antennas'] is None:
        args['auto_flag_antennas'] = False
    if args['removemostlyflaggedstations'] is None:
        args['removemostlyflaggedstations'] = False
    if args['flagtimesmeared'] is None:
        args['flagtimesmeared'] = False
    if args['removeinternational'] is None:
        args['removeinternational'] = False    

    # set boolean/None type parameters explicitly to False if they are None to avoid issues in some functions if not checked properly
    if args['autofrequencyaverage'] is None:
        args['autofrequencyaverage'] = False
    if args['mask_extended'] is None:
        args['mask_extended'] = False
    if args['multiscale'] is None:
        args['multiscale'] = False   
    if args['update_uvmin'] is None:
        args['update_uvmin'] = False
    if args['auto_niter'] is None:  # --auto switches it on unless --no-auto-niter is given
        args['auto_niter'] = bool(args['auto'])
    if args['update_multiscale'] is None:
        args['update_multiscale'] = False

    return longbaseline, LBA, HBAorLBA, freq, fitsmask, \
        maskthreshold_selfcalcycle, automaskthreshold_selfcalcycle, outtarname


@_track_resource_step("Phase-difference statistic")
def compute_phasediffstat(mslist, args, nchan='1953.125kHz', solint='10min'):
    """
    Compute phasediff statistics using circular standard deviations on the solutions of a scalarphasediff solve for
    international stations.

    The procedure and rational is described in Section 3.3 of de Jong et al. (2024)


    ISSUE?: Seems that the phasediff scores are different compared to what is generated by VLBI pipeline?

    Parameters
    ----------
    mslist : list of str
        Measurement Sets on which to calculate phase-difference statistics.
    args : dict
        Parsed facetselfcal options controlling conversion and calibration.
    nchan : int or str, optional
        Channel count or channel-width setting passed to the calibration solve.
    solint : int or str, optional
        Solution interval used for the phase-difference solve.
    """

    mslist_input = mslist[:]  # make a copy

    # Verify if we are in circular pol basis and do beam correction
    for ms in mslist:
        beamcor_and_lin2circ(ms, args, dysco=args['dysco'],
                             beam=set_beamcor(ms, args['beamcor'], args),
                             lin2circ=True,
                             losotobeamlib=args['losotobeamcor_beamlib'],
                             metadata_compression=args['metadata_compression'])

    # Phaseup if needed
    if args['phaseupstations']:
        mslist = phaseup(mslist, datacolumn='DATA', superstation=args['phaseupstations'],
                         dysco=args['dysco'], metadata_compression=args['metadata_compression'])

    # Solve and get best solution interval
    for ms_id, ms in enumerate(mslist):
        scorelist = []
        parmdb = 'h5_solutions/scalarphasediffstat' + '_' + os.path.basename(ms) + '.h5'
        runDPPPbase(ms, str(solint) + 'min', nchan, parmdb=parmdb, soltype='scalarphasediff', uvminscalarphasediff=0.0,
                    dysco=args['dysco'], modelstoragemanager=args['modelstoragemanager'], uvmin=20000)

        # Reference solution interval
        ref_solint = solint

        terminal_print('Image scores:', scorelist)

        # Set optimal std score
        optimal_score = 1.75

        if type(ref_solint) == str:
            if 'min' in ref_solint:
                ref_solint = float(re.findall(r'-?\d+', ref_solint)[0])
            elif ref_solint[-1] == 's' or ref_solint[-1] == 'sec':
                ref_solint = float(re.findall(r'-?\d+', ref_solint)[0]) // 60
            else:
                sys.exit("ERROR: ref_solint needs to be a float with solution interval in minutes "
                         "or string ending on min (minutes) or s/sec (seconds)")

        S = GetSolint(parmdb, optimal_score=optimal_score, ref_solint=ref_solint)

        # Write to STAT SCORE to original MS DATA-col header mslist_input
        with table(mslist_input[ms_id], readonly=False, ack=False) as t:
            t.putcolkeyword('DATA', 'SCALARPHASEDIFF_STAT', S.cstd)

        if args['phasediff_only']:
            generate_phasediff_csv(glob.glob("h5_solutions/scalarphasediffstat*.h5"))
        
    return


def make_fullpol_image(mslistim, cycle, stackstr, fitsmask, automask, multiscale, h5list, facetregionfile):
    """
    Make a Stokes IQUV image for quality checking (--makeimage-fullpol).

    Parameters
    ----------
    mslistim : list of str
        Measurement Sets to image.
    cycle : int
        Selfcal cycle number used in the output image name.
    stackstr : str
        Suffix for stacked imaging (empty string if not stacking).
    fitsmask : str or None
        Clean mask.
    automask : float
        WSClean auto-mask threshold.
    multiscale : bool
        Use multiscale cleaning.
    h5list : list of str
        h5parm solutions to apply during facet imaging.
    facetregionfile : str or None
        Facet region file for DDE imaging.
    """
    makeimage(mslistim, args['imagename'] + 'fullpol' + str(cycle).zfill(3) + stackstr,
              args['pixelscale'], args['imsize'],
              args['channelsout'], args['niter'], args['robust'],
              multiscale=multiscale, idg=args['idg'], fitsmask=fitsmask,
              uvminim=args['uvminim'], uvmaxim=args['uvmaxim'], fitspectralpol=0,
              automask=automask, removenegativecc=False, predict=False,
              paralleldeconvolution=args['paralleldeconvolution'],
              parallelgridding=args['parallelgridding'],
              fullpol=True,
              h5list=h5list, facetregionfile=facetregionfile,
              stack=args['stack'],
              disable_primarybeam_image=args['disable_primary_beam'],
              disable_primarybeam_predict=args['disable_primary_beam'],
              fulljones_h5_facetbeam=not args['single_dual_speedup'])


def setup_refant(mslist, args):
    """
    Fix one reference antenna for the whole run, so that every solve is referenced to the same antenna.

    Uses --refant if given, otherwise ST001 when --phaseupstations is set, otherwise the choice of an
    earlier run (misc/refant.txt) when restarting with --start, otherwise the least flagged preferred
    antenna present in all MSs. The choice is written to misc/refant.txt.

    When the MSs come from different telescopes there is one reference antenna per telescope
    (--refant then takes a comma-separated list, one name per telescope), stored one per line.

    Parameters
    ----------
    mslist : list of str
        Measurement Sets of the run.
    args : dict
        Parsed facetselfcal options.
    """
    refantfile = 'misc/refant.txt'
    if args['refant'] is not None:
        refants = [name.strip() for name in args['refant'].split(',') if name.strip()]
    elif args['start'] != 0 and os.path.isfile(refantfile):
        with open(refantfile) as f:
            refants = [line.strip() for line in f if line.strip()]
    else:
        refants = []
        for telescope, group in group_by_telescope(mslist).items():
            if args['phaseupstations'] is not None and telescope == 'LOFAR':
                refants.append('ST001')
            else:
                refants.append(choose_refant_from_ms(group, telescope))
    with open(refantfile, 'w') as f:
        f.write('\n'.join(refants) + '\n')
    set_refant(refants)
    terminal_print('Reference antenna for all solves:', ', '.join(refants))


###############################
############## MAIN ###########
###############################

def _settings_update(cycle, stopping):
    """
    Apply the settings update requests (misc/update_settings) at the end of a cycle.

    The settings are checked as at a start: known options that may change during a run, values that
    fit the option, and the options and input checks of a start with the new settings (on a copy).
    A valid update is written with the settings of the config file in use to
    misc/config_cycleNNN.txt, and misc/restart_next.json gives the facetselfcal parent process the
    options that continue the run with the next cycle. An invalid request is renamed to .rejected
    and the run continues unchanged.

    Parameters
    ----------
    cycle : int
        The cycle that has just finished.
    stopping : bool
        True when the run ends after this cycle: requests are then left for a restart.

    Returns
    -------
    tuple or None
        (options of the new process, new config file) when the run continues in a new process.
    """
    requests = request_files(Path.cwd(), _HTML_MIRROR, UPDATE_SETTINGS)
    if not requests:
        return None

    def report(level, message):
        terminal_print(('WARNING: ' if level == 'warning' else '') + message)
        getattr(logger, level)(message)

    def reject(path, reason):
        renamed = rename_handled(path, cycle, 'rejected', Path.cwd())
        report('warning', 'Settings update {} not applied: {}{}'.format(
            path, reason, '; renamed to {}'.format(renamed.name) if renamed else ''))

    if stopping:
        for path in requests:
            report('warning', 'Settings update {} not applied: the run ends after cycle {}. Give the '
                   'settings in the command that restarts the run, or keep the file: it is then applied '
                   'at the end of the first cycle of the restart.'.format(path, cycle))
        return None
    if not is_supervised():
        for path in requests:
            reject(path, 'facetselfcal does not run under its parent process (the facetselfcal command or '
                         'facetselfcal.py), which continues the run in a new process')
        return None

    parser_actions = build_parser()._actions
    actions = {action.dest: action for action in parser_actions}
    flags = flag_values(parser_actions)
    settings, accepted = {}, []
    for path in requests:  # oldest first: a newer request wins for a key given twice
        try:
            update = parse_settings_update(path.read_text(encoding='utf-8', errors='replace'))
        except (OSError, ValueError) as exc:
            reject(path, exc)
            continue
        errors = []
        for key, (raw, value) in update.items():
            reason = setting_error(key, raw, value, actions, flags)
            if reason:
                errors.append('{} = {}: {}'.format(key, raw, reason))
        if errors:
            reject(path, '; '.join(errors))
            continue
        settings.update(update)
        accepted.append(path)
    if not settings:
        return None

    # the options and config file of the new process, checked as at a start (on a copy)
    configpath = settings_config_path(cycle)
    options = continue_options(sys.argv[1:], cycle + 1, args['stop'], str(configpath))
    reason = None
    try:
        configpath.parent.mkdir(parents=True, exist_ok=True)
        configpath.write_text(settings_config_text(args['configpath'], settings, cycle, accepted),
                              encoding='utf-8')
        new_options = option_parser(options)
        _apply_config_file(new_options, str(configpath), quiet=True)
        new_args = copy.deepcopy(vars(new_options))
        _ensure_run_mode_marker(Path.cwd(), _run_mode_from_args(new_args))
        new_args['telescope'] = telescopes_of([ms for ms in sorted(new_args['ms']) if os.path.isdir(ms)])
        _check_inputs(new_args)
    except SystemExit:
        reason = 'the options of the new process cannot be read (see the message above)'
    except Exception as exc:
        reason = '{}: {}'.format(type(exc).__name__, exc)
    if reason is None:
        for path in accepted:
            if rename_handled(path, cycle, 'done', Path.cwd()) is None:
                reason = 'could not rename {} (remove it)'.format(path)
                break
    if reason is not None:
        try:
            configpath.unlink()
        except OSError:
            pass
        for path in accepted:
            if path.exists():
                reject(path, reason)
            else:
                report('warning', 'Settings update {} not applied: {}'.format(path, reason))
        return None

    write_restart_next(Path.cwd(), options, cycle + 1, configpath)
    report('info', 'Settings update at the end of cycle {}: {}. The run continues with cycle {} in a new '
                   'process, with the config file {}.'.format(
                       cycle, ', '.join('{} = {}'.format(key, raw) for key, (raw, _) in settings.items()),
                       cycle + 1, configpath))
    return options, configpath


def _apply_config_file(options, config, quiet=False):
    """
    Apply the settings of a config file to the parsed options; they override the command line.

    Parameters
    ----------
    options : argparse.Namespace
        The parsed command-line options, updated in place.
    config : str
        The config file ("key = value" lines).
    quiet : bool, optional
        Do not print the settings.

    Raises
    ------
    ValueError
        For a key that is not a facetselfcal option, or a value that cannot be read or does not fit
        its option. A flag option with only an on-switch (such as docircular) can only be set to
        True (true, "True"); any other value is refused, as the option is off without the line.
        All problems of the file are listed; no option is changed then.
    """
    with open(config) as f:
        values = raw_config_values(f.read())
    parser_actions = build_parser()._actions
    actions = {action.dest: action for action in parser_actions}
    flags = flag_values(parser_actions)
    settings, problems = {}, []
    for k, v in values.items():
        if not quiet:
            terminal_print(f"{k} = {v}")
        if k not in vars(options).keys() or k not in actions:
            problems.append("{}: not a facetselfcal option".format(k))
            continue
        try:
            value = config_value(v)
        except ValueError as exc:
            problems.append("{}: {}".format(k, exc))
            continue
        reason = option_value_error(k, v, value, actions[k], flags)
        if reason:
            problems.append("{} = {}: {}".format(k, v, reason))
            continue
        settings[k] = flag_value(value) if k in flags else value
    if problems:
        raise ValueError("config file {}:\n  {}".format(os.path.abspath(config), "\n  ".join(problems)))
    for k, value in settings.items():
        setattr(options, k, value)


def _check_inputs(args):
    """
    The input checks of a start: the MS list (sorted, existing, regularised names), and the checks
    of the data and the option combinations (not with --testing). Also used to check a settings
    update during a run (misc/update_settings) on a copy of the new settings.

    Parameters
    ----------
    args : dict
        The settings; per-MS lists are put in the order of the sorted MS list.

    Returns
    -------
    list of str
        The MS list.
    """
    # deal with glob-like string input for preapplybandpassH5_list
    if  len(args['preapplybandpassH5_list']) == 1 and \
        args['preapplybandpassH5_list'][0] is not None and \
        ('*' in args['preapplybandpassH5_list'][0] or '?' in args['preapplybandpassH5_list'][0]): 
             args['preapplybandpassH5_list'] = glob.glob(args['preapplybandpassH5_list'][0])
             assert len(args['preapplybandpassH5_list']) >= 1 # assert that something is found
             terminal_print('Found these bandpass solutions', args['preapplybandpassH5_list'])

    # reorder lists based on sorted(args['ms'])
    if type(args['skymodel']) is list:
        args['skymodel'] = [x for _, x in sorted(zip(args['ms'], args['skymodel']))]
    if type(args['wscleanskymodel']) is list:
        args['wscleanskymodel'] = [x for _, x in sorted(zip(args['ms'], args['wscleanskymodel']))]
    if type(args['skymodelpointsource']) is list:
        args['skymodelpointsource'] = [x for _, x in sorted(zip(args['ms'], args['skymodelpointsource']))]
    mslist = sorted(args['ms'])

    # check if all MS exist
    check_if_ms_exists(mslist)

    # turn of metadata_compression for non-LOFAR data if needed
    set_metadata_compression(mslist, args)

    # remove trailing slashes
    mslist_tmp = []
    for ms in mslist:
        mslist_tmp.append(ms.rstrip('/'))
    mslist = mslist_tmp[:]  # .copy()

    # DP3 needs the same baselines at every time stamp: work on a regularised copy of MSs
    # where rows of absent baselines are missing (order kept, per-MS options stay aligned)
    mslist = regularise_mslist(mslist, dryrun=args['start'] != 0)

    # remove ms which are too short (to catch Elais-N1 case of 600s of data)
    if not args['testing']:
        check_valid_ms(mslist)
        # check if ms channels are equidistant in freuqency (to confirm DP3 concat was used properly)
        check_equidistant_freqs(mslist)
        # do some input checking
        inputchecker(args, mslist)
    return mslist


def main():
    """
    Run the facet self-calibration command-line workflow.

    Returns
    -------
    None
        Processing follows the command-line arguments.

        An offline HTML report is generated shortly after startup and refreshed
        during and after processing.
    """

    global _REPORT_RUN_INITIALIZED

    options = option_parser()

    # Temporary warning
    #if options.helperscriptspathh5merge is not None or options.helperscriptspath is not None:
    #    print("WARNING: --helperscriptspath and --helperscriptspathh5merge are not being used anymore")

    # If a config file exists, then read the information. Priotise specified config over default.
    if os.path.isfile(options.configpath):
        terminal_print("A config file (%s) exists, using it. This contains:" % options.configpath)
        try:
            _apply_config_file(options, options.configpath)
        except (ValueError, configparser.Error) as exc:
            terminal_print("Cannot start facetselfcal: {}".format(exc))
            raise SystemExit(2) from None

    global args
    args = vars(options)
    # a restart without --stop takes the effective --stop of the earlier run (misc/restart_state.json)
    stop_fill_message = fill_stop_from_restart_state(args, Path.cwd())
    if stop_fill_message:
        terminal_print(stop_fill_message)
    try:
        requested_run_mode = _run_mode_from_args(args)
        _ensure_run_mode_marker(Path.cwd(), requested_run_mode)
        # Dysco data bitrate of every column written with Dysco in this run (also used by the helper
        # scripts that facetselfcal starts, through the environment)
        set_dysco_databitrate(args['dysco_databitrate'])
    except ValueError as exc:
        terminal_print("Cannot start facetselfcal: {}".format(exc))
        raise SystemExit(2) from None

    global _HTML_MIRROR
    if args['html_mirror'] is not None:
        try:
            _HTML_MIRROR = _check_html_mirror(args['html_mirror'], Path.cwd())
        except (ValueError, OSError) as exc:
            terminal_print("Cannot start facetselfcal: {}".format(exc))
            raise SystemExit(2) from None
        args['html_mirror'] = str(_HTML_MIRROR)  # absolute, also for the runs facetselfcal starts

    _configure_selfcal_log(args['start'])
    _log_command_line()
    _log_machine_info()
    if stop_fill_message:
        logger.info(stop_fill_message)
    # a stop request left from before this start is applied at the end of the first cycle
    for request in stop_request_files(Path.cwd(), _HTML_MIRROR):
        message = ('Stop request {} found at startup: it will be applied at the end of cycle {}. '
                   'Remove it if it is no longer wanted.'.format(request, args['start']))
        terminal_print('WARNING: ' + message)
        logger.warning(message)
    for request in request_files(Path.cwd(), _HTML_MIRROR, UPDATE_SETTINGS):
        message = ('Settings update {} found at startup: it will be applied at the end of cycle {}. '
                   'Remove it if it is no longer wanted.'.format(request, args['start']))
        terminal_print('WARNING: ' + message)
        logger.warning(message)
    _prepare_html_overview(args['start'])

    try:
        resource_monitor = ResourceMonitor(interval=15.0, start_cycle=args['start'],
                                           html_mirror=_HTML_MIRROR)
        resource_monitor.start()
        set_resource_monitor(resource_monitor)
    except Exception as exc:
        logger.warning("Could not start resource monitor: %s", exc)
        set_resource_monitor(None)
    # the setup before the first cycle (input checks and fixes, averaging, beam correction, ...)
    set_resource_phase('prepare')
    
    # telescope of each input MS (sorted like args['ms'] at the start of the run), for logging, the
    # config file and the report (set before the first config write, so the report header shows the
    # telescope photos from the start). Decisions use the telescope of the MSs they act on
    # (telescope_of, unique_telescopes), since the MS list changes during the run (splitting,
    # averaging, phase-up). Missing MSs are skipped here and reported by inputchecker.
    args |= {'telescope': telescopes_of([ms for ms in sorted(args['ms']) if os.path.isdir(ms)])}
    _write_full_config(args, resolved=False)
    _REPORT_RUN_INITIALIZED = True

    if args['stack']:
        args['dysco'] = False  # no dysco compression allowed as multiple various steps violate the assumptions that need to be valid for proper dysco compression
        args['metadata_compression'] = False  # no metadata compression allowed
        args['noarchive'] = True
    if args['skymodelsetjy']:
        if args['setjy_method'] == 'casa':
            args['dysco'] = False  # no dysco compression allowed as CASA does not work with dysco compression
        args['modelstoragemanager'] = None  # no model compression: CASA cannot write it, and the polarised 3C286 model needs all four correlations
    
    global submodpath, datapath, facetselfcal_version
    datapath = os.path.dirname(os.path.abspath(__file__))
    submodpath = '/'.join(datapath.split('/')[0:-1])+'/submods'
    # raise the open-file limit to the hard limit (inherited by DP3 and WSClean): an MS split at its time
    # gaps gives many chunk MSs per WSClean call, each with ~30 open table files, and the usual soft limit
    # of 1024 then stops WSClean with "Too many open files" (32 chunks of a VLA observation)
    nofile_soft, nofile_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if nofile_soft != resource.RLIM_INFINITY and (nofile_hard == resource.RLIM_INFINITY or nofile_soft < nofile_hard):
        # an unlimited hard limit cannot be used as soft limit (above the kernel nr_open): use a large value
        nofile_target = nofile_hard if nofile_hard != resource.RLIM_INFINITY else 1048576
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (nofile_target, nofile_hard))
        except (ValueError, OSError):
            pass
    shutil.copy(submodpath + '/polconv.py', '.')
    shutil.copy(submodpath + '/parang.py', '.')
    shutil.copy(submodpath + '/xfsolve.py', '.')
    shutil.copy(submodpath + '/polalign.py', '.')
    shutil.copy(submodpath + '/polalign_fit.py', '.')
    shutil.copy(submodpath + '/blcal.py', '.')
    shutil.copy(submodpath + '/closurechi2.py', '.')

    facetselfcal_version = '25.0.0'
    print_title(facetselfcal_version)
    _write_html_overview(
        Path.cwd(), status="running", announce_browser=True
    )
    if args.get("serve_html"):
        _start_html_report_server(Path.cwd(), args.get("serve_html_port", 8000))

    if args['meerkatcal']:
        from submods.meerkat_cal.pipeline import run_meerkatcal
        run_meerkatcal(sorted(args['ms']), args)
        return
    if args['vlacal']:
        from submods.vla_cal.pipeline import run_vlacal
        run_vlacal(sorted(args['ms']), args)
        return
    if args['gmrtcal']:
        from submods.gmrt_cal.pipeline import run_gmrtcal
        run_gmrtcal(sorted(args['ms']), args)
        return

    # copy h5s locally
    for h5parm_id, h5parmdb in enumerate(args['preapplyH5_list']):
        if h5parmdb is not None:
            shutil.copy(h5parmdb, '.')
            args['preapplyH5_list'][h5parm_id] = h5parmdb.split('/')[-1]  # update input list to local location

    # --tmpdir: work on copies of the input MSs there, WSClean temporary files go there too
    if args['tmpdir'] is not None:
        set_tmpdir(args['tmpdir'])
        os.makedirs(args['tmpdir'], exist_ok=True)
        inside = [ms for ms in args['ms'] if in_tmpdir(ms.rstrip('/'))]
        if inside:
            raise SystemExit('--tmpdir: the input MSs must not be in --tmpdir: ' + ', '.join(inside))
    mslist = _check_inputs(args)
    if args['tmpdir'] is not None:
        # the backup step makes the working copies (<ms>.copy) in --tmpdir, unless the input changes before it
        copy = args['skipbackup'] or args['bandpass'] or any(changes_ms_in_place(ms) for ms in mslist if not in_tmpdir(ms))
        mslist = copy_mslist_to_tmpdir(mslist, start=args['start'], copy=copy)

    # Gunzip wscleanskymodels if needed
    if args['wscleanskymodel'] is not None and args['start'] == 0:
        for gz in glob.glob(args['wscleanskymodel'] + '-????-model.fits.gz') + glob.glob(args['wscleanskymodel'] + '-????-model-pb.fits.gz') + glob.glob(args['wscleanskymodel'] + '-????-model-fpb.fits.gz'):
            subprocess.run(['gunzip', '-f', gz], check=True)

    # SPLIT MS IF REQUESTED
    if args['split_fieldname'] is not None: 
        # if args['start'] > 0, we are in a restarting run, so we do not want to split the MS again
        # is args['start'] == 0, we are in the first run, so we do want to split the MS so dryrun needs to be False
        mslist = split_multidir_ms(mslist, field_names=[args['split_fieldname']], dryrun=args['start'] != 0)

    # TEST ONLY REMOVE
    if False:
        #modeldatacolumns, dde_skymodel, candidate_solints, candidate_smoothness, candidate_soltypelist_includedir = (
        #        prepare_DDE(args['imagename'], 0, ['P192+27_Coma.dysco.sub.shift.avg.weights.ms.archive0.copy','P192+27_Coma.dysco.sub.shift.avg.weights.ms.archive1.copy','P195+27_Coma.dysco.sub.shift.avg.weights.ms.archive0.copy'],
        #                    DDE_predict=args['DDE_predict'], telescope='LOFAR'))
        #sys.exit()

        modeldatacolumnsin = ['MODEL_DATA_DD' + str(i) for i in range(23)]
        soltypenumber = 0
        dirs, solints, smoothness, soltypelist_includedir = parse_facetdirections(args['facetdirections'], 0, args=args)
        soltypelist_includedir = np.swapaxes(np.array([soltypelist_includedir] * len(mslist)), 1, 0).T.tolist()      
        msnumber=0
        soltypenumber=1
        modeldatacolumns, sourcedir_removed, id_kept = updatemodelcols_includedir(modeldatacolumnsin,
                                                                                  soltypelist_includedir[soltypenumber][msnumber], mslist[0],
                                                                                  dryrun=True)
        # print(len(sourcedir_removed))
        # for ddir in sourcedir_removed:
        sourcedir_removed = sourcedir_removed.tolist()
        terminal_print('First removed source direction (RA/Dec):', sourcedir_removed[0])
        terminal_print('Model data columns:', modeldatacolumns)
        copy_over_solutions_from_skipped_directions(modeldatacolumnsin, id_kept)
        merge_splitted_h5_ordered(modeldatacolumnsin, 'test.h5', clean_up=False)
        sys.exit()


    # stop before anything is written into the input MSs (--bandpass always splits at time gaps)
    if args['start'] == 0 and args['skipbackup'] and args['timesplitbefore'] is False and not args['bandpass']:
        check_no_split_possible(mslist)

    # fix bad GMRT weights for LR and LR (because they are set to zero if created by fixuGMRT_revised.py)
    # zero weights result in fully flagged data when doing time/freq averaging in DP3
    if args['start'] == 0:
        fix_GMRT_weights(mslist, args)
        # GMRT antenna positions in ITRF, before DP3 inserts time slots (with UVWs from the positions)
        fix_antenna_positions_gmrt(mslist)
        if not args['skip_uv_coverage_plotting']:
            plot_UV_coverage(mslist)
        # fix MS that have a variable reference pointing (like the ELVA)
        fix_variable_reference_pointing(mslist)
        # INTERVAL must match the time step, otherwise DP3 inserts flagged time slots
        fix_interval_mismatch(mslist)
        # the WSClean wgridder needs increasing channel frequencies
        fix_decreasing_frequencies(mslist)


    # fix irregular time axes or avoid bloated MS, do this first before any other step
    # in case of multiple scans on the calibrator this avoids DP3 adding of lot flagged data in between
    if args['bandpass']:
        # in case all MS were splitted a backup is not needed anymore; a --skipbackup of the user is kept
        args['flag_ampresetvalfactor'] = True  # set to True to flag bad bandpass solutions which values are too high or low
        if args['skymodel'] is None and args['skymodelpointsource'] is None \
                and args['wscleanskymodel'] is None and not args['skymodelsetjy']:
            args['skymodel'] = set_MeerKAT_bandpass_skymodel(mslist[0]) # try to set skymodel automatically    
        mslist, all_splitted = fix_equidistant_times(mslist, args['start'] != 0, args,
                                                     dysco=args['dysco'], metadata_compression=args['metadata_compression'])
        args['skipbackup'] = args['skipbackup'] or all_splitted
        
        # some old MeerKAT data has zero WEIGHT_SPECTRUM values which need to be fixed first
        # only do it for the banpass calibrator for now as the issue has only been found for calibrator data so far
        fix_zero_weight_spectrum(mslist)
 
    if args['timesplitbefore'] is None: # in this case we let facetselfcal decide by itself whether to split or not
        os.makedirs('plots', exist_ok=True)
        timegaps = {ms: check_large_timegaps_ms(ms, skip_time_coverage_plotting=args['skip_time_coverage_plotting'])
                    for ms in mslist}
        # decided on the first MS of each telescope (a run can combine telescopes)
        args['timesplitbefore'] = any(timegaps[group[0]] for group in group_by_telescope(mslist).values())

    if args['timesplitbefore']:
        mslist, all_splitted = fix_equidistant_times(mslist, args['start'] != 0, args,
                                                     dysco=args['dysco'], metadata_compression=args['metadata_compression'])
        args['skipbackup'] = args['skipbackup'] or all_splitted

    # cut ms if there are flagged times at the start or end of the ms
    if args['remove_flagged_from_startend']:
        mslist = sorted(remove_flagged_data_startend(mslist))

    if args['auto'] and single_telescope(mslist) in ('MeerKAT', 'GMRT') and not args['DDE']:
        if args['removemostlyflaggedstations'] is None:  # not set by user, so we can decide based on auto settings
            args['removemostlyflaggedstations'] = True  # for MeerKAT and GMRT auto remove mostly flagged stations

    avgfreqstep = check_frequency_averaging_steps(mslist, args)

    if args['auto'] and single_telescope(mslist) == 'GMRT' and args['aoflagger'] and args['aoflagger_strategy'] is None:
        args['aoflagger_strategy'] = auto_gmrt.INPUT_AOFLAGGER_STRATEGY  # needed before basicsetup

    if not args['skipbackup']:  # work on copy of input data as a backup
        terminal_print('Creating a copy of the data and work on that....')
        mslist = average(mslist, args=args, freqstep=[1] * len(mslist), timestep=1, start=args['start'], makecopy=True,
                         dysco=args['dysco'], aoflagger=(args['aoflagger'] and args['aoflaggerbeforeavg']),
                         aoflagger_strategy=args['aoflagger_strategy'], metadata_compression=args['metadata_compression'],
                         msinnchan=args['msinnchan'], msinstartchan=args['msinstartchan'], msinntimes=args['msinntimes'], 
                         msinstarttimeslot=args['msinstarttimeslot'],
                         removeinternational=args['removeinternational'], phaseshiftbox=args['phaseshiftbox'],
                         removemostlyflaggedstations=args['removemostlyflaggedstations'], flag_antennas=args['flag_antenna_list'])
        args['msinntimes'] = None # since we use it above set msinntimes to to None now
        args['msinstarttimeslot'] = None  # since we use it above set msinstarttimeslot to None now
        args['msinnchan'] = None  # since we use it above set msinnchan to None now
        args['msinstartchan'] = 0  # since we use it above set msinstartchan to 0 now
        args['removeinternational'] = False  # since we use it above set removeinternational to False now
        args['removemostlyflaggedstations'] = False  # since we use it above set removemostlyflaggedstations to False now
        args['phaseshiftbox'] = None  # since we use it above set phaseshiftbox to None now
        args['flag_antenna_list'] = None  # since we use it above set flag_antenna_list to None now
        if args['aoflagger'] and args['aoflaggerbeforeavg']:
            args['aoflagger'] = False # turn off now because we used it above    

    # remove the SYSPOWER column from a measurement set (relevant for (E)VLA data)
    # keeping this column will slow DP3 down significantly
    remove_syspower(mslist)

    # flag known bad frequencies for uGMRT data
    # (--auto on --gmrtcal outputs: interference was recognised in the data themselves)
    if args['start'] == 0:
        flag_uGMRT_badfreqs([ms for ms in mslist if not (args['auto'] and gmrtcal_applied(ms))], args)

    # take out bad WEIGHT_SPECTRUM values if weightspectrum_clipvalue is set
    if args['weightspectrum_clipvalue'] is not None and args['start'] == 0:
        fix_bad_weightspectrum(mslist, clipvalue=args['weightspectrum_clipvalue'])
    if args['data_clipvalue'] is not None and args['start'] == 0:
        clip_DATA(mslist, clipvalue=args['data_clipvalue'])

    # create Ateam plots
    if not args['phasediff_only'] and not args['skip_Ateam_plotting']:
        create_Ateam_seperation_plots(mslist, start=args['start'])

    # flag shadowed antennas for MeerKAT, VLA, EVLA, ATCA, GMRT, WSRT, ASKAP
    if args['start'] == 0:
        for ms in mslist:
            if get_telescope_from_ms(ms) in ['MeerKAT', 'VLA', 'EVLA', 'ATCA', 'GMRT', 'WSRT', 'ASKAP']:
                run('python ' + submodpath + '/shadow_flag.py --ms=' + ms)

    # fix UVW coordinates (for time averaging with MeerKAT data)
    if args['start'] == 0: fix_uvw(mslist)

    # fix antenna info for GMRT data (nothing happens for other telescopes)
    if args['start'] == 0: fix_antenna_info_gmrt(mslist, args)

    # fix irregular time axes if needed (do this after flagging)
    # in case --bandpass was set this step should not do anything because
    # the MS were already splitted before in case of gaps (so they will be regular now)
    # the [0] at the end is to avoid the extra output returned by fix_equidistant_times
    # done per MS so that each split part keeps the frequency averaging step of its input MS
    split_parts = []
    for ms, step in zip(mslist, avgfreqstep):
        parts = fix_equidistant_times([ms], args['start'] != 0, args, dysco=args['dysco'],
                                      metadata_compression=args['metadata_compression'])[0]
        split_parts += [(part, step) for part in parts]
    split_parts.sort(key=lambda part: part[0])
    mslist = [part for part, _ in split_parts]
    avgfreqstep = [step for _, step in split_parts]

    # for the GMRT fix possible bad UVW coordinates from DP3 inserting flagged timeslots at gaps, do this before any DP3 time averaging
    # these bad UVW coodinates cause issues when time averaging the data in DP3, so we need to fix them first (becasue that can combine flagged and unflagged visibilities and then the UVW coordinates are wrong for the unflagged averaged visibilities)
    if args['start'] == 0:
        for ms in mslist:
            if get_telescope_from_ms(ms) == 'GMRT':
                run('python ' + submodpath + '/fix_uvw_with_offset.py ' + ms + ' --flagged-only')

    # fix TIME axis for GMRT data (nothing happens for other telescopes)
    if args['start'] == 0: fix_time_axis_gmrt(mslist, args)

    # reset weights if requested
    if args['resetweights']:
        for ms in mslist:
            cmd = "'update " + ms + " set WEIGHT_SPECTRUM=WEIGHT_SPECTRUM_SOLVE'"
            run("taql " + cmd, taql=True)

    # SETUP VARIOUS PARAMETERS
    longbaseline, LBA, HBAorLBA, freq, fitsmask, maskthreshold_selfcalcycle, \
        automaskthreshold_selfcalcycle, outtarname = basicsetup(mslist)
    # after basicsetup, which can switch on --docircular
    check_faradayrotation_basis(args, mslist)
    check_treemf_fr(args, mslist)
    setup_refant(mslist, args)
    # basicsetup fills in automatic choices (--auto solve settings, pixelscale,
    # niter, stop, ...); record the settings that will actually be used.
    _write_full_config(args)
    # the effective --stop, for a restart without --stop
    save_restart_state(Path.cwd(), stop=args['stop'], last_cycle=args['start'] - 1 if args['start'] > 0 else None)
    _reset_run_control_records(args)

    removed_products = _remove_previous_cycle_products(
        args['start'],
        args['stop'],
        args['imagename'],
        preserved_inputs=(
            fitsmask,
            args.get('fitsmask'),
            args.get('fitsmask_start'),
            args.get('facetdirections'),
            args.get('preapplyH5_list'),
            args.get('preapplybandpassH5_list'),
            args.get('skymodel'),
            args.get('skymodelpointsource'),
            args.get('wscleanskymodel'),
            args.get('boxfile'),
            args.get('DS9cleanmaskregionfile'),
            args.get('DS9cleanmaskregionfile_exclude'),
        ),
        remove_best_outputs=args['early_stopping'],
    )
    # the CLEAN-depth record of the cycles this run replaces (the report shows it)
    if args['stop'] is not None and args['stop'] > args['start']:
        drop_auto_niter_cycles(args['start'])
    if removed_products:
        terminal_print(
            'Removed', len(removed_products), 'stale products from cycles',
            args['start'], 'and later'
        )
        logger.info(
            'Removed %d stale generated products from cycles %d and later',
            len(removed_products), args['start']
        )
        # the overview written at the start still shows them
        _write_html_overview(Path.cwd(), status="running", quiet=True)

    # SET MODEL STORAGE MANAGER
    args['modelstoragemanager'] = set_modelstoragemanager(unique_telescopes(mslist), args)

    # avgfreqstep was planned and validated before the first average() call.

    # COMPUTE PHASE-DIFF statistic
    if args['compute_phasediffstat']:
        if longbaseline and len(args['soltype_list'])<2: # of more than one soltype list, phasediff stat is generated later on in the script
            compute_phasediffstat(mslist, args)
            if args['phasediff_only']:
                return
        else:
            logger.info("--compute-phasediffstat requested but no long-baselines in dataset.")

    # set once here, preserve original mslist in case --removeinternational was set
    if args['removeinternational']:
        # used for h5_merge add_ms_stations option
        mslist_beforeremoveinternational = mslist[:]  # copy by slicing otherwise list refers to original
    else:
        mslist_beforeremoveinternational = None

    if not check_pointing_centers(mslist, args): args['phaseshiftbox'] = 'align' # set phaseshiftbox

    # AVERAGE if requested/possible
    mslist = average(mslist, args=args, freqstep=avgfreqstep, timestep=args['avgtimestep'],
                     start=args['start'], msinnchan=args['msinnchan'], msinstartchan=args['msinstartchan'],
                     phaseshiftbox=args['phaseshiftbox'], msinntimes=args['msinntimes'], msinstarttimeslot=args['msinstarttimeslot'],
                     dysco=args['dysco'], removeinternational=args['removeinternational'],
                     removemostlyflaggedstations=args['removemostlyflaggedstations'], aoflagger=args['aoflagger'], aoflagger_strategy=args['aoflagger_strategy'], aoflaggerbeforeavg=args['aoflaggerbeforeavg'],
                     metadata_compression=args['metadata_compression'], flag_antennas=args['flag_antenna_list'])

    for ms in mslist:
        compute_distance_to_pointingcenter(ms, HBAorLBA=HBAorLBA if telescope_of(ms) == 'LOFAR' else 'other',
                                           warn=longbaseline, returnval=False)

    # this needs to be done after averaging because of time averaging changing the intervals
    if args['facetdirections'] is not None:
        # Check facet directions for high memory/long solution intervals
        facetdirections_list = args['facetdirections'] if isinstance(args['facetdirections'], list) else [args['facetdirections']]
        for facetdirections in facetdirections_list:
            check_for_highmem_longsolint(mslist, facetdirections, args=args)

    # extra flagging if requested
    #if args['start'] == 0 and args['aoflagger'] and not args['aoflaggerbeforeavg']:
    #    runaoflagger(mslist, strategy=args['aoflagger_strategy'])

    # compute bandwidth and time smearing
    report_bandwidth_smearing(mslist, args['imsize'])
    report_time_smearing(mslist, args['imsize'])
 
    # backup flagging column for option --restoreflags if needed
    if args['restoreflags']:
        for ms in mslist:
            create_backup_flag_col(ms)

    # LOG INPUT SETTINGS
    if args['stack']:
        check_stack_frequency_axes(mslist)  # after averaging, before any stack output
        _write_stack_imaging_group_manifest(mslist)
    logbasicinfo(args, fitsmask, mslist, facetselfcal_version, sys.argv)
    # on a restart, add the plot variants that the HTML overview uses to the cycles imaged before
    # (by an older facetselfcal version they may be missing)
    if args['start'] > 0:
        for msim_id, _ in enumerate(nested_mslistforimaging(mslist, stack=args['stack'])):
            backfill_plot_variants(args['start'], args,
                                   stackstr='_stack' + str(msim_id).zfill(2) if args['stack'] else '')
    _write_html_overview(Path.cwd(), status="running", quiet=True)

    # Make starting skymodel from TGSS or VLASS survey if requested

    args, tgssfitsfile = set_skymodels_external_surveys(args, mslist)

    nchan_list, solint_list, BLsmooth_list, smoothnessconstraint_list, smoothnessreffrequency_list, \
        smoothnessspectralexponent_list, smoothnessrefdistance_list, \
        antennaconstraint_list, resetsols_list, resetdir_list, soltypecycles_list, \
        uvmin_list, uvmax_list, uvminim_list, uvmaxim_list, normamps_list, solve_msinnchan_list, \
        solve_msinstartchan_list, antenna_averaging_factors_list, antenna_smoothness_factors_list = \
        setinitial_solint(mslist, options)

    check_antenna_factors(antenna_averaging_factors_list, antenna_smoothness_factors_list, \
                          mslist, args['facetdirections'], args)

    # Get restoring beam for DDFACET in case it is needed
    restoringbeam = calculate_restoringbeam(mslist, LBA)

    # set once here, will be updated in the loop below if phaseup is requested
    if args['phaseupstations'] is not None:
        # used for h5_merge add_CS option
        mslist_beforephaseup = mslist[:]  # note copy by slicing otherwise list refers to original
    else:
        mslist_beforephaseup = None

    # extra smearing flagging
    if args['flagtimesmeared'] and args['start'] == 0:
        for ms in mslist:
            flag_smeared_data(ms)
    
    # flag autocorrelations for MeerKAT (these are not flagged by the SDP pipeline)
    if 'MeerKAT' in unique_telescopes(mslist) and args['start'] == 0:
        flag_autocorr(mslist_of_telescope(mslist, 'MeerKAT'))
  
    wsclean_h5list = []
    facetregionfile = None
    soltypelist_includedir = (np.array([[None] * len(args['soltype_list'])] * len(mslist))).T.tolist() # so that this variable is at least defined for DI solves or in case is is not in the facetdirections input
    modeldatacolumns = []
    if args['stack']:
        fitsmask_list = [None] * len(mslist)
    else:
        fitsmask_list = [
            fitsmask]  # *len(mslist) last part not needed because of the enumerate(nested_mslistforimaging(mslist, stack=args['stack']))

    if args['groupms_h5facetspeedup'] and args['start'] == 0 and len(mslist) > 1:
        concat_ms_wsclean_facetimaging(mslist)
    

    # a new run: the direction products of an earlier run in this directory do not apply
    if args['start'] == 0:
        remove_previous_run_directions(keep=[args['facetdirections']] if isinstance(args['facetdirections'], str)
                                       else (args['facetdirections'] or []))

    # create ./facet_regions/facets.reg so we have it avaialble for image000
    # so that we can use WSClean facet mode, but without having h5 DDE solutions
    if args['facetdirections'] is not None and args['start'] == 0:
        facetdirections_list = args['facetdirections'] if isinstance(args['facetdirections'], list) else [args['facetdirections']]
        create_facet_directions(None, 0, args=args, ms=mslist[0], imsize=args['imsize'],
                                pixelscale=args['pixelscale'], facetdirections=facetdirections_list[0])
        facetregionfile = 'facet_regions/facets.reg'  # so when making image000 we can use it without having h5 DDE solutions

    if args['start'] > 0 and  args['stop'] == args['start'] and args['remove_outside_center']:
        terminal_print('Only doing an imaging and extract step')
        remove_outside_center_only = True
    else:
        remove_outside_center_only = False

    if args['start'] > 0 and  args['stop'] == args['start'] and args['createresidualdatacolumn']:
        terminal_print('Only creating RESIDUAL_DATA')
        createresidualdatacolumn_only = True
    else:
        createresidualdatacolumn_only = False

    # check if we can use -apply-facet-beam or disable_primary_beam needs to be set
    check_applyfacetbeam(mslist, args['imsize'], args['pixelscale'], args, \
                         enlarge_safe_FoV_diameter=args['enlarge_safe_FoV_diameter'])

    # download MWS primary beam model if needed
    if 'MWA' in unique_telescopes(mslist) and not args['disable_primary_beam']:
        download_MWA_beam_model()

    # compute flagging statistics for the MS list and log the results to selfcal.log
    # reports the total percentage of data flagged in the MS and list the antennas that are fully flagged
    if args['start'] == 0:
        compute_flagging_statistics(mslist)
        record_data_quality(mslist, 'start')

    # Insert MS history from facetselfcal
    for ms in mslist:
        insert_history_ms(ms, parse_input_args(options), appver=facetselfcal_version)

    # --auto-tapertukey: record before the loop whether the uv range/taper were set by hand,
    # so that the values set by the automatic trigger itself do not count as manual
    auto_tapertukey_user_set = args['uvmaxim'] is not None or args['tapertukey'] is not None
    args['auto_tapertukey_active'] = False
    if args['auto_tapertukey']:
        blocker = auto_tapertukey_blocker(args, auto_tapertukey_user_set)
        if blocker is not None:
            logger.info('--auto-tapertukey is not used: ' + blocker)
            terminal_print('--auto-tapertukey is not used: ' + blocker)

    # --auto-niter: --niter (or the automatic value) is the starting value; on a restart the earlier
    # run's raised niter is taken up in the loop (restart_niter, checked in makeimage)
    args['niter_start'] = args['niter']

    # --auto-ddpsfgrid: a --ddpsfgrid given by hand wins; remember the parallel deconvolution without the grid
    auto_ddpsfgrid_user_set = args['ddpsfgrid'] is not None
    paralleldeconvolution_base = args['paralleldeconvolution']

    # --auto-wrnnls: continue in WR-NNLS-CLEAN mode after a restart if it was already on
    args['wrnnls_active'] = False
    if args['auto_wrnnls']:
        blocker = auto_wrnnls_blocker(args)
        if blocker is not None:
            logger.info('--auto-wrnnls is not used: ' + blocker)
            terminal_print('--auto-wrnnls is not used: ' + blocker)
        else:
            wrnnls_state = wrnnls.load_state()
            if wrnnls_state is not None and 0 < wrnnls_state['start_cycle'] <= args['start']:
                args['wrnnls_active'] = True
                terminal_print('--auto-wrnnls: continuing with WR-NNLS-CLEAN (on since cycle '
                               + str(wrnnls_state['start_cycle']) + ')')
                if args['wrnnls_gridshift'] and wrnnls_state.get('image_shift'):
                    # the shift puts the source on a pixel centre for one pixel scale only
                    if abs(wrnnls_state.get('image_shift_pixelscale', args['pixelscale']) - float(args['pixelscale'])) < 1e-6:
                        args['image_shift'] = wrnnls_state['image_shift']
                        terminal_print('--auto-wrnnls: image grid shift ' + args['image_shift'])
                    else:
                        terminal_print('--auto-wrnnls: pixel scale changed since the grid shift was determined; '
                                       'it is determined again')
                # with --DDE the fit needs a direction-dependent PSF (-dd-psf-grid)
                ensure_wrnnls_ddpsfgrid(args, paralleldeconvolution_base)

    # ----- START SELFCAL LOOP -----
    global _STOP_REQUEST_CYCLE
    noise_history = {}  # {(stackstr, cycle): image rms} for --stop-noise-increase-factor
    stop_for_noise_divergence = False
    stop_for_early_stopping = False
    stop_fixed_by_request = False  # --stop changed during the run by a misc/stop request
    fullpol_cycle = None  # last cycle with a full-pol image (--makeimage-fullpol)
    # merged solutions of cycle 0: only their axes are used, for the identity solutions when cycle 0 is the best
    early_stopping_template_h5 = 'h5_solutions/merged_selfcalcycle000_' + os.path.basename(mslist[0]) + '.h5'
    for i in range(args['start'], 999):  # large number, will break when i >= args['stop']-1
        logger.info('Starting self-calibration cycle %d' % i)
        if get_resource_monitor() is not None:
            get_resource_monitor().set_cycle(i)
        # the start of a (restarted) run: beam correction, pre-apply; later cycles: updates from
        # the previous image
        set_resource_phase('prepare' if i == args['start'] else 'analysis')
        # UPDATE REMOVENEGATIVEFROMMODEL SETTING, 
        # for high dynamic range it is better to keep negative clean components (based on a very clear test case)
        if args['autoupdate_removenegativefrommodel'] and i > 1 and not args['DDE']:
            args['removenegativefrommodel'] = False
        if args['autoupdate_removenegativefrommodel'] and args[
            'DDE']:  # never remove negative clean components for a DDE solve
            args['removenegativefrommodel'] = False
        if args['autoupdate_removenegativefrommodel'] and 'MeerKAT' in unique_telescopes(mslist):
            # never remove negative clean components for MeerKAT as the image quality is already very good
            # (also when MeerKAT data are combined with data from other telescopes)
            args['removenegativefrommodel'] = False

        # AUTOMATICALLY PICKUP PREVIOUS MASK (in case of a restart) and trigger multiscale
        if (i > 0) and (args['fitsmask'] is None):
            fitsmask, fitsmask_list = set_fitsmask_restart(i, mslist, args)
            # update to multiscale cleaning if large island is present
            args['multiscale'] = multiscale_trigger(fitsmask, args)
            # update uvmin if allowed/requested
            update_uvmin(fitsmask, longbaseline, LBA, args, telescope=single_telescope(mslist))
            # update channelsout
            args['channelsout'] = update_channelsout(i - 1, mslist, args)
            # update fitspectralpol
            args['fitspectralpol'] = update_fitspectralpol(args)
        # AUTOMATIC IMAGING UPGRADES FROM THE PREVIOUS IMAGE (also on a restart with --start, with or without --fitsmask)
        if i > 0:
            # switch on the outer Tukey taper if the dynamic range is high enough
            update_tapertukey(i - 1, mslist, args, auto_tapertukey_user_set)
            # direction-dependent PSF grid from the dynamic range and the w coordinates
            update_ddpsfgrid(i - 1, mslist, args, auto_ddpsfgrid_user_set, paralleldeconvolution_base)
            # switch on WR-NNLS-CLEAN (positive model + CLEAN) if the dynamic range is high enough
            update_wrnnls(i - 1, mslist, args, fitsmask=fitsmask)
            # with --DDE the WR-NNLS fit needs a direction-dependent PSF (-dd-psf-grid)
            ensure_wrnnls_ddpsfgrid(args, paralleldeconvolution_base)
            # --auto-niter: on a restart take up the niter of the earlier run (kept if the CLEAN settings match)
            if i == args['start']:
                restart_niter(i, args)

        # BEAM CORRECTION AND/OR CONVERT TO CIRCULAR/LINEAR CORRELATIONS
        for ms in mslist:
            if ((args['docircular'] or args['dolinear']) or (set_beamcor(ms, args['beamcor'], args))) and (i == 0):
                beamcor_and_lin2circ(ms, args, dysco=args['dysco'],
                                     beam=set_beamcor(ms, args['beamcor'], args),
                                     lin2circ=args['docircular'],
                                     circ2lin=args['dolinear'],
                                     losotobeamlib=args['losotobeamcor_beamlib'], idg=args['idg'],
                                     metadata_compression=args['metadata_compression'])

        # PHASE-UP if requested
        if args['phaseupstations'] is not None:
            if (i == 0) or (i == args['start']):
                mslist = phaseup(mslist, datacolumn='DATA', superstation=args['phaseupstations'],
                                 start=i, dysco=args['dysco'], metadata_compression=args['metadata_compression'])

        # PRE-APPLY BANDPASS-TYPE SOLUTIONS
        if (args['preapplybandpassH5_list'][0]) is not None and i == 0:
            preapply_bandpass(args['preapplybandpassH5_list'], mslist, dysco=args['dysco'], 
                              updateweights=args['preapplybandpassH5_updateweights'])
            # write keyword to MS to indicate bandpass has been applied
            for ms in mslist:
                with table(ms, readonly=False, ack=False) as t:
                    t.putcolkeyword('DATA', 'BANDPASS_APPLIED', True)
            # read out the keyword FAKE_RLLR for the DATA column if this keyword exists
            for ms in mslist:
                fake_rllr = False # initialize variable
                with table(ms, readonly=True, ack=False) as t:
                    if 'FAKE_RLLR' in t.colkeywordnames('DATA'): # inserted by fixuGMRT_revised.py for uGMRT data
                        fake_rllr = t.getcolkeyword('DATA', 'FAKE_RLLR')
                        terminal_print('This is a MS were fake cross-hand correlations were added to the DATA column')
                        terminal_print('Because we apply a bandpass solution we need to regenerate the fake cross-hand correlations in the DATA column because otherwise the noise is not flat')
                        logger.info('Regenerating fake cross-hand correlations in the DATA column for MS %s' % ms)
                if fake_rllr:
                    variance = getVarianceRRLL(ms)  # get variance of RR and LL correlations
                    updateCrosshand(ms, variance)  # update the cross-hand correlations in the DATA column based on the RR and LL variance         
            # importantly, run AOFlagger after applying the updateCrosshand update because otherwise the bandpass structure can be imposed on the noise if fake noise was injected in the cross-hand correlations. This intrduces major unwanted flagging
            if args['aoflagger_afterbandpassapply']:
                aoflagger_column(mslist, aoflagger_strategy=args['aoflagger_strategy_afterbandpassapply'], column='DATA')

        # PRE-APPLY SOLUTIONS (from a nearby direction for example)
        if (args['preapplyH5_list'][0]) is not None and i == 0:
            preapply(args['preapplyH5_list'], mslist, dysco=args['dysco'])

        if args['stopafterpreapply']:
            terminal_print('Stopping as requested via --stopafterpreapply')
            return

        # FRESH START (--start=0): remove a CORRECTED_DATA column left in the MS (for example by an
        # earlier run with --skipbackup), so the first image is made from DATA and the old calibration
        # does not set the starting model. Cycle 0 writes a new CORRECTED_DATA after its solve.
        if i == 0 and args['start'] == 0 and not args['startfromcorrecteddata']:
            for ms in mslist:
                with table(ms, readonly=True, ack=False) as t:
                    stale = 'CORRECTED_DATA' in t.colnames()
                if stale:
                    terminal_print('Fresh start (--start=0): removing the existing CORRECTED_DATA column of ' + ms +
                                   ', the first image is made from DATA (use --startfromcorrecteddata to start from it)')
                    logger.info('Fresh start (--start=0): removed the existing CORRECTED_DATA column of %s, the first '
                                'image is made from DATA (use --startfromcorrecteddata to start from it)' % ms)
                    remove_column_ms(ms, 'CORRECTED_DATA')

        # REMOVE EXISTING MODEL COLUMNS IN CASE OF a RESTART:
        # this can be important in case the model column storage manager has changed
        if args['start'] != 0: remove_model_columns(mslist)
        
        # CALIBRATE AGAINST THE INITAL SKYMODEL (selfcalcycle 0) IF REQUESTED
        if (args['skymodel'] is not None or args['skymodelpointsource'] is not None
            or args['wscleanskymodel'] is not None or args['skymodelsetjy']) and (i == 0):
            # Function that
            # add patches for DDE predict
            # also do prepare_DDE
            if args['DDE']:
                modeldatacolumns, dde_skymodel, candidate_solints, candidate_smoothness, candidate_soltypelist_includedir = (
                    prepare_DDE(args['skymodel'], i, mslist,
                                DDE_predict='DP3', restart=False, skyview=tgssfitsfile,
                                wscleanskymodel=args['wscleanskymodel'], skymodel=args['skymodel'],
                                telescope=single_telescope(mslist)))

                if candidate_solints is not None:
                    solint_list = candidate_solints
                if candidate_smoothness is not None:
                    smoothnessconstraint_list = candidate_smoothness
                if candidate_soltypelist_includedir is not None:
                    soltypelist_includedir = candidate_soltypelist_includedir
            
            else:
                dde_skymodel = None
            wsclean_h5list = calibrateandapplycal(mslist, i, solint_list, nchan_list, 
                                                  soltypecycles_list, smoothnessconstraint_list,
                                                  smoothnessreffrequency_list,
                                                  smoothnessspectralexponent_list, smoothnessrefdistance_list,
                                                  antennaconstraint_list, resetsols_list, resetdir_list,
                                                  normamps_list, BLsmooth_list, solve_msinnchan_list, solve_msinstartchan_list,
                                                  antenna_averaging_factors_list, antenna_smoothness_factors_list,
                                                  soltypelist_includedir,
                                                  normamps=args['normampsskymodel'],
                                                  normamps_per_ms=args['normamps_per_ms'],
                                                  skymodel=args['skymodel'],
                                                  predictskywithbeam=args['predictskywithbeam'],
                                                  longbaseline=longbaseline,
                                                  skymodelsource=args['skymodelsource'],
                                                  skymodelpointsource=args['skymodelpointsource'],
                                                  wscleanskymodel=args['wscleanskymodel'], skymodelsetjy=args['skymodelsetjy'],
                                                  mslist_beforephaseup=mslist_beforephaseup,
                                                  modeldatacolumns=modeldatacolumns, dde_skymodel=dde_skymodel,
                                                  DDE_predict=set_DDE_predict_skymodel_solve(args['wscleanskymodel']),
                                                  mslist_beforeremoveinternational=mslist_beforeremoveinternational)

        # Generate phasediff stat CSV here if more than 2
        if args['compute_phasediffstat'] and len(args['soltype_list'])>=2:
            if args['solint_list'][0]=='10min':
                generate_phasediff_csv(glob.glob("h5_solutions/scalarphasediff*.h5")
                                       + glob.glob("h5_solutions/treemfphasediff*.h5"))
            else:
                terminal_print("WARNING: Cannot generate phasediff CSV because solution interval for scalarphasediff is not 10min")
        if args['phasediff_only']:
            if not args['keepmodelcolumns']:
                remove_model_columns(mslist)
                remove_wrnnls_scratch_columns(mslist, keep_residual=args['createresidualdatacolumn'])
            return

        # SET MULTISCALE
        if args['multiscale'] and i >= args['multiscale_start']:
            multiscale = True
        else:
            multiscale = False

        # RESTART FOR A DDE RUN, set modeldatacolumns and dde_skymodel
        if args['DDE'] and args['start'] != 0 and i == args['start']:
            if args['auto_directions']: args['facetdirections'] = 'directions/directions_' + str(i-1).zfill(3) + '.txt'
           
            modeldatacolumns, dde_skymodel, candidate_solints, candidate_smoothness, candidate_soltypelist_includedir = (
                prepare_DDE(args['imagename'], i, mslist,
                            DDE_predict=args['DDE_predict'], restart=True, telescope=single_telescope(mslist)))
            wsclean_h5list = list(np.load('misc/wsclean_h5list' + str(i-1).zfill(3) + '.npy'))
            # re-create facet_regions/facets.reg here
            # in a restart the number of directions from the previous facet_regions/facets.reg might not match that in the h5
            create_facet_directions(args['imagename'], i, args=args, ms=mslist[0], imsize=args['imsize'],
                            pixelscale= args['pixelscale'], via_h5=True, h5=wsclean_h5list[0])

        # RESTART FOR A DI RUN, set CORRECTED_DATA from previous selfcal cycle
        if not args['DDE'] and  args['start'] != 0 and i == args['start']: 
            applycal_restart_di(mslist, i, args)

        # EXTRACT FROM THE EXISTING IMAGE (--remove-outside-center-reuse-image): no WR-NNLS fit and no
        # imaging, the extract uses the model images of image i (made with the solutions of cycle i-1)
        if remove_outside_center_only and args['remove_outside_center_reuse_image']:
            imagebase = args['imagename'] + str(i).zfill(3)
            mfsimage = imagebase + ('-MFS-image.fits' if os.path.isfile(imagebase + '-MFS-image.fits') else '-image.fits')
            models = glob.glob(imagebase + '-????-model*.fits*') + glob.glob(imagebase + '-model*.fits*')
            if not os.path.isfile(mfsimage) or not models:
                raise SystemExit('--remove-outside-center-reuse-image: no image or model images of ' + imagebase +
                                 ' found, run without this option to make them')
            terminal_print('Extract from the existing ' + imagebase + ' (--remove-outside-center-reuse-image), '
                           'imaging skipped')
            logger.info('Extract from the existing %s (--remove-outside-center-reuse-image), imaging skipped', imagebase)
            gunzip_model_images(imagebase)
            remove_outside_box(mslist, imagebase, args['pixelscale'],
                               args['imsize'], args['channelsout'], single_dual_speedup=args['single_dual_speedup'],
                               dysco=args['dysco'], userbox=args['remove_outside_center_box'], idg=args['idg'],
                               h5list=wsclean_h5list,
                               facetregionfile='facet_regions/facets.reg' if len(modeldatacolumns) > 1 else facetregionfile,
                               disable_primary_beam=args['disable_primary_beam'],
                               parallelgridding=args['parallelgridding'],
                               metadata_compression=args['metadata_compression'],
                               avgtimestep=args['remove_outside_center_avgtimestep'],
                               avgfreqstep=args['remove_outside_center_avgfreqstep'],
                               ddcor=not args['remove_outside_center_noddcor'],
                               predict_maxms=args['remove_outside_center_predict_maxms'],
                               corrected_h5list=merged_h5_of_cycle(mslist, i - 1))
            # remove_outside_box gzips the model images itself
            if not args['keepmodelcolumns']:
                remove_model_columns(mslist)
                remove_wrnnls_scratch_columns(mslist, keep_residual=args['createresidualdatacolumn'])
            return

        #  --- START IMAGING PART ---
        # imaging and prediction mark themselves; masks, plots and image checks in between are analysis
        set_resource_phase('analysis')
        # WR-NNLS: fit the positive model and subtract it from the data before the CLEAN (--auto-wrnnls)
        wrnnls_xs = None
        if args['wrnnls_active'] and i > 0:
            wrnnls_xs = prepare_wrnnls_imaging(i, mslist, wsclean_h5list,
                                               'facet_regions/facets.reg' if len(modeldatacolumns) > 1 else None,
                                               fitsmask=fitsmask)
        for msim_id, mslistim in enumerate(nested_mslistforimaging(mslist, stack=args['stack'])):
            if args['stack']:
                stackstr = '_stack' + str(msim_id).zfill(2)
            else:
                stackstr = ''  # empty string
            if len(modeldatacolumns) > 1:
                facetregionfile = 'facet_regions/facets.reg'
            # else:
            # if args['DDE'] and i == 0: # we are making image000 without having DDE solutions yet
            # if telescope == 'LOFAR' and not args['disable_IDG_DDE_predict']: # so image000 has model-pb
            #    args['idg'] = True
            makeimage(mslistim, args['imagename'] + str(i).zfill(3) + stackstr,
                      args['pixelscale'], args['imsize'],
                      args['channelsout'], args['niter'], args['robust'],
                      multiscale=multiscale, idg=args['idg'], fitsmask=fitsmask_list[msim_id],
                      uvminim=args['uvminim'], predict=not args['stopafterskysolve'],
                      fitspectralpol=args['fitspectralpol'], uvmaxim=args['uvmaxim'],
                      restoringbeam=restoringbeam, automask=automaskthreshold_selfcalcycle[i],
                      removenegativecc=args['removenegativefrommodel'],
                      paralleldeconvolution=args['paralleldeconvolution'],
                      parallelgridding=args['parallelgridding'],
                      h5list=wsclean_h5list, selfcalcycle=i,
                      facetregionfile=facetregionfile, DDEimaging=args['DDE'],
                      stack=args['stack'],
                      disable_primarybeam_image=args['disable_primary_beam'],
                      disable_primarybeam_predict=args['disable_primary_beam'],
                      fulljones_h5_facetbeam=not args['single_dual_speedup'],
                      forced_imcol=None if wrnnls_xs is None else 'WRNNLS_DATA', wrnnls_model=wrnnls_xs)
            
            if remove_outside_center_only or createresidualdatacolumn_only:
                # this branch returns before the regular PLOT IMAGE step below, plot the image here
                _plot_final_image(i, args, stackstr, fitsmask_list[msim_id], facetregionfile)

                if createresidualdatacolumn_only:
                    create_residual_data_column(mslist, args['imagename'] + str(i).zfill(3), 
                                           args['pixelscale'], args['imsize'], 
                                           args['channelsout'], 
                                           single_dual_speedup=args['single_dual_speedup'],
                                           dysco=args['dysco'], idg=args['idg'],
                                           h5list=wsclean_h5list, facetregionfile=facetregionfile,
                                           disable_primary_beam=args['disable_primary_beam'], 
                                           parallelgridding=args['parallelgridding'])
                    if args['compute_weightspectrum']:
                        for ms in mslist:
                            cmdw = ['python', f'{submodpath}/uGMRTSetWeights.py', '-f', '12', ms]
                            subprocess.run(cmdw, check=True) 

                if remove_outside_center_only:
                    remove_outside_box(mslist, args['imagename'] + str(i).zfill(3), args['pixelscale'],
                                       args['imsize'], args['channelsout'], single_dual_speedup=args['single_dual_speedup'],
                                       dysco=args['dysco'], userbox=args['remove_outside_center_box'], idg=args['idg'],
                                       h5list=wsclean_h5list, facetregionfile=facetregionfile,
                                       disable_primary_beam=args['disable_primary_beam'], 
                                       parallelgridding=args['parallelgridding'],
                                       metadata_compression=args['metadata_compression'], 
                                       avgtimestep=args['remove_outside_center_avgtimestep'],
                                       avgfreqstep=args['remove_outside_center_avgfreqstep'],
                                       ddcor=not args['remove_outside_center_noddcor'],
                                       predict_maxms=args['remove_outside_center_predict_maxms'],
                                       corrected_h5list=merged_h5_of_cycle(mslist, i - 1))
                  
                if not args['keepmodelcolumns']:
                    remove_model_columns(mslist)
                    remove_wrnnls_scratch_columns(mslist, keep_residual=args['createresidualdatacolumn'])
                return
            
            # args['idg'] = idgin # set back
            if args['makeimage_ILTlowres_HBA']:
                if args['phaseupstations'] is None:
                    briggslowres = -1.5
                else:
                    briggslowres = -0.5
                makeimage(mslistim, args['imagename'] + '1.2arcsectaper' + str(i).zfill(3) + stackstr,
                          args['pixelscale'], args['imsize'],
                          args['channelsout'], args['niter'], briggslowres, uvtaper='1.2arcsec',
                          multiscale=multiscale, idg=args['idg'], fitsmask=fitsmask_list[msim_id],
                          uvminim=args['uvminim'], uvmaxim=args['uvmaxim'], fitspectralpol=args['fitspectralpol'],
                          automask=automaskthreshold_selfcalcycle[i], removenegativecc=False,
                          predict=False,
                          paralleldeconvolution=args['paralleldeconvolution'],
                          parallelgridding=args['parallelgridding'],
                          h5list=wsclean_h5list, stack=args['stack'],
                          disable_primarybeam_image=args['disable_primary_beam'],
                          disable_primarybeam_predict=args['disable_primary_beam'],
                          fulljones_h5_facetbeam=not args['single_dual_speedup'])
            # only make full-pol images for the first and last selfcal cycle to save compute time
            if args['makeimage_fullpol'] and (i == 0 or i == args['stop'] - 1):
                make_fullpol_image(mslistim, i, stackstr, fitsmask_list[msim_id],
                                   automaskthreshold_selfcalcycle[i], multiscale, wsclean_h5list, facetregionfile)
                fullpol_cycle = i

            # WARN ABOUT OUTPUT CHANNELS WITH ALMOST NO DATA (ripple across the MFS image)
            try:
                warn_low_weight_channels(args['imagename'] + str(i).zfill(3) + stackstr, mslistim)
            except Exception as e:  # a diagnostic only, never stop the run for it
                logger.info('Check of the channel weights skipped: %s' % e)

            # PLOT IMAGE
            plotimage(i, args, stackstr, mask=fitsmask_list[msim_id], regionfile='facet_regions/facets.reg' if (args['DDE'] and facetregionfile is not None) else None)
            _refresh_html_overview()  # show the new cycle image

            # CHECK FOR A DIVERGED CALIBRATION (--stop-noise-increase-factor)
            if not stop_for_noise_divergence:
                diverged, noise_ratio, best_cycle, noise_cycles = check_noise_divergence(
                    i, args, stackstr, noise_history, args['stop_noise_increase_factor'])
                if noise_ratio is not None:
                    logger.info('Image noise check%s: cycle %d noise %.3e Jy/beam is %.2f times the lowest '
                                'earlier noise (cycle %d); limit %g' % (' ' + stackstr if stackstr else '', i,
                                noise_cycles[i], noise_ratio, best_cycle, args['stop_noise_increase_factor']))
                if diverged:
                    stop_for_noise_divergence = True
                    report_noise_divergence(i, stackstr, noise_ratio, best_cycle, noise_cycles)
        #  --- END IMAGING PART ---

        # HOW DEEP THE IMAGE WAS CLEANED: WSCLEAN STOP REASON AND NEEDED NITER (next niter with --auto-niter)
        niter_check(i, mslist, args)
        _record_stripes(i, args)

        # STOP IF THE CALIBRATION DIVERGED, before the solve and flagging of this cycle
        if stop_for_noise_divergence:
            break

        # RUN AOFLAGGER ON THE RESIDUAL DATA COLUMN IF REQUESTED
        if i in args['aoflagger_residualdata_selfcalcycle_list'] and args['aoflagger_residualdata']:
            create_residual_data_column(mslist, args['imagename'] + str(i).zfill(3), 
                                        args['pixelscale'], args['imsize'], 
                                        args['channelsout'], 
                                        single_dual_speedup=args['single_dual_speedup'],
                                        dysco=args['dysco'], idg=args['idg'],
                                        h5list=wsclean_h5list, facetregionfile=facetregionfile,
                                        disable_primary_beam=args['disable_primary_beam'], 
                                        parallelgridding=args['parallelgridding'])
            
            aoflagger_column(mslist, aoflagger_strategy=args['aoflagger_strategy_residualdata'], column='RESIDUAL_DATA')

        # FLAG CONSTANT INTERFERENCE NEAR u=0 IF REQUESTED (stripes in the image)
        if args['flag_constant_interference'] and i in args['flag_constant_interference_selfcalcycle_list']:
            for ms in mslist:
                try:
                    flag_constant_interference(ms, i, plotdir='solution_plots_' + os.path.basename(ms))
                except Exception as e:  # the calibration can go on without these flags
                    logger.warning('Constant interference not flagged in %s: %s' % (ms, e))
                    terminal_print('WARNING: constant interference not flagged in', ms, ':', e)

        modeldatacolumns = []
        if args['DDE']:
            if args['auto_directions']: args['facetdirections'] = auto_direction(i, freq=freq, telescope=single_telescope(mslist))
            modeldatacolumns, dde_skymodel, candidate_solints, candidate_smoothness, \
            candidate_soltypelist_includedir = prepare_DDE(args['imagename'], i, mslist, \
            DDE_predict=args['DDE_predict'], telescope=single_telescope(mslist))

            if candidate_solints is not None:
                solint_list = candidate_solints
            if candidate_smoothness is not None:
                smoothnessconstraint_list = candidate_smoothness
            if candidate_soltypelist_includedir is not None:
                soltypelist_includedir = candidate_soltypelist_includedir

        else:
            dde_skymodel = None
        # compress model images with gzip to save space
        gzip_model_images(args['imagename'] + str(i).zfill(3))
        if args['compress_channel_images']:  # channel and beam images: FITS tile compression
            compress_fits_images(args['imagename'] + str(i).zfill(3), quantize_level=args['channel_image_quantize_level'])
        if args['compress_h5']:  # solution files written after the merge (lossless)
            compress_h5_directory('h5_solutions')

        if args['stopafterskysolve']:
            terminal_print('Stopping as requested via --stopafterskysolve')
            if not args['keepmodelcolumns']:
                remove_model_columns(mslist)
                remove_wrnnls_scratch_columns(mslist, keep_residual=args['createresidualdatacolumn'])
            return
        
        # COMPUTE BANDPASS IF REQUESTED
        if args['bandpass'] and args['bandpass_stop'] == 0: 
            terminal_print('Stopping as requested via --bandpass and compute bandpass')
            for parmdb_id, parmdb in enumerate(create_mergeparmdbname(mslist, i, skymodelsolve=True)):
                run(losoto_command() + ' ' + parmdb + ' ' + create_losoto_bandpassparset('a&p', mslist[parmdb_id], parmdb, skip_solution_plotting=args["skip_solution_plotting"]))
                set_weights_h5_to_one(parmdb)
                if os.path.isfile(parmdb.replace('h5_solutions/merged_', 'h5_solutions/bandpass_')):
                    # remove existing bandpass file
                    Path(parmdb.replace('h5_solutions/merged_', 'h5_solutions/bandpass_')).unlink(missing_ok=True)
                Path(parmdb).rename(parmdb.replace('h5_solutions/merged_', 'h5_solutions/bandpass_'))    
            if not args['keepmodelcolumns']:
                remove_model_columns(mslist)
                remove_wrnnls_scratch_columns(mslist, keep_residual=args['createresidualdatacolumn'])
            return

        # RUN AOFLAGGER ON THE CORRECTED DATA COLUMN IF REQUESTED
        if i in args['aoflagger_correcteddata_selfcalcycle_list'] and args['aoflagger_correcteddata']:
            aoflagger_column(mslist, aoflagger_strategy=args['aoflagger_strategy_correcteddata'], column='CORRECTED_DATA')

        # CHECK FOR HIGH DYNAMIC RANGE DATA AND ADJUST SETTINGS (DI-SOLVES ONLY)
        stop_before_highDR = args['stop']
        soltypecycles_list, solint_list, smoothnessconstraint_list, automaskthreshold_selfcalcycle, maskthreshold_selfcalcycle = autodetect_highDR(i, mslist, single_telescope(mslist), soltypecycles_list, solint_list, smoothnessconstraint_list, args, stop_fixed=stop_fixed_by_request)
        if args['stop'] != stop_before_highDR:
            _write_full_config(args)  # record the new number of cycles (also copied into the merged h5parms)
        # --auto polalign: in the last two cycles of the (possibly changed) number of cycles
        update_auto_polalign_start(i, mslist, soltypecycles_list)

        # REDETERMINE SOLINTS IF REQUESTED
        if (i >= 0) and (args['usemodeldataforsolints']):
            terminal_print('Recomputing solints .... ')
            nchan_list, solint_list, BLsmooth_list, smoothnessconstraint_list, smoothnessreffrequency_list, \
                smoothnessspectralexponent_list, smoothnessrefdistance_list, \
                antennaconstraint_list, resetsols_list, resetdir_list, \
                soltypecycles_list, normamps_list = \
                auto_determinesolints(mslist, args['soltype_list'],
                                      longbaseline, LBA,
                                      innchan_list=nchan_list, insolint_list=solint_list,
                                      insmoothnessconstraint_list=smoothnessconstraint_list,
                                      insmoothnessreffrequency_list=smoothnessreffrequency_list,
                                      insmoothnessspectralexponent_list=smoothnessspectralexponent_list,
                                      insmoothnessrefdistance_list=smoothnessrefdistance_list,
                                      inantennaconstraint_list=antennaconstraint_list,
                                      inresetsols_list=resetsols_list,
                                      inresetdir_list=resetdir_list,
                                      innormamps_list=normamps_list,
                                      inBLsmooth_list=BLsmooth_list,
                                      insoltypecycles_list=soltypecycles_list, redo=True,
                                      tecfactorsolint=args['tecfactorsolint'],
                                      gainfactorsolint=args['gainfactorsolint'],
                                      gainfactorsmoothness=args['gainfactorsmoothness'],
                                      phasefactorsolint=args['phasefactorsolint'],
                                      delaycal=args['delaycal'])

        # SOLVE WEIGHTS FROM THE IMAGING WEIGHTS IF REQUESTED (recomputed when the noise weights or flags changed)
        if args['solve_imaging_weights']:
            update_solve_imaging_weights(
                mslist, force=args['compute_weightspectrum']
                or (i in args['aoflagger_residualdata_selfcalcycle_list'] and args['aoflagger_residualdata'])
                or (i in args['flag_constant_interference_selfcalcycle_list'] and args['flag_constant_interference'])
                or (i in args['aoflagger_correcteddata_selfcalcycle_list'] and args['aoflagger_correcteddata']))

        # --auto for the GMRT: wider solution intervals if the solutions are noisy, smoothness constraint in the last cycles
        auto_gmrt.update_solves(i, mslist, np.ptp(get_chan_freqs(mslist[0])), args, nchan_list, solint_list,
                                smoothnessconstraint_list)

        # CALIBRATE AND APPLYCAL
        wsclean_h5list = calibrateandapplycal(mslist, i, solint_list, nchan_list, 
                                              soltypecycles_list,
                                              smoothnessconstraint_list, smoothnessreffrequency_list,
                                              smoothnessspectralexponent_list, smoothnessrefdistance_list,
                                              antennaconstraint_list, resetsols_list, resetdir_list,
                                              normamps_list, BLsmooth_list,
                                              solve_msinnchan_list, solve_msinstartchan_list,
                                              antenna_averaging_factors_list, antenna_smoothness_factors_list,
                                              soltypelist_includedir,
                                              normamps=args['normampsskymodel'] if args['keepusingstartingskymodel'] else args['normamps'],
                                              normamps_per_ms=args['normamps_per_ms'],
                                              skymodel=args['skymodel'] if args['keepusingstartingskymodel'] else None,
                                              skymodelpointsource=args['skymodelpointsource'] if args['keepusingstartingskymodel'] else None,
                                              wscleanskymodel=args['wscleanskymodel'] if args['keepusingstartingskymodel'] else None, 
                                              skymodelsetjy=args['skymodelsetjy'] if args['keepusingstartingskymodel'] else False,
                                              longbaseline=longbaseline,
                                              predictskywithbeam=args['predictskywithbeam'], skymodelsource=args['skymodelsource'],                                          
                                              mslist_beforephaseup=mslist_beforephaseup,
                                              modeldatacolumns=modeldatacolumns, dde_skymodel=dde_skymodel,
                                              DDE_predict=args['DDE_predict'],
                                              mslist_beforeremoveinternational=mslist_beforeremoveinternational)


        if args['bandpass'] and i >=args['bandpass_stop']: 
            terminal_print('Stopping as requested via --bandpass and compute bandpass')
            for parmdb_id, parmdb in enumerate(create_mergeparmdbname(mslist, i, skymodelsolve=True)):
                run(losoto_command() + ' ' + parmdb + ' ' + create_losoto_bandpassparset('a&p', mslist[parmdb_id], parmdb, skip_solution_plotting=args["skip_solution_plotting"]))
                set_weights_h5_to_one(parmdb)
                if os.path.isfile(parmdb.replace('h5_solutions/merged_', 'h5_solutions/bandpass_')):
                    # remove existing bandpass file
                    Path(parmdb.replace('h5_solutions/merged_', 'h5_solutions/bandpass_')).unlink(missing_ok=True)
                Path(parmdb).rename(parmdb.replace('h5_solutions/merged_', 'h5_solutions/bandpass_'))
            if not args['keepmodelcolumns']:
                remove_model_columns(mslist)
                remove_wrnnls_scratch_columns(mslist, keep_residual=args['createresidualdatacolumn'])
            return

        # BASELINE-BASED CALIBRATION IF REQUESTED
        if args['blcal_cycles'] is not None and i in args['blcal_cycles']:
            run_blcal(mslist, i, h5list=wsclean_h5list)

        # UPDATE UVMIN IF ALLOWED/REQUESTED
        update_uvmin(fitsmask, longbaseline, LBA, args, telescope=single_telescope(mslist))

        # UPDATE FITSMASK IF ALLOWED/REQUESTED
        # extended-emission mask parameters exist for LOFAR and MeerKAT; with several telescopes use
        # the LOFAR ones if LOFAR data are included, otherwise MeerKAT
        mask_telescopes = unique_telescopes(mslist)
        mask_telescope = next((tel for tel in ['LOFAR', 'MeerKAT'] if tel in mask_telescopes),
                              single_telescope(mslist))
        fitsmask, fitsmask_list, imagename = update_fitsmask(fitsmask, maskthreshold_selfcalcycle, i, args, mslist, mask_telescope, longbaseline)

        # UPDATE TO MULTISCALE CLEANING IF LARGE ISLAND IS PRESENT
        args['multiscale'] = multiscale_trigger(fitsmask, args)

        # SWITCH ON THE OUTER TUKEY TAPER IF THE DYNAMIC RANGE IS HIGH ENOUGH (--auto-tapertukey)
        update_tapertukey(i, mslist, args, auto_tapertukey_user_set)
        # UPDATE THE DIRECTION-DEPENDENT PSF GRID (--auto-ddpsfgrid)
        update_ddpsfgrid(i, mslist, args, auto_ddpsfgrid_user_set, paralleldeconvolution_base)
        # SWITCH ON WR-NNLS-CLEAN IF THE DYNAMIC RANGE IS HIGH ENOUGH (--auto-wrnnls)
        update_wrnnls(i, mslist, args, fitsmask=fitsmask)
        # WITH --DDE THE WR-NNLS FIT NEEDS A DIRECTION-DEPENDENT PSF (-dd-psf-grid)
        ensure_wrnnls_ddpsfgrid(args, paralleldeconvolution_base)
        # RAISE NITER IF IT STOPPED CLEAN SHORT OF THE FINAL THRESHOLD (--auto-niter)
        update_niter(i, args)

        # UPDATE CHANNELSOUT
        args['channelsout'] = update_channelsout(i, mslist, args)

        # UPDATE FITSPECTRALPOL
        args['fitspectralpol'] = update_fitspectralpol(args)

        # CHANGE THE NUMBER OF CYCLES IF REQUESTED (misc/stop in the run or mirror directory)
        requested_stop, request_messages = apply_stop_request(Path.cwd(), i, args['stop'], mirror=_HTML_MIRROR)
        for level, message in request_messages:
            terminal_print(('WARNING: ' if level == 'warning' else '') + message)
            getattr(logger, level)(message)
        if requested_stop is not None:
            stop_fixed_by_request = True
            if requested_stop != args['stop']:
                # a request that ends the run before the planned last cycle: "stopped on request"
                if requested_stop < args['stop'] and i >= requested_stop - 1:
                    _STOP_REQUEST_CYCLE = i
                args['stop'] = requested_stop
                # the per-cycle (auto-)mask thresholds cover args['stop'] + 1 cycles
                maskthreshold_selfcalcycle, automaskthreshold_selfcalcycle = mask_threshold_lists(args)
                _write_full_config(args)  # record the new number of cycles (also copied into the merged h5parms)

        # Get additional diagnostics and/or early-stopping --> in particular useful for calibrator selection and automation
        # (after the stop request, so the best outputs are also saved when the run ends early on request)
        stop_for_early_stopping = False
        if args['early_stopping'] and len(mslist)>1:
            logger.info("WARNING: --early-stopping not yet developed for multiple input MeasurementSets.\nSkipping early-stopping evaluation.")

        elif args['early_stopping']:
            images, skymodels, mergedh5 = get_images_solutions('fits_images', 'h5_solutions')
            stop_for_early_stopping = early_stopping(station='international' if longbaseline else 'alldutch',
                                                     cycle=i,
                                                     start_cycle=args['start'],
                                                     end_cycle=args['stop'],
                                                     nn_model_cache=args['nn_model_cache'],
                                                     skip_neural_network=args['nn_model_cache'] is None,
                                                     images=images,
                                                     skymodels=skymodels,
                                                     mergedh5=mergedh5,
                                                     template_h5=early_stopping_template_h5)

        # CHANGE SETTINGS IF REQUESTED (misc/update_settings): continue with the next cycle in a new process
        settings_restart = _settings_update(i, stopping=stop_for_early_stopping or i >= args['stop'] - 1)

        # values a restart without --stop uses, and the command that continues the run
        save_restart_state(Path.cwd(), stop=args['stop'], last_cycle=i)
        try:
            if settings_restart is not None:
                options, configpath = settings_restart
                write_restart_command(Path.cwd(), [sys.argv[0]] + options, i + 1, args['stop'],
                                      configpath=str(configpath))
            else:
                write_restart_command(Path.cwd(), sys.argv, i + 1, args['stop'], configpath=args['configpath'])
        except OSError as exc:
            logger.warning('Could not write misc/restart_command.txt: %s', exc)

        _write_html_overview(Path.cwd(), status="running", cycle=i)
        if settings_restart is not None:
            raise SettingsRestart()
        if stop_for_early_stopping:
            _STOP_REQUEST_CYCLE = None  # early stopping decided first
            break

        # STOP IF REQUESTED (>=: also stops when stop is lowered below the current cycle during the run)
        if i >= args['stop']-1:
            if _STOP_REQUEST_CYCLE is not None:
                terminal_print('Stopped after cycle {} on request (misc/stop)'.format(i))
            else:
                terminal_print('Reached requested stop selfcal cycle')
            break    

    # Early stopping, or a stop request that lowered --stop, means the final cycle had no full-pol
    # image made: image the data with the final solutions applied instead (early stopping is
    # single-MS only, so no stacking)
    if (args['makeimage_fullpol'] and (stop_for_early_stopping or _STOP_REQUEST_CYCLE is not None)
            and fullpol_cycle != i and i != 0):
        make_fullpol_image(mslistim, i + 1, '', fitsmask,
                           automaskthreshold_selfcalcycle[i], multiscale, wsclean_h5list, facetregionfile)

    # with early stopping, keep the best cycle before the calibration diverged
    if args['early_stopping'] and stop_for_noise_divergence and len(mslist) == 1:
        images, skymodels, mergedh5 = get_images_solutions('fits_images', 'h5_solutions')
        save_best_after_divergence(images, skymodels, mergedh5, i, early_stopping_template_h5)

    # Collect h5 files
    h5s = []
    if args['early_stopping']:
        h5s += glob.glob('h5_solutions/best_*solutions.h5')
        if not h5s:
            reason = ('it is not yet developed for multiple input MeasurementSets' if len(mslist) > 1
                      else 'see the early-stopping messages above')
            message = 'ERROR: --early-stopping saved no best_ solutions and image: ' + reason
            terminal_print(message)
            logger.error(message)
    else:
        h5s += [f for ms in mslist for f in glob.glob('h5_solutions/merged_*selfcalcycle???_' + os.path.basename(ms) + '.h5')]
    # Write config file to merged h5parms
    for h5 in h5s:
        # Write all input parameters and facetselfcal version to h5parm
        add_config_to_h5(h5, 'full_config.txt')
        add_version_to_h5(h5, facetselfcal_version)

    # after a diverged calibration the applied solutions are bad: skip the steps that change or archive the data
    if stop_for_noise_divergence:
        skipped = [name for name, on in (('--remove-outside-center', args['remove_outside_center']),
                                         ('--createresidualdatacolumn', args['createresidualdatacolumn']),
                                         ('archiving', not longbaseline and not args['noarchive'] and not LBA))
                   if on]
        if skipped:
            terminal_print('Calibration diverged, skipping: ' + ', '.join(skipped))
            logger.warning('Calibration diverged, skipping: ' + ', '.join(skipped))

    # remove sources outside central region after selfcal (to prepare for DDE solves)
    # or create RESIDUAL_DATA column if requested
    if (args['remove_outside_center'] or args['createresidualdatacolumn']) and not stop_for_noise_divergence:
        # make image after calibration so the calibration and images match
        # normally we would finish with calibration and not have the subsequent image, make this i+1 image here
        wrnnls_xs = None
        if args['wrnnls_active']:
            wrnnls_xs = prepare_wrnnls_imaging(i + 1, mslist, wsclean_h5list, facetregionfile, fitsmask=fitsmask)
        makeimage(mslistim, args['imagename'] + str(i + 1).zfill(3),
                  args['pixelscale'], args['imsize'],
                  args['channelsout'], args['niter'], args['robust'],
                  multiscale=multiscale, idg=args['idg'], fitsmask=fitsmask,
                  uvminim=args['uvminim'], predict=False,
                  fitspectralpol=args['fitspectralpol'], uvmaxim=args['uvmaxim'],
                  restoringbeam=restoringbeam, automask=automaskthreshold_selfcalcycle[i],
                  removenegativecc=args['removenegativefrommodel'],
                  paralleldeconvolution=args['paralleldeconvolution'],
                  parallelgridding=args['parallelgridding'],
                  h5list=wsclean_h5list, selfcalcycle=i + 1,
                  facetregionfile=facetregionfile, DDEimaging=args['DDE'],
                  disable_primarybeam_image=args['disable_primary_beam'],
                  disable_primarybeam_predict=args['disable_primary_beam'],
                  fulljones_h5_facetbeam=not args['single_dual_speedup'],
                  forced_imcol=None if wrnnls_xs is None else 'WRNNLS_DATA', wrnnls_model=wrnnls_xs)
        niter_check(i + 1, mslist, args, images=[args['imagename'] + str(i + 1).zfill(3)])
        _record_stripes(i + 1, args, final=True)
        _plot_final_image(i + 1, args, '', fitsmask, facetregionfile)

        # create RESIDUAL_DATA column if requested
        if args['createresidualdatacolumn']:
            create_residual_data_column(mslist, args['imagename'] + str(i + 1).zfill(3), 
                                        args['pixelscale'], args['imsize'], 
                                        args['channelsout'], 
                                        single_dual_speedup=args['single_dual_speedup'],
                                        dysco=args['dysco'], idg=args['idg'],
                                        h5list=wsclean_h5list, facetregionfile=facetregionfile,
                                        disable_primary_beam=args['disable_primary_beam'], 
                                        parallelgridding=args['parallelgridding'])
            if args['compute_weightspectrum']:
                for ms in mslist:
                    cmdw = ['python', f'{submodpath}/uGMRTSetWeights.py', '-f', '12', ms]
                    subprocess.run(cmdw, check=True) 
                    if args['flag_constant_interference']:
                        # with the new weights and the final solutions weaker interference can be found
                        try:
                            flag_constant_interference(ms, i + 1, plotdir='solution_plots_' + os.path.basename(ms),
                                                       column='RESIDUAL_DATA', model=None, final=True)
                        except Exception:
                            logger.warning('Search for constant interference in %s failed', ms, exc_info=True)
                    
        if args['remove_outside_center']:
            remove_outside_box(mslist, args['imagename'] + str(i + 1).zfill(3), 
                               args['pixelscale'],
                               args['imsize'], args['channelsout'], 
                               single_dual_speedup=args['single_dual_speedup'],
                               dysco=args['dysco'],
                               userbox=args['remove_outside_center_box'], idg=args['idg'],
                               h5list=wsclean_h5list, facetregionfile=facetregionfile,
                               disable_primary_beam=args['disable_primary_beam'], 
                               parallelgridding=args['parallelgridding'], 
                               metadata_compression=args['metadata_compression'],
                               avgtimestep=args['remove_outside_center_avgtimestep'],
                               avgfreqstep=args['remove_outside_center_avgfreqstep'],
                               ddcor=not args['remove_outside_center_noddcor'],
                               predict_maxms=args['remove_outside_center_predict_maxms'],
                               corrected_h5list=merged_h5_of_cycle(mslist, i))
                   

        # compress model images with gzip to save space
        gzip_model_images(args['imagename'] + str(i + 1).zfill(3))
        if args['compress_channel_images']:  # channel and beam images: FITS tile compression
            compress_fits_images(args['imagename'] + str(i + 1).zfill(3), quantize_level=args['channel_image_quantize_level'])
        if args['compress_h5']:  # solution files written after the merge (lossless)
            compress_h5_directory('h5_solutions')

    # flagged data and weights at the end, for the HTML report
    record_data_quality(mslist, 'end')

    # REMOVE MODEL_DATA type columns after selfcal
    if not args['keepmodelcolumns']:
        remove_model_columns(mslist)
        remove_wrnnls_scratch_columns(mslist, keep_residual=args['createresidualdatacolumn'])

    # polalign scratch model column, left only by an interrupted polalign solve
    for ms in mslist:
        if mscolexist(ms, POLALIGN_MODEL_COLUMN):
            remove_column_ms(ms, POLALIGN_MODEL_COLUMN)

    # CLEAN UP SOME FILES TO AVOID CLUTTER
    Path('polconv.py').unlink(missing_ok=True)
    Path('parang.py').unlink(missing_ok=True)
    Path('xfsolve.py').unlink(missing_ok=True)
    Path('polalign.py').unlink(missing_ok=True)
    Path('polalign_fit.py').unlink(missing_ok=True)
    Path('blcal.py').unlink(missing_ok=True)
    Path('closurechi2.py').unlink(missing_ok=True)

    # ARCHIVE DATA AFTER SELFCAL if requested
    if not longbaseline and not args['noarchive'] and not stop_for_noise_divergence:
        if not LBA:
            if args['DDE']:
                mergedh5_i = glob.glob('h5_solutions/merged_selfcalcycle' + str(i).zfill(3) + '*.h5')
                archive(mslist, outtarname, args['boxfile'], fitsmask, imagename, args, dysco=args['dysco'],
                        mergedh5_i=mergedh5_i, facetregionfile=facetregionfile, metadata_compression=args['metadata_compression'])
            else:
                archive(mslist, outtarname, args['boxfile'], fitsmask, imagename, args, dysco=args['dysco'], metadata_compression=args['metadata_compression'])
            cleanup(mslist)


def report_noise_divergence(selfcalcycle, stackstr, ratio, best_cycle, noise_cycles):
    """Log a diverged calibration (--stop-noise-increase-factor) and set the report message.

    Parameters
    ----------
    selfcalcycle : int
        Cycle whose image noise rose above the threshold.
    stackstr : str
        Filename suffix of the stacked image that tripped the check ('' without stacking).
    ratio : float
        Noise of this cycle divided by the lowest noise of the earlier cycles.
    best_cycle : int
        Earlier cycle with the lowest image noise.
    noise_cycles : dict
        ``{cycle: rms}`` of the images of this stack.

    Returns
    -------
    None
    """
    global _NOISE_DIVERGENCE_MESSAGE
    imagestr = ' (image ' + stackstr.lstrip('_') + ')' if stackstr else ''
    factor = args['stop_noise_increase_factor']
    lines = ['Image noise per selfcal cycle' + imagestr + ':']
    for cycle in sorted(noise_cycles):
        mark = '  <-- best' if cycle == best_cycle else ('  <-- diverged' if cycle == selfcalcycle else '')
        lines.append('  cycle %03d: %.3e Jy/beam%s' % (cycle, noise_cycles[cycle], mark))
    for line in lines:
        logger.warning(line)
    print('\n'.join(lines))

    message = ('Image noise of cycle %d%s is %.1f times the lowest noise (cycle %d), more than '
               '--stop-noise-increase-factor=%g. The calibration diverged, so self-calibration stopped '
               'before the solve of cycle %d.' % (selfcalcycle, imagestr, ratio, best_cycle, factor, selfcalcycle))
    if best_cycle == 0:
        hint = 'The best image is that of cycle 0. Restart with --start 0 and different solve settings.'
    else:
        hint = ('The best image (cycle %d) was made with the solutions in '
                'h5_solutions/merged_selfcalcycle%03d_*.h5. Restart with --start %d and different solve '
                'settings to continue from there.' % (best_cycle, best_cycle - 1, best_cycle))
    hint += (' Flags written while the diverged solutions (cycle %d) were applied are not undone.'
             % (selfcalcycle - 1))
    terminal_print('SELFCAL STOPPED: ' + message)
    terminal_print(hint)
    logger.warning(message)
    logger.warning(hint)
    _NOISE_DIVERGENCE_MESSAGE = message + ' ' + hint


# end time and duration of the last HTML overview build, for the rate limit in _refresh_html_overview
_html_overview_timing = {"last_end": None, "duration": 0.0}
# in-run refreshes wait at least 50x the last build time (and 10 s), so they cost at most ~2% of the run time
_HTML_REFRESH_MIN_INTERVAL = 10.0
_HTML_REFRESH_DUTY_FACTOR = 50.0


def _refresh_html_overview():
    """Refresh the HTML overview after a new image or solution plot, rate limited.

    A refresh is skipped when the last build ended less than
    ``max(_HTML_REFRESH_MIN_INTERVAL, _HTML_REFRESH_DUTY_FACTOR * last build time)``
    seconds ago; the next refresh or the end-of-cycle update then includes the new
    products.

    Returns
    -------
    None
    """
    last_end = _html_overview_timing["last_end"]
    if last_end is not None:
        interval = max(_HTML_REFRESH_MIN_INTERVAL,
                       _HTML_REFRESH_DUTY_FACTOR * _html_overview_timing["duration"])
        if time.time() - last_end < interval:
            return
    _write_html_overview(Path.cwd(), status="running", quiet=True)
    logger.info("HTML overview refreshed in %.2f s", _html_overview_timing["duration"])


def _start_html_report_server(run_directory, port):
    global _HTML_REPORT_SERVER

    try:
        server = ReportServer(
            run_directory,
            Path(run_directory) / "html_overview",
            port=port,
        )
        url = server.start()
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Could not start the HTML report viewer: %s", exc)
        terminal_print(
            "Could not start the HTML report viewer; continuing without it: {}".format(exc)
        )
        return

    _HTML_REPORT_SERVER = server
    terminal_print("Read-only HTML report viewer:", url)
    terminal_print(
        "For remote access, forward this port over SSH (for example: "
        "ssh -L {0}:{1}:{0} <host>).".format(port, "127.0.0.1")
    )


def _stop_html_report_server():
    global _HTML_REPORT_SERVER

    server = _HTML_REPORT_SERVER
    _HTML_REPORT_SERVER = None
    if server is None:
        return
    try:
        server.stop()
    except (OSError, RuntimeError) as exc:
        logger.warning("Could not stop the HTML report viewer cleanly: %s", exc)
        terminal_print("Could not stop the HTML report viewer cleanly: {}".format(exc))


@_track_resource_phase("report")
def _write_html_overview(
    run_directory,
    status,
    error=None,
    cycle=None,
    announce_browser=False,
    quiet=False,
):
    """Generate or refresh the offline HTML overview without aborting a run.

    Parameters
    ----------
    run_directory : str or pathlib.Path
        Directory containing the facetselfcal run products.
    status : str
        Current run status to display in the report.
    error : str or None, optional
        Error summary to include for a failed run.
    cycle : int or None, optional
        Completed cycle that triggered this refresh, if any.
    announce_browser : bool, optional
        Highlight the absolute overview path and suggest opening it in a browser.
    quiet : bool, optional
        Suppress the success message while still updating the report.

    Returns
    -------
    None
    """
    try:
        if __package__:
            from .report import generate_html_overview
        else:
            from facetselfcal.report import generate_html_overview

        build_start = time.time()
        try:
            report_index = generate_html_overview(
                run_directory, status=status, error=error
            )
        finally:
            _html_overview_timing["last_end"] = time.time()
            _html_overview_timing["duration"] = _html_overview_timing["last_end"] - build_start
        if _HTML_MIRROR is not None:
            _update_html_mirror(run_directory)
        if _HTML_REPORT_SERVER is not None:
            try:
                _HTML_REPORT_SERVER.refresh()
            except (FileNotFoundError, OSError, ValueError) as exc:
                logger.warning("Could not refresh the HTML report viewer file list: %s", exc)
                terminal_print("Could not refresh the HTML report viewer file list: {}".format(exc))
        if announce_browser:
            terminal_print(
                "\033[1;36mHTML overview is ready. You can open this page in a "
                "browser: {}\033[0m".format(Path(report_index).resolve())
            )
        elif quiet:
            return
        elif cycle is None:  # the end of the run
            terminal_print("\033[1;36mOffline HTML overview written to {}\033[0m".format(report_index))
        else:
            terminal_print(
                f"Offline HTML overview updated after self-cal cycle {cycle} at",
                report_index,
            )
    except Exception:
        logger.exception("Could not generate the offline HTML overview")
        terminal_print(
            "Could not generate the offline HTML overview; see logs/selfcal.log"
        )


def _check_html_mirror(mirror, run_directory):
    """Absolute --html-mirror directory, created if needed and claimed for this run
    (ValueError/OSError when unusable or used by another run, see claim_mirror_directory)."""
    if __package__:
        from .report_mirror import claim_mirror_directory
    else:
        from facetselfcal.report_mirror import claim_mirror_directory
    return claim_mirror_directory(mirror, run_directory)


def _update_html_mirror(run_directory):
    """Copy the refreshed report to the --html-mirror directory; a failure is logged, not raised."""
    if __package__:
        from .report_mirror import mirror_html_report
    else:
        from facetselfcal.report_mirror import mirror_html_report
    try:
        start = time.time()
        copied = mirror_html_report(run_directory, _HTML_MIRROR)
        logger.info("HTML report mirrored to %s (%d files copied, %.1f s)",
                    _HTML_MIRROR, copied, time.time() - start)
    except Exception as exc:
        logger.warning("Could not update the HTML report mirror %s: %s", _HTML_MIRROR, exc)


def _with_html_report(run_function):
    """Wrap a workflow function with final offline-report generation.

    Parameters
    ----------
    run_function : callable
        Zero-argument workflow function whose result and exceptions are kept.

    Returns
    -------
    callable
        Wrapper that generates a final report after an initialized run.
    """
    @wraps(run_function)
    def wrapped():
        """Run the workflow and record its final status in the report.

        Returns
        -------
        object
            Value returned by ``run_function``.

        Raises
        ------
        KeyboardInterrupt
            Re-raised after recording an interrupted run.
        SystemExit
            Re-raised after recording the stop or failure status.
        Exception
            Re-raised after recording the workflow failure.
        """
        global _REPORT_RUN_INITIALIZED

        _REPORT_RUN_INITIALIZED = False
        run_directory = Path.cwd()
        status = "unknown"
        error = None

        try:
            result = run_function()
        except KeyboardInterrupt:
            status = "interrupted"
            error = "Processing was interrupted by the user."
            raise
        except SettingsRestart:
            status = "running"  # the run continues in a new process (settings update)
            raise
        except SystemExit as exc:
            status = "stopped" if exc.code in (None, 0) else "failed"
            if status == "failed":
                error = f"SystemExit: {exc}"
            raise
        except Exception as exc:
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            raise
        else:
            if _NOISE_DIVERGENCE_MESSAGE:
                status = "diverged"
                error = _NOISE_DIVERGENCE_MESSAGE
            elif _STOP_REQUEST_CYCLE is not None:
                status = "stopped_on_request"
            else:
                status = "completed"
            return result
        finally:
            resource_monitor = get_resource_monitor()
            if resource_monitor is not None:
                try:
                    resource_monitor.stop()
                except Exception:
                    logger.exception("Could not stop resource monitoring cleanly")
            try:
                if _REPORT_RUN_INITIALIZED:
                    _write_html_overview(run_directory, status=status, error=error)
            finally:
                _stop_html_report_server()

    return wrapped


# the command line is parsed before the run-directory lock is taken, so that a refused command line
# leaves no misc/ directory behind
main = _with_run_directory_lock(_with_html_report(main), check_arguments=option_parser)


if __name__ == "__main__":
    main()
