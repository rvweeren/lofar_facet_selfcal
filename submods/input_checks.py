"""Input checks: command-line option validation (inputchecker), Measurement Set
validity, antenna-factor and memory checks, primary-beam FoV and pointing
checks, and model-type compatibility."""
import ast
import glob
import math
import os
import re
import sys

import astropy.units as units
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import ascii
from casacore.tables import table  # type: ignore

from submods.antenna_constraints import available_antennaconstraints, max_in_str
from submods.facet_directions import parse_facetdirections, read_extract_region
from submods.imaging_params import WRNNLS_DDE_MIN_DDPSFGRID, auto_wrnnls_blocker
from submods.ms_info import check_phaseup_station, checklongbaseline
from submods.runtime_utils import get_logger, terminal_print, which
from submods.solints import per_solve_value
from submods.smearing import compute_distance_to_pointingcenter
from submods.solints import format_nchan, format_solint, remove_bad_endrounding, tweak_solints
from submods.split_irregular_timeaxis import time_baseline_grid
from submods.applied_beam import (describe_applied_beam, field_direction, read_applied_beam, separation_arcsec,
                                  write_applied_beam)
from submods.telescopes import (meerkat_holography_available, meerkatcal_applied, meerkatcal_parang_applied,
                                telescope_of)
from submods.treemf.command import treemf_fr_any

# facetselfcal package directory (holds flagging_strategies/ and data/), same as datapath in main.py
datapath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'facetselfcal')


def is_ms_regularized(ms_path: str) -> bool:
    """
    Checks if a Measurement Set has a perfectly regularized time-baseline grid structure:
    every time stamp has one row for each baseline of the MS (per spectral window).

    Parameters
    ----------
    ms_path : str
        Path to the Measurement Set directory.

    Returns
    -------
    bool
        True if the MS is perfectly regularized, False otherwise.
    """
    try:
        with table(ms_path, readonly=True, ack=False) as t:
            # If the table is entirely empty, it cannot be considered regularized
            if t.nrows() == 0:
                return False
            times = t.getcol('TIME')
            ant1 = t.getcol('ANTENNA1')
            ant2 = t.getcol('ANTENNA2')
            ddid = t.getcol('DATA_DESC_ID')
        # a time slot is a (TIME, DATA_DESC_ID) pair, so that multi-SPW MSs are judged per SPW
        _, slot = np.unique(np.stack([times, ddid.astype(float)]), axis=1, return_inverse=True)
        grid = time_baseline_grid(slot.ravel(), ant1, ant2)
        return grid['nduplicate'] == 0 and len(grid['missing'][0]) == 0

    except Exception as e:
        terminal_print(f"Error reading Measurement Set at {ms_path}: {e}")
        return False


def check_pointing_centers(mslist, args):
    """
    Checks whether the pointing centers of the provided measurement sets (MS) are aligned within a specified tolerance.

    Parameters
    ----------
    mslist : list of str
        List of paths to measurement sets (MS) to check.
    args : dict
        Parsed facetselfcal options; ``stack`` is used.

    Returns
    -------
    bool
        True if all MS pointing centers are aligned within 0.025 arcseconds, False otherwise.

    Warnings
    --------
    Prints a warning message and logs a warning if any MS pointing center differs from the first MS by more than 0.025 arcseconds.

    Notes
    -----
    - If only one MS is provided, the function returns True without performing any checks.
    - Requires the 'table', 'SkyCoord', and 'units' objects to be available in the scope.
    """
    
    if len(mslist) == 1 or args['stack']:
        return True  # Only one MS, no need to check alignment, for stacking no need to check alignment either
    with table(mslist[0] + '::FIELD', ack=False, readonly=True) as t:
        ra_ref, dec_ref = t.getcol('PHASE_DIR').squeeze() # reference direction in radians
        center = SkyCoord(ra_ref * units.radian, dec_ref * units.radian, frame='icrs')
    
    align = True
    for ms in mslist[1:]:  
        with table(ms + '::FIELD', ack=False, readonly=True) as t:
            ra_ms, dec_ms = t.getcol('PHASE_DIR').squeeze()
        center_ms = SkyCoord(ra_ms * units.radian, dec_ms * units.radian, frame='icrs')
        if not center.separation(center_ms).deg < 0.025/3600:  # 0.025 arcsec tolerance
            terminal_print("\033[33m" + "WARNING: Pointing centers of MSs differ by " + str(center.separation(center_ms).deg) + " [deg] !\033[0m")
            terminal_print("\033[33m" + "Pointing center of " + ms + " is not aligned with the first MS!" + "\033[0m")
            terminal_print("\033[33m" + "Will use DP3 phaseshift to align them\033[0m")
            get_logger().warning('Pointing centers of MSs differ: ' + ms)
            align = False
    return align


def check_applyfacetbeam(mslist, imsize, pixsize, args, enlarge_safe_FoV_diameter=1.0):
    """
    Checks whether the image field of view (FoV) for MeerKAT/GMRT data is too large to safely use the -apply-facet-beam/-apply-primary-beam option in WSClean, and enforces the --disable-primary-beam option if necessary.

    Parameters
    ----------
    mslist : list of str
        List of measurement set (MS) file paths to check.
    imsize : float
        Image size in pixels.
    pixsize : float
        Pixel size in arcseconds.
    args : dict
        Parsed facetselfcal options; ``disable_primary_beam`` is set to True in
        place if the field of view is too large.
    enlarge_safe_FoV_diameter : float, optional
        Factor to enlarge the safe FoV diameter. Default is 1.0 (no enlargement).

    Returns
    -------
    None

    Notes
    -----
    Side Effects:
    - If the image FoV is too large for any MS in mslist, sets args['disable_primary_beam'] = True.
    - Prints warnings to the console and logs a warning message.
    - Exits after the first MS that violates the safe FoV criterion.
    - The safe diameter is calculated based on the maximum frequency across all MSs in mslist.
    - The function also assumes the presence of 'compute_distance_to_pointingcenter' and 'table' utilities.
    - The check uses the telescope of each MS (GMRT, MeerKAT, VLA, EVLA, MWA; other telescopes such as
      LOFAR are not checked), so a run that combines telescopes checks the MSs of each.
    """
    checked_telescopes = ['GMRT', 'MeerKAT', 'VLA', 'EVLA', 'MWA']
    mslist = [ms for ms in mslist if telescope_of(ms) in checked_telescopes]
    if len(mslist) == 0:
        return

    # Calculate safe diameter for each MS based on its frequency characteristics
    safe_diameters = []
    for ms in mslist:
        telescope = telescope_of(ms)
        with table(ms + "::SPECTRAL_WINDOW", ack=False) as t:
            chan_freqs = t.getcol("CHAN_FREQ")
            max_freq = chan_freqs.max()
            freq = np.median(chan_freqs)

        if telescope == 'MeerKAT':
            safe_diam = 60. * 68. * (1.28e9 / max_freq)  # in arcsec

        elif telescope == 'MWA':  # FWHM is 25 degr at 150 MHz
            safe_diam = 60. * 25. * 60. * (150e6 / max_freq)

        elif telescope == 'VLA' or telescope == 'EVLA':
            safe_diam = 60. * 30. * (1.4e9 / max_freq)  # in arcsec

        elif telescope == 'GMRT':
            if 0.125e9 <= freq <= 0.250e9:
                safe_diam = 60. * 120. * (187.5e6 / max_freq)  # in arcsec
            elif 0.250e9 < freq <= 0.500e9:
                safe_diam = 60. * 75. * (375e6 / max_freq)  # in arcsec
            elif 0.550e9 <= freq <= 0.850e9:
                safe_diam = 60. * 38. * (700e6 / max_freq)  # in arcsec
            elif 1.050e9 <= freq <= 1.450e9:
                safe_diam = 60. * 23. * (1230e6 / max_freq)  # in arcsec
            else:
                raise ValueError("Frequency {} GHz is outside the supported GMRT frequency ranges for primary beam checks.".format(freq / 1e9))

        # enlarge_safe_FoV_diameter: factor to enlarge the safe FoV diameter. Default is 1.0 (no enlargement).
        # use with care as it can use unstable behaviour when the beam goes through a null which can cause numerical issues in the primary beam correction.
        safe_diam *= enlarge_safe_FoV_diameter  # Enlarge the safe FoV diameter by the specified factor
        safe_diameters.append(safe_diam)

    # Use the most restrictive (lowest) safe diameter across the entire mslist
    safe_diameter = min(safe_diameters)

    for ms in mslist:
        distance_pointing_center = compute_distance_to_pointingcenter(ms, HBAorLBA='other', warn=False, returnval=True, dologging=False)

        if ((imsize * pixsize) + (distance_pointing_center * 3600.)) > safe_diameter:
            args['disable_primary_beam'] = True  # set to True if one in mslist violates this criterion
            terminal_print("\033[33m" + "=== " + ms + " ===" + "\033[0m")
            terminal_print("\033[33m" + "Your image FoV is too large to use -apply-facet-beam/-apply-primary-beam in WSClean!" + "\033[0m")
            terminal_print("\033[33m" + "Code will run with the option --disable-primary-beam enforced" + "\033[0m")
            terminal_print("\033[33m" + "Imaged FoV [deg]: " + str(imsize * pixsize / 3600.) + "\033[0m")
            terminal_print("\033[33m" + "Image center to telescope pointing center [deg]: " + str(distance_pointing_center) + "\033[0m")
            terminal_print("\033[33m" + "Safe FoV [deg]: " + str(safe_diameter / 3600.) + "\033[0m")
            get_logger().warning('Your image FoV is too large to use -apply-facet-beam/-apply-primary-beam in WSClean. The option --disable-primary-beam is automatically invoked: ' + ms)
            break
    return


def _includes_lofar(telescope):
    """True if telescope (one name, or a collection of names for a mixed-telescope run) includes LOFAR."""
    if telescope is None:
        return False
    if isinstance(telescope, str):
        return telescope == 'LOFAR'
    return 'LOFAR' in telescope


def is_stokesdiagonal_modeltype_allowed(args, telescope):
    """
    Determine if Diagonal sisco compression is allowed for MODEL_DATA-type columns.

    Parameters
    ----------
    args : dict
        Dictionary of arguments, including 'single_dual_speedup',
        'disable_primary_beam', and 'soltype_list'.
    telescope : str or collection of str
        The telescope name (e.g., 'LOFAR'), or the names of all MSs in a mixed-telescope run.

    Returns
    -------
    bool
        True if Diagonal sisco compression is allowed, False otherwise.
    """
    if _includes_lofar(telescope):  # strictest rule if any MS is LOFAR (one model storage manager for all)
        if not args['single_dual_speedup']:
            if not args['disable_primary_beam']:
                return False # so in this case we want to keep the primary beam polarization information    
    
    notallowed_list = ['fulljones', 'rotation', \
                       'rotation+diagonal', 'rotation+diagonalphase', 'rotation+diagonalamplitude', \
                       'rotation+scalar', 'rotation+scalaramplitude', 'rotation+scalarphase', \
                       'rotation_phmin', 'faradayrotation', 'faradayrotation+diagonal', \
                       'faradayrotation+diagonalphase', 'faradayrotation+diagonalamplitude', \
                       'faradayrotation+scalar', 'faradayrotation+scalaramplitude', \
                       'faradayrotation+scalarphase', 'leakage', 'leakageamplitude']
    if not args['docircular']:  # a phase-difference solve on linear data is applied as a full-Jones matrix
        notallowed_list += ['scalarphasediff', 'scalarphasediffFR', 'treemfphasediff']
        if treemf_fr_any(args):  # a rotation on linear data
            notallowed_list += ['treemf']
    for soltype in args['soltype_list']:
        if soltype in notallowed_list: return False
    return True


def is_stokesi_modeltype_allowed(args, telescope):
    """
    Determine if Stokes I compression is allowed for MODEL_DATA-type columns.

    Parameters
    ----------
    args : dict
        Dictionary of arguments, including 'single_dual_speedup',
        'disable_primary_beam', and 'soltype_list'.
    telescope : str or collection of str
        The telescope name (e.g., 'LOFAR'), or the names of all MSs in a mixed-telescope run.

    Returns
    -------
    bool
        True if Stokes I compression is allowed, False otherwise.
    """
    if _includes_lofar(telescope):  # strictest rule if any MS is LOFAR (one model storage manager for all)
        if not args['single_dual_speedup']:
            if not args['disable_primary_beam']:
                return False # so in this case we want to keep the primary beam polarization information    
    
    notallowed_list = ['complexgain', 'amplitudeonly', 'phaseonly', 'fulljones', 'rotation', \
                       'rotation+diagonal', 'rotation+diagonalphase', 'rotation+diagonalamplitude', \
                       'rotation+scalar', 'rotation+scalaramplitude', 'rotation+scalarphase', \
                       'phaseonly_phmin', 'rotation_phmin', 'scalarphasediff', 'scalarphasediffFR', \
                       'treemfphasediff', 'faradayrotation', 'faradayrotation+diagonal', \
                       'faradayrotation+diagonalphase', 'faradayrotation+diagonalamplitude', \
                       'faradayrotation+scalar', 'faradayrotation+scalaramplitude', \
                       'faradayrotation+scalarphase', 'leakage', 'leakageamplitude']
    if treemf_fr_any(args):  # a rotation, or different RR and LL phases
        notallowed_list += ['treemf']
    for soltype in args['soltype_list']:
        if soltype in notallowed_list: return False
    return True


def check_antenna_factors(antenna_averaging_factors_list, antenna_smoothness_factors_list, mslist, facetdirections,
                          args):
    """
    Validates antenna averaging and smoothness factors for a list of measurement sets (MS) and facet directions.
    This function performs the following checks:
    1. Ensures that all antenna smoothness factors are within the allowed range (> 0 and <= 1.0).
    2. For each measurement set and solution interval cycle, checks that the maximum antenna averaging factor does not exceed the maximum allowed divisor.
    3. If the maximum antenna averaging factor exceeds the allowed value, attempts to upscale the least common multiple (LCM) of solution intervals, provided it does not exceed a hard limit (4096).
    4. If any check fails, prints a warning and exits the program.

    Parameters
    ----------
    antenna_averaging_factors_list : list
        Nested list containing antenna averaging factors for each solution interval cycle and measurement set.
    antenna_smoothness_factors_list : list
        Nested list containing antenna smoothness factors for each perturbation and measurement set.
    mslist : list
        List of measurement set file paths.
    facetdirections : str or None
        String specifying facet directions and related parameters, or None if not used.
    args : dict
        Parsed facetselfcal options; ``DDE`` is used, and ``args`` is passed on
        to :func:`parse_facetdirections` for validation.

    Raises
    ------
    SystemExit
        If any antenna smoothness factor is not in the allowed range, or if any antenna averaging factor exceeds the allowed value and cannot be upscaled within limits.
    """
    facetdirections_list = facetdirections if isinstance(facetdirections, list) else [facetdirections]
    for fd in facetdirections_list:
        len_pert = np.array(antenna_smoothness_factors_list).shape[0]
        for ms_id, ms in enumerate(mslist):
            for asf_id in range(len_pert):
                antenna_smoothness_factors = antenna_smoothness_factors_list[asf_id][ms_id]
                if antenna_smoothness_factors is not None and args["DDE"]:
                    max_smoothness_factor = max(float(x.split(':')[1]) for x in antenna_smoothness_factors.split(','))
                    if max_smoothness_factor > 1.0 or max_smoothness_factor <=0.0:
                        terminal_print('WARNING: The maximum antenna smoothness factor', max_smoothness_factor, 'should be > 0 and <= 1.0 for a DDE solve')
                        terminal_print('This is not allowed')
                        sys.exit(1)
        
        if fd is not None:
            dirs, solintslist, smoothness, soltypelist_includedir = parse_facetdirections(fd, 1000, args=args)    
            if solintslist is None:
                return

            solint_reformat = np.array(solintslist)  
            for ms_id, ms in enumerate(mslist):
                terminal_print('=== Checking antenna averaging factors for MS:', ms, '===')
                with table(ms, readonly=True, ack=False) as t:
                    ms_ntimes = len(np.unique(t.getcol('TIME')))
                for solintcycle_id, tmpval in enumerate(solint_reformat[0]): 
                    antenna_averaging_factors = antenna_averaging_factors_list[solintcycle_id][ms_id]
                    solints_cycle = solint_reformat[:, solintcycle_id]
                    solints = [int(format_solint(x, ms)) for x in solints_cycle]        
                    solints = tweak_solints(solints, ms_ntimes=ms_ntimes)
                    lcm = math.lcm(*solints)
                    divisors = [int(lcm / i) for i in solints]
                    terminal_print('pertubation cycle =', solintcycle_id)
                    terminal_print('divisors and lcm:', divisors, lcm)
                    if antenna_averaging_factors is not None:
                        max_avg_factor = max_in_str(antenna_averaging_factors)
                        if max_avg_factor > max(divisors):
                            upscale_factor = int(np.ceil(max_avg_factor / max(divisors)))
                            if lcm * upscale_factor < 4096: # avoid too large solints
                                lcm = lcm * upscale_factor
                                divisors = [int(lcm / i) for i in solints]
                                terminal_print('Updated divisors and lcm:', divisors, lcm)
                            else:     
                                terminal_print('WARNING: The maximum antenna averaging factor', max_avg_factor, 'is larger than the maximum allowed value of', max(divisors))
                                terminal_print('This is not allowed by DP3')
                                sys.exit(1) 
    return


def test_antenna_averaging_factors(antenna_averaging_factors_list, mslist, facetdirections, args=None):
    """
    Inspect antenna averaging factors for compatible solution intervals.

    Parameters
    ----------
    antenna_averaging_factors_list : list
        Requested antenna factors.
    mslist : list of str
        Measurement Set paths to inspect.
    facetdirections : str
        Facet-direction file path.
    args : dict, optional
        Parsed facetselfcal options, passed on to :func:`parse_facetdirections`
        for validation. Default is None.

    Returns
    -------
    None
        Diagnostic information is printed.
    """
    dirs, solintslist, smoothness, soltypelist_includedir = parse_facetdirections(facetdirections, 1000, args=args)    
    solint_reformat = np.array(solintslist)
    for ms_id, ms in enumerate(mslist):
        with table(ms, readonly=True, ack=False) as t:
            ms_ntimes = len(np.unique(t.getcol('TIME')))
        
        for solintcycle_id, tmpval in enumerate(solint_reformat[0]): 
            antenna_averaging_factors = antenna_averaging_factors_list[solintcycle_id][ms_id]
            terminal_print(' --- ' + str('pertubation cycle=') + str(solintcycle_id) + '--- ')
            solints_cycle = solint_reformat[:, solintcycle_id]
            solints = [int(format_solint(x, ms)) for x in solints_cycle]        
            solints = tweak_solints(solints, ms_ntimes=ms_ntimes)
            lcm = math.lcm(*solints)
            terminal_print('LCM of solints', lcm)
            divisors = [int(lcm / i) for i in solints]
            terminal_print('Divisors of solints', divisors)
            terminal_print(
                'Antenna averaging factors:',
                antenna_averaging_factors,
                'Solution intervals:',
                solints,
            )
            if antenna_averaging_factors is not None:
                terminal_print('Check and update antenna averaging factors if needed')
                all_possible_avg_factors = range(1,max(solints)*lcm)
                allowed_avg_factors = []
                allowed_avg_factors_ondir = []
                for dir_id, solint in enumerate(np.array(solints)*lcm):
                    allowed_avg_factors_ondir = [i for i in all_possible_avg_factors if solint % i == 0]
                    allowed_avg_factors.append(allowed_avg_factors_ondir)
                
        
                #print('List of allowed averaging factors per direction in combination with lcm', allowed_avg_factors)
                allowed_avg_factors = set(allowed_avg_factors[0]).intersection(*allowed_avg_factors)
                allowed_avg_factors = sorted(list(allowed_avg_factors))
                if len(allowed_avg_factors) == 0:
                    terminal_print('No common averaging factors found for all directions. This must be a bug because a value of 1 should always be possible')
                    sys.exit()
                
                # remove averaging factors that are larger than largest divisor
                #print('List of allowed averaging factors for all directions in combination with lcm', allowed_avg_factors)
                allowed_avg_factors = [x for x in allowed_avg_factors if x <= max(divisors)]
                terminal_print('List of allowed averaging factors for all directions in combination with lcm', allowed_avg_factors)
                
                # find nearest allowed averaging factor to the one request by user
                str_aaf = antenna_averaging_factors.split(',')
                for aaf in str_aaf:
                  user_aaf = int(aaf.split(':')[1])
                  # find closest value in allowed_avg_factors
                  closest_aaf = min(allowed_avg_factors, key=lambda x: abs(x - user_aaf))
                  if closest_aaf != user_aaf:
                      terminal_print('Requested antenna averaging factor', user_aaf, 'not possible. Using closest possible value', closest_aaf)
                  else:
                      terminal_print('Requested antenna averaging factor', user_aaf, 'is possible.')
                
                
                if False:
                    allowed_avg_factors_tmp = sorted(list(set(np.array(allowed_avg_factors)/lcm)))
                    #print('List of allowed averaging factors divided by lcm', allowed_avg_factors_tmp)
                    
                    terminal_print('Allowed antenna averaging factors', allowed_avg_factors)

                    terminal_print('Solution intervals:', solints)
                    bad_avg_factors = [] # list of bad averaging factors due to rounding issues
                    for sol in solints:
                        terminal_print('Doing sol', sol)
                        for avg_factor_id, avg_factor in enumerate(allowed_avg_factors_tmp):
                            possible_solints = remove_bad_endrounding([sol/avg_factor], ms_ntimes)
                            #print('Possible solints for avg factor', sol/avg_factor, possible_solints)
                            if len(possible_solints) == 0:
                                terminal_print('Averaging factor', avg_factor, 'not possible for solint', sol)
                                bad_avg_factors.append(avg_factor)
                        
                    bad_avg_factors = list(np.array(bad_avg_factors)*lcm)
                    # make integer list and remove duplicates
                    bad_avg_factors = sorted(list(set([int(x) for x in bad_avg_factors])))
                    terminal_print('Bad averaging factors due to rounding issues', bad_avg_factors)
                    terminal_print('Original antenna averaging factors', allowed_avg_factors)
                    allowed_avg_factors = [x for x in allowed_avg_factors if x not in bad_avg_factors]
                    terminal_print('New list of allowed antenna averaging factors', allowed_avg_factors)
                    if len(allowed_avg_factors) == 0:
                        terminal_print('No allowed averaging factors left')
                        sys.exit()
                    sys.exit()          
    #    print('Temorary exit for testing')
    #sys.exit()
    return


def check_for_highmem_longsolint(mslist, facetdirections, args=None):
    """
    Check whether DDE solution intervals may require excessive memory.

    Parameters
    ----------
    mslist : list of str
        Measurement Set paths to inspect.
    facetdirections : str
        Facet-direction file path.
    args : dict, optional
        Parsed facetselfcal options, passed on to :func:`parse_facetdirections`
        for validation. Default is None.

    Returns
    -------
    None
        Exits the process if a solution interval is too large.
    """
    dirs, solints, smoothness, soltypelist_includedir = parse_facetdirections(facetdirections, 1000, args=args)

    if solints is None:
        return

    solint_reformat = np.array(solints)
    for ms in mslist:
        t = table(ms, readonly=True, ack=False)
        time = np.unique(t.getcol('TIME'))
        t.close()
        terminal_print('------------' + ms)
        ms_ntimes = len(time)
        # print(ms, ms_ntimes)
        for solintcycle_id, tmpval in enumerate(solint_reformat[0]):
            terminal_print(' --- ' + str('pertubation cycle=') + str(solintcycle_id) + '--- ')
            solints_cycle = solint_reformat[:, solintcycle_id]
            solints = [int(format_solint(x, ms)) for x in solints_cycle]
            terminal_print('Solint unmodified per direction', solints)
            solints = tweak_solints(solints,  ms_ntimes=ms_ntimes)
            terminal_print('Solint tweaked per direction   ', solints)

            lcm = math.lcm(*solints)
            divisors = [int(lcm / i) for i in solints]
            
            terminal_print('Solint passed to DP3 is:', lcm, ' --Number of timeslots in MS:', ms_ntimes)
            if lcm > int(10.*ms_ntimes):
                terminal_print('Bad divisor for solutions_per_direction DDE solve. DP3 Solint > number of timeslots in the MS')
                sys.exit()
        terminal_print('------------')

    return


def check_equidistant_freqs(mslist):
    """
    Check if the frequency channels in each Measurement Set (MS) in the provided list are equidistant.

    Parameters
    ----------
    mslist : list of str
        List of paths to Measurement Set directories.

    Raises
    ------
    Exception
    If any MS in the list has frequency channels that are not equidistant within a tolerance of 1e-5 Hz.

    Notes
    -----
    - For single channel data, the function returns without performing any checks.
    - The function prints the unique frequency differences and the MS path if non-equidistant channels are detected.
    """
    for ms in mslist:
        with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
            chan_freqs = t.getcol('CHAN_FREQ')[0]
        if len(chan_freqs) == 1:  # single channel data
            return
        diff_freqs_unique = np.unique(np.diff(chan_freqs))
        if len(diff_freqs_unique) != 1:
            for dfreq in diff_freqs_unique[1:]:
                if np.abs(dfreq-diff_freqs_unique[0]) > 1e-5: # max abs diff tolerance is 1e-5 Hz 
                    terminal_print('Channel-spacing deviation (Hz):', np.abs(dfreq-diff_freqs_unique[0]))
                    terminal_print('Unique channel spacings (Hz):', diff_freqs_unique)
                    terminal_print(
                        'Measurement Set:',
                        ms,
                        'Frequency channels are not equidistant, made a mistake in DP3 concat?',
                    )
                    raise Exception(ms + ': Freqeuency channels are no equidistant, made a mistake in DP3 concat?')
    return


def h5_has_rotationmeasure(h5parm):
    """
    Check whether an h5parm contains a rotationmeasure soltab (in any solset).

    Parameters
    ----------
    h5parm : str
        Path to the h5parm.

    Returns
    -------
    bool
        True if a soltab named rotationmeasure* is present.
    """
    import tables
    with tables.open_file(h5parm, mode='r') as H:
        for solset in H.root._v_groups.values():
            if any(name.startswith('rotationmeasure') for name in solset._v_groups):
                return True
    return False


def check_faradayrotation_basis(args, mslist):
    """
    Refuse Faraday-rotation solves (faradayrotation* soltypes) and applying rotationmeasure soltabs
    on circular data. DP3 does not check CORR_TYPE for these: the faradayrotation constraint fits and
    imposes a rotation matrix of the linear basis (RotationConstraint::FitRotation/SetRotation), and
    applycal of a rotationmeasure soltab applies that same rotation matrix. On circular data, where
    Faraday rotation is a phase difference between RR and LL, the fit returns no rotation and an
    applied rotation mixes RR and LL.

    The data are circular during the solves if the input is circular and not converted with
    --dolinear, or if the input is linear and converted with --docircular (which basicsetup also
    switches on for the long-baseline delay calibration), so call this after basicsetup.

    Parameters
    ----------
    args : dict
        argparse inputs.
    mslist : list of str
        Measurement Sets.
    """
    soltypes = [s for s in args['soltype_list'] if s.startswith('faradayrotation')]
    h5list = [h5 for key in ('preapplyH5_list', 'preapplybandpassH5_list')
              for h5 in (args[key] or []) if h5 is not None]
    rm_h5list = [h5 for h5 in h5list if os.path.isfile(h5) and h5_has_rotationmeasure(h5)]
    if not soltypes and not rm_h5list:
        return
    for ms in mslist:
        with table(ms + '::POLARIZATION', ack=False) as t:
            corr_type = t.getcol('CORR_TYPE')
        circular = (np.array_equal(np.array([[5, 6, 7, 8]]), corr_type) and not args['dolinear']) or args['docircular']
        if circular:
            what = []
            if soltypes:
                what.append('solve for ' + ', '.join(sorted(set(soltypes))))
            if rm_h5list:
                what.append('apply the rotationmeasure soltab in ' + ', '.join(rm_h5list))
            terminal_print(ms + ': cannot ' + ' and '.join(what) + ' on circular data (CORR_TYPE ' + str(corr_type) +
                           ', --docircular ' + str(args['docircular']) + ', --dolinear ' + str(args['dolinear']) + ')')
            terminal_print('DP3 fits and applies Faraday rotation as a rotation matrix of the linear basis. Use '
                           '--dolinear, or on circular data the RR-LL phase-difference solves (scalarphasediff, '
                           'treemfphasediff).')
            raise Exception(ms + ': faradayrotation solves and rotationmeasure soltabs require linear data')
    return


def check_dde_circular_beam(args, mslist):
    """
    --DDE on circular LOFAR data (input in circular basis, or --docircular) needs
    --disable-primary-beam: the LOFAR facet beam in WSClean (-apply-facet-beam) needs linear
    correlations.

    Parameters
    ----------
    args : dict
        argparse inputs.
    mslist : list of str
        Measurement Sets.
    """
    if not args['DDE'] or args['disable_primary_beam'] or args['dolinear']:
        return
    for ms in mslist:
        if telescope_of(ms) != 'LOFAR':
            continue
        with table(ms + '::POLARIZATION', ack=False) as t:
            corr_type = t.getcol('CORR_TYPE')
        if args['docircular'] or np.array_equal(np.array([[5, 6, 7, 8]]), corr_type):
            raise Exception(ms + ': --DDE on circular data needs --disable-primary-beam (the LOFAR facet beam in '
                            'WSClean needs linear correlations; correct the beam on the image instead)')


def check_treemf_fr(args, mslist):
    """
    Checks for the joint TEC + Faraday rotation fit of soltype treemf (--treemf-fr).

    - --treemf-fr needs a treemf solve in --soltype-list. A single value applies to the first
      treemf solve; a list has one entry per --soltype-list entry ('none', 'free', 'tied' or None),
      with a Faraday-rotation fit only on treemf solves. With --DDE the facet solutions are
      full-Jones on linear data and RR/LL phases on circular data (which need
      --disable-primary-beam on LOFAR data, check_dde_circular_beam).
    - 'tied' replaces the phase-difference solve: a phase-difference solve in the same list removes
      part of the rotation before the treemf solve and breaks the tie, so the combination is
      refused. For the same reason 'tied' is refused on a treemf solve after another treemf solve
      with a Faraday-rotation fit: that solve's rotation is preapplied, and the tied solve would
      add back --treemf-fr-applied and the spinifex term (--treemf-fr-term2) a second time.
    - --treemf-fr-kappa: 'spinifex', 'auto', a number or an existing file; 'auto' needs
      --treemf-fr-npass >= 2.
    - --treemf-fr-applied: h5parms must exist and hold a rotationmeasure soltab. Without it a
      warning for LOFAR data (which usually carry the RMextract correction of the pipeline) and
      for preapplied h5parms with a rotationmeasure soltab.
    - RR and LL are formed per visibility: linear data need all four correlations.

    Parameters
    ----------
    args : dict
        argparse inputs.
    mslist : list of str
        Measurement Sets.
    """
    from submods.treemf.command import TREEMF_FR_MODES, fr_applied_value, treemf_fr_list
    soltype_list = list(args['soltype_list'])
    value = args.get('treemf_fr', 'none')
    if not str(value).strip().startswith('[') and str(value).strip().lower() != 'none' \
            and 'treemf' not in soltype_list:
        raise Exception('--treemf-fr ' + str(value) + ' needs a treemf solve in --soltype-list')
    try:
        modes = treemf_fr_list(value, soltype_list)
    except ValueError as e:
        raise Exception(str(e))
    for i, (soltype, mode) in enumerate(zip(soltype_list, modes)):
        if mode not in TREEMF_FR_MODES:
            raise Exception('--treemf-fr for solve ' + str(i) + " should be 'none', 'free' or 'tied', got " + mode)
        if mode != 'none' and soltype != 'treemf':
            raise Exception('--treemf-fr ' + mode + ' for solve ' + str(i) + ' (' + soltype
                            + '): a Faraday-rotation fit is only possible in a treemf solve')
        if mode == 'tied' and any(m != 'none' for m in modes[:i]):
            raise Exception('--treemf-fr tied for solve ' + str(i) + ': an earlier treemf solve in --soltype-list '
                            'already fits Faraday rotation and is preapplied, so the tied solve would add back '
                            '--treemf-fr-applied and the spinifex term (--treemf-fr-term2) a second time. Use '
                            "'tied' in the first Faraday-rotation solve only, with 'free' or 'none' after it.")
    if all(m == 'none' for m in modes):
        return
    if 'tied' in modes:
        pdiff = [s for s in args['soltype_list'] if s in ['scalarphasediff', 'scalarphasediffFR', 'treemfphasediff']]
        if pdiff:
            raise Exception('--treemf-fr tied replaces the phase-difference solve: remove ' + ', '.join(pdiff)
                            + ' from --soltype-list. A phase-difference solve before it removes part of the '
                            'Faraday rotation that the tie describes. To use the solutions of an earlier '
                            'phase-difference solve, preapply its h5parm and pass it in --treemf-fr-applied.')
        kappa = str(args['treemf_fr_kappa']).strip()
        if kappa.lower() not in ('spinifex', 'auto') and not os.path.isfile(kappa):
            try:
                float(kappa)
            except ValueError:
                raise Exception("--treemf-fr-kappa should be 'spinifex', 'auto', a number or a file, got " + kappa)
        if kappa.lower() == 'auto' and args['treemf_fr_npass'] < 2:
            raise Exception('--treemf-fr-kappa auto needs --treemf-fr-npass >= 2 (the factor is fitted between '
                            'the tied passes)')
        if args['treemf_fr_slowblock'] <= 0 or args['treemf_fr_npass'] < 1:
            raise Exception('--treemf-fr-slowblock should be > 0 and --treemf-fr-npass >= 1')
        slowsigma = str(args.get('treemf_fr_slowsigma', 'auto')).strip().lower()
        if slowsigma not in ('auto', 'none'):
            try:
                ok = float(slowsigma) > 0
            except ValueError:
                ok = False
            if not ok:
                raise Exception("--treemf-fr-slowsigma should be 'auto', 'none' or a number > 0 (rad/m^2), got "
                                + str(args.get('treemf_fr_slowsigma')))
        appsolve = args.get('treemf_fr_applied_solve')
        if appsolve is not None and str(appsolve).strip().lower() not in ('', 'none'):
            if not os.path.isfile(str(appsolve).strip()):
                raise Exception('--treemf-fr-applied-solve: ' + str(appsolve) + ' does not exist')
            if (fr_applied_value(args.get('treemf_fr_applied')) not in (None, 'none')
                    or str(args['treemf_fr_term2']).strip().lower() != 'none'):
                raise Exception('--treemf-fr-applied-solve needs --treemf-fr-applied none and --treemf-fr-term2 none: '
                                'the applied rotation and the spinifex term are part of the earlier correction, '
                                'whose difference to each direction --treemf-fr-applied-solve adds')
        applied = fr_applied_value(args.get('treemf_fr_applied'))
        if isinstance(applied, list):
            for h5 in applied:
                if not os.path.isfile(h5):
                    raise Exception('--treemf-fr-applied: ' + h5 + ' does not exist')
                if not h5_has_rotationmeasure(h5):
                    raise Exception('--treemf-fr-applied: ' + h5 + ' has no rotationmeasure soltab')
        if applied is None:
            if any(telescope_of(ms) == 'LOFAR' for ms in mslist):
                get_logger().warning('--treemf-fr tied without --treemf-fr-applied: LOFAR data usually carry the '
                               'RMextract Faraday-rotation correction of the pipeline, which breaks the tie unless '
                               'it is added back. Pass its h5parm in --treemf-fr-applied, or --treemf-fr-applied '
                               'none if the data are not corrected.')
            pre = [h5 for key in ('preapplyH5_list', 'preapplybandpassH5_list') for h5 in (args[key] or [])
                   if h5 is not None and os.path.isfile(h5) and h5_has_rotationmeasure(h5)]
            if pre:
                get_logger().warning('--treemf-fr tied: the preapplied ' + ', '.join(pre) + ' contain a rotationmeasure '
                               'soltab, which removes part of the rotation that the tie describes; pass them in '
                               '--treemf-fr-applied.')
    if args['treemf_fr_rmmax'] <= 0:
        raise Exception('--treemf-fr-rmmax should be > 0')
    for ms in mslist:
        with table(ms + '::POLARIZATION', ack=False) as t:
            corr_type = np.asarray(t.getcol('CORR_TYPE')).ravel()
        if set(corr_type.tolist()) & {9, 12} and len(corr_type) != 4:
            raise Exception(ms + ': --treemf-fr forms RR and LL from the linear correlations and needs all four '
                            '(CORR_TYPE ' + str(corr_type) + ')')
        if not ({5, 8} <= set(corr_type.tolist()) or {9, 12} <= set(corr_type.tolist())):
            raise Exception(ms + ': --treemf-fr needs RR and LL or the four linear correlations (CORR_TYPE '
                            + str(corr_type) + ')')
    return


def check_treemf_per_solve(args):
    """
    Checks of the treemf options of every treemf solve in --soltype-list. Each option can be one
    value or a list with one entry per --soltype-list entry (submods.treemf.command.
    treemf_solve_settings); the entries of the treemf solves are checked.

    Parameters
    ----------
    args : dict
        argparse inputs.
    """
    from submods.treemf.command import TREEMF_MODELS, TREEMF_PER_SOLVE, model_fits_delay, per_solve_list, \
        treemf_solve_settings
    nsolve = len(args['soltype_list'])
    for key, default in TREEMF_PER_SOLVE.items():
        try:
            per_solve_list(args.get(key, default), nsolve, '--' + key.replace('_', '-'))
        except ValueError as e:
            raise Exception(str(e))

    def number(a, key, i):
        try:
            if isinstance(a[key], bool):
                raise ValueError
            return float(a[key])
        except (TypeError, ValueError):
            raise Exception('--' + key.replace('_', '-') + ' for solve ' + str(i) + ' should be a number, got '
                            + str(a[key]))

    for i, soltype in enumerate(args['soltype_list']):
        if soltype != 'treemf':
            continue
        a = treemf_solve_settings(args, i)
        sol = ' for solve ' + str(i)
        if a['treemf_model'] not in TREEMF_MODELS:
            raise Exception('--treemf-model' + sol + ' (treemf) should be one of ' + ', '.join(TREEMF_MODELS)
                            + ', got ' + a['treemf_model'])
        for key in ('treemf_propagate', 'treemf_tiecore', 'treemf_delayshare', 'treemf_offsetshare',
                    'treemf_timetrack'):
            if not isinstance(a[key], bool):
                raise Exception('--' + key.replace('_', '-') + sol + ' should be True or False, got ' + str(a[key]))
        for key in ('treemf_tecmax', 'treemf_tecsig100', 'treemf_propagate_tecsigma', 'treemf_propagate_delaysigma',
                    'treemf_delaymax'):
            if number(a, key, i) <= 0:
                raise Exception('--' + key.replace('_', '-') + sol + ' should be > 0')
        if a['treemf_delaysigma'] is not None and number(a, 'treemf_delaysigma', i) <= 0:
            raise Exception('--treemf-delaysigma' + sol + ' should be > 0 or None')
        if a['treemf_timetrack']:
            if a['treemf_model'] not in ('tec+phase+delay', 'tec+phase'):
                raise Exception('--treemf-timetrack' + sol + ' needs --treemf-model tec+phase+delay or tec+phase, got '
                                + a['treemf_model'])
            if a['treemf_fr'] == 'free':
                raise Exception('--treemf-timetrack' + sol + " needs --treemf-fr 'none' or 'tied' (the tracker has no "
                                'free rotation measure per solution)')
            if args.get('DDE', False):
                raise Exception('--treemf-timetrack' + sol + ' is not supported with --DDE')
            if isinstance(a['treemf_timetrack_iter'], bool) or number(a, 'treemf_timetrack_iter', i) < 1 \
                    or number(a, 'treemf_timetrack_iter', i) != int(number(a, 'treemf_timetrack_iter', i)):
                raise Exception('--treemf-timetrack-iter' + sol + ' should be a whole number >= 1')
            if number(a, 'treemf_timetrack_maxwindow', i) <= 0 or number(a, 'treemf_timetrack_slow', i) < 0 \
                    or number(a, 'treemf_timetrack_delaywin', i) < 0 or number(a, 'treemf_timetrack_flagtime', i) < 0:
                raise Exception('--treemf-timetrack-maxwindow' + sol + ' should be > 0, --treemf-timetrack-slow, '
                                '--treemf-timetrack-delaywin and --treemf-timetrack-flagtime >= 0')
            if a['treemf_timetrack_delaymodel'] not in ('auto', 'median', 'clock'):
                raise Exception("--treemf-timetrack-delaymodel" + sol + " should be 'auto', 'median' or 'clock', got "
                                + str(a['treemf_timetrack_delaymodel']))
        if a['treemf_tecprior'] not in ('geometric', 'none'):
            raise Exception("--treemf-tecprior" + sol + " should be 'geometric' or 'none', got " + a['treemf_tecprior'])
        if a['treemf_bandpass'] not in ('none', 'measure') and not os.path.isfile(a['treemf_bandpass']):
            raise Exception("--treemf-bandpass" + sol + " should be 'none', 'measure' or an existing file, got "
                            + a['treemf_bandpass'])
        if number(a, 'treemf_bandpass_intl', i) <= 0:
            raise Exception('--treemf-bandpass-intl' + sol + ' should be > 0')
        if number(a, 'treemf_bandpass_intl', i) != 1.0 and (a['treemf_bandpass'] in ('none', 'measure')
                                                            or a['treemf_bandpass'].lower().endswith('.npz')):
            raise Exception('--treemf-bandpass-intl' + sol + ' applies only to a text file in --treemf-bandpass')
        if a['treemf_tec3_ddprofile'] not in ('bright', 'all'):
            raise Exception("--treemf-tec3-ddprofile" + sol + " should be 'bright' or 'all', got "
                            + a['treemf_tec3_ddprofile'])
        # delay window centre and adaptation (not used by a model without a delay)
        centre = str(a['treemf_delaycentre'])
        if centre not in ('zero', 'track', 'clock') and not os.path.exists(centre):
            raise Exception("--treemf-delaycentre" + sol + " should be 'zero', 'track', 'clock' or an existing h5parm, got "
                            + centre)
        if a['treemf_clocksplit']:
            if a['treemf_model'] != 'tec+phase+delay':
                raise Exception('--treemf-clocksplit' + sol + ' needs --treemf-model tec+phase+delay, got '
                                + a['treemf_model'])
            if args.get('DDE', False):
                raise Exception('--treemf-clocksplit' + sol + ' is not supported with --DDE')
        if number(a, 'treemf_clock_sigma', i) < 0 or number(a, 'treemf_clock_ratemax', i) <= 0 \
                or number(a, 'treemf_clock_minseg', i) <= 0:
            raise Exception('--treemf-clock-sigma' + sol + ' should be >= 0, --treemf-clock-ratemax and '
                            '--treemf-clock-minseg > 0')
        if isinstance(a['treemf_delayadapt'], bool) or number(a, 'treemf_delayadapt', i) < 0 \
                or number(a, 'treemf_delayadapt', i) != int(number(a, 'treemf_delayadapt', i)):
            raise Exception('--treemf-delayadapt' + sol + ' should be a whole number >= 0')
        if isinstance(a['treemf_delaytrack_fallback'], bool) or number(a, 'treemf_delaytrack_fallback', i) < 0 \
                or number(a, 'treemf_delaytrack_fallback', i) != int(number(a, 'treemf_delaytrack_fallback', i)):
            raise Exception('--treemf-delaytrack-fallback' + sol + ' should be a whole number >= 0')
        if centre != 'zero' or a['treemf_delayadapt'] > 0:
            if number(a, 'treemf_delaytrack_block', i) <= 0 or number(a, 'treemf_delaytrack_search', i) <= 0 \
                    or number(a, 'treemf_delaytrack_maxstep', i) < 0 or number(a, 'treemf_delaytrack_tecwander', i) < 0 \
                    or number(a, 'treemf_delaytrack_shortblock', i) < 0 or number(a, 'treemf_delaytrack_margin', i) <= 0 \
                    or number(a, 'treemf_delaytrack_nodetime', i) < 0:
                raise Exception('--treemf-delaytrack-block, --treemf-delaytrack-search and --treemf-delaytrack-margin' + sol
                                + ' should be > 0, --treemf-delaytrack-maxstep, --treemf-delaytrack-tecwander and '
                                '--treemf-delaytrack-shortblock and --treemf-delaytrack-nodetime >= 0')
            if args.get('DDE', False):
                raise Exception('--treemf-delaycentre and --treemf-delayadapt' + sol + ' are not supported with --DDE')
        elif not model_fits_delay(a['treemf_model']):
            given = per_solve_list(args.get('treemf_delaycentre', 'zero'), nsolve, '--treemf-delaycentre')[i]
            if given not in (None, 'zero'):
                get_logger().info('--treemf-delaycentre' + sol + ' is not used: model ' + a['treemf_model']
                                  + ' has no delay')
        # third-order term
        tec3 = a['treemf_tec3']
        if tec3 != 'auto':
            try:
                tec3ok = float(tec3) >= 0.0
            except ValueError:
                tec3ok = False
            if not tec3ok:
                raise Exception("--treemf-tec3" + sol + " should be 'auto' or a number >= 0 (MHz^2), got " + tec3)
        if a['treemf_tec3_fof2file'] is not None:
            if tec3 != 'auto':
                raise Exception('--treemf-tec3-fof2file' + sol + ' needs --treemf-tec3 auto')
            if not os.path.isfile(str(a['treemf_tec3_fof2file'])):
                raise Exception('--treemf-tec3-fof2file ' + str(a['treemf_tec3_fof2file']) + ' does not exist')
        if tec3 == 'auto' and (number(a, 'treemf_tec3_max', i) <= 0 or number(a, 'treemf_tec3_block', i) <= 0
                               or number(a, 'treemf_tec3_maxstep', i) < 0):
            raise Exception('--treemf-tec3-max and --treemf-tec3-block' + sol + ' should be > 0, '
                            '--treemf-tec3-maxstep >= 0')
    if args.get('DDE', False) and args.get('DDE_predict', 'WSCLEAN') != 'WSCLEAN':
        # the direction-dependent treeMF solve reads the facet model data columns
        raise Exception('soltype treemf with --DDE needs --DDE-predict=WSCLEAN (model data columns)')


def check_mixed_telescope_options(args, telescopes):
    """
    Refuse options that only work for data from one telescope, when the MSs come from several.

    The automated modes and some prediction modes have telescope-specific presets or beam handling
    that cannot be applied to a combination of telescopes.

    Parameters
    ----------
    args : dict
        Parsed facetselfcal options.
    telescopes : set of str
        Telescope names of the input MSs.
    """
    if len(telescopes) <= 1:
        return
    names = ' + '.join(sorted(telescopes))
    refused = [
        (args['auto'], '--auto'),
        (args['auto_directions'], '--auto-directions'),
        (args['delaycal'], '--delaycal'),
        (args['idg'], '--idg'),
        (args['DDE'] and args['DDE_predict'] == 'DP3', '--DDE-predict DP3'),
        (args['stack'], '--stack'),
        (args['bandpass'], '--bandpass'),
    ]
    for used, option in refused:
        if used:
            msg = (option + ' cannot be used for MSs from different telescopes (' + names
                   + '): its settings are specific to one telescope')
            terminal_print(msg)
            raise Exception(msg)


def check_blcal_options(args, telescopes):
    """
    Check the options of the baseline-based calibration (--blcal-cycles and related).

    Parameters
    ----------
    args : dict
        Parsed facetselfcal options.
    telescopes : set of str
        Telescope names of the input MSs.
    """
    if args['blcal_cycles'] is None:
        return
    def fail(msg):
        terminal_print(msg)
        raise Exception(msg)
    if not all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in args['blcal_cycles']):
        fail('--blcal-cycles must be a list of selfcal cycle numbers (integers >= 0)')
    for option, used in [('--idg', args['idg']), ('--stack', args['stack'])]:
        if used:
            fail('--blcal-cycles cannot be used with ' + option + ' (the baseline-based calibration needs a single model column)')
    if args['DDE'] and args['DDE_predict'] != 'WSCLEAN':
        fail('--blcal-cycles with --DDE needs --DDE-predict=WSCLEAN (the model is predicted with the facet solutions applied)')
    if args['blcal_telescopes'] is not None:
        if not any(tel in telescopes for tel in args['blcal_telescopes']):
            fail('--blcal-telescopes ' + str(args['blcal_telescopes']) + ' matches none of the telescopes of the MSs: '
                 + ', '.join(sorted(telescopes)))
    if args['blcal_nchan'] < 0:
        fail('--blcal-nchan must be >= 0')
    if args['blcal_minsnr'] < 0 or args['blcal_maxdev'] <= 0:
        fail('--blcal-minsnr must be >= 0 and --blcal-maxdev > 0')
    if args['blcal_uvmin'] < 0:
        fail('--blcal-uvmin must be >= 0')
    if args['blcal_solint'] is not None and not re.fullmatch(r'\d+|\d+(\.\d+)?(s|sec|m|min|h|hr)', str(args['blcal_solint'])):
        fail("--blcal-solint must be a number of time slots or a time like '30min', '120s' or '2h'")


def check_wrnnls_ddpsfgrid(args):
    """
    Check --ddpsfgrid for WR-NNLS-CLEAN in a --DDE run.

    With facet solutions WSClean makes its single PSF without the solutions, while the data are
    weighted by them. The WR-NNLS fit uses the PSF directly on the brightest source, so it needs
    the direction-dependent PSF of the grid cell of that source: --ddpsfgrid must be an odd number
    of at least WRNNLS_DDE_MIN_DDPSFGRID (odd, so that the image centre is the centre of a cell).
    When --ddpsfgrid is not set it is set once WR-NNLS-CLEAN is used (ensure_wrnnls_ddpsfgrid).

    Parameters
    ----------
    args : dict
        Parsed facetselfcal options.
    """
    if not (args['DDE'] and args['auto_wrnnls']) or args['ddpsfgrid'] is None:
        return
    if auto_wrnnls_blocker(args) is not None:  # WR-NNLS-CLEAN is not used in this run
        return
    n = int(args['ddpsfgrid'])
    if n < WRNNLS_DDE_MIN_DDPSFGRID or n % 2 == 0:
        msg = ('--ddpsfgrid must be an odd number of at least %d with --DDE and --auto-wrnnls (got %d): the '
               'WR-NNLS fit needs a PSF that includes the facet solutions, and WSClean makes its single PSF '
               'without them; an odd grid puts a cell centre on the image centre. Leave --ddpsfgrid unset '
               'to get %d.' % (WRNNLS_DDE_MIN_DDPSFGRID, n, WRNNLS_DDE_MIN_DDPSFGRID))
        terminal_print(msg)
        raise Exception(msg)


def check_polalign_cells(args, mslist):
    """
    Warn when the solve cells of polalign (MS channels times its --nchan-list entry) are wide in
    lambda^2 compared with the RM search range --polalign-rmmax (at low frequencies with averaged
    channels): an RM of pi / (cell width in lambda^2) is indistinguishable from RM 0 across regularly
    spaced cells, and within one cell an RM rotates the angle by 2 RM (cell width), which depolarises
    the cell.

    Parameters
    ----------
    args : dict
        argparse inputs.
    mslist : list of str
        Measurement Sets.
    """
    k = args['soltype_list'].index('polalign')
    entry = args['nchan_list'][k] if k < len(args['nchan_list']) else 1
    rmmax = float(args['polalign_rmmax'])
    for ms in mslist:
        with table(ms + '/SPECTRAL_WINDOW', ack=False) as t:
            freqs = np.ravel(t.getcol('CHAN_FREQ'))
            widths = np.abs(np.ravel(t.getcol('CHAN_WIDTH')))
        nch = int(format_nchan(entry, ms))
        f = float(np.min(freqs))
        lam2 = (299792458. / f) ** 2
        dlam2 = 2. * lam2 * float(np.median(widths)) * nch / f  # cell width in lambda^2 at the lowest frequency
        alias = np.pi / dlam2
        if alias < 2. * rmmax or 2. * rmmax * dlam2 > 1.:
            terminal_print('WARNING: polalign solve cells of ' + os.path.basename(ms) + ' are wide in lambda^2 for '
                           '--polalign-rmmax %g: %.3f m^2 at %.1f MHz (%d channel%s); an RM of %.1f rad/m^2 '
                           'repeats in regularly spaced cells, and an RM of %g rad/m^2 rotates the angle by %.2f rad '
                           'within one cell. Use narrower channels, a smaller --nchan-list entry for polalign or a '
                           'smaller --polalign-rmmax.'
                           % (rmmax, dlam2, f / 1e6, nch, '' if nch == 1 else 's', alias, rmmax, 2. * rmmax * dlam2))


def check_polalign(args, mslist):
    """
    Checks for soltype polalign (polarisation-angle alignment, see submods/polalign_run.py).

    Parameters
    ----------
    args : dict
        argparse inputs.
    mslist : list of str
        Measurement Sets.
    """
    def fail(msg):
        terminal_print(msg)
        raise Exception(msg)

    # also when set in a config file, where argparse does not see the combination
    if args['polalign_radius'] is not None and args['polalign_radius_hpbw'] is not None:
        fail('--polalign-radius and --polalign-radius-hpbw cannot be combined: give one of them')
    if 'polalign' not in args['soltype_list']:
        return

    if args['soltype_list'].count('polalign') > 1 or args['soltype_list'][-1] != 'polalign':
        fail('soltype polalign can be used once, as the last entry of --soltype-list')
    if args['DDE']:
        fail('soltype polalign is direction independent: it cannot be combined with --DDE')
    if args['stack']:
        fail('soltype polalign cannot be combined with --stack')
    if args['docircular'] or args['dolinear']:
        fail('soltype polalign solves in the polarisation basis of the data: do not use --docircular or --dolinear')
    for ms in mslist:
        with table(ms + '/POLARIZATION', ack=False) as t:
            corr_type = t.getcol('CORR_TYPE')[0]
        if len(corr_type) != 4:
            fail('soltype polalign needs all four correlations, ' + ms + ' has ' + str(len(corr_type)))
        with table(ms, ack=False) as t:
            frame = t.getkeyword('MEERKATCAL_FRAME') if 'MEERKATCAL_FRAME' in t.keywordnames() else 'sky'
        if frame != 'sky':
            fail('soltype polalign needs data in the sky frame (parallactic angle corrected), ' + ms
                 + ' has MEERKATCAL_FRAME=' + str(frame))
    if args['polalign_reference'] != 'mean':
        names = [os.path.basename(os.path.normpath(ms)) for ms in mslist]
        if os.path.basename(os.path.normpath(args['polalign_reference'])) not in names:
            fail('--polalign-reference ' + args['polalign_reference'] + " is not one of the MSs (or 'mean')")
    if args['polalign_region'] is not None and not os.path.isfile(args['polalign_region']):
        fail('--polalign-region ' + args['polalign_region'] + ' does not exist')
    from submods.polalign_run import parse_duration
    try:
        psi0_solint = parse_duration(args.get('polalign_psi0_solint'))
    except ValueError as err:
        fail('--polalign-psi0-solint: ' + str(err))
    if psi0_solint is not None and psi0_solint <= 0:
        fail('--polalign-psi0-solint should be positive')
    groups = args.get('polalign_groups', 'auto')
    if isinstance(groups, str) and groups.strip().lower() not in ('auto', 'ms'):
        try:
            labels = ast.literal_eval(groups.strip())
        except (ValueError, SyntaxError):
            labels = None
        if not isinstance(labels, (list, tuple)) or len(labels) != len(mslist):
            fail("--polalign-groups should be 'auto', 'ms' or a list with one label per MS (%d MSs)" % len(mslist))
    if args['polalign_radius'] is not None and args['polalign_radius'] <= 0:
        fail('--polalign-radius must be positive')
    if args['polalign_radius_hpbw'] is not None and args['polalign_radius_hpbw'] <= 0:
        fail('--polalign-radius-hpbw must be positive')
    if args['polalign_channelsout'] is not None and args['polalign_channelsout'] < 1:
        fail('--polalign-channelsout must be at least 1')
    if args['polalign_phimax'] <= 0:
        fail('--polalign-phimax must be positive')
    if args.get('polalign_rmrate', 0.) < 0:
        fail('--polalign-rmrate must be 0 or more')
    if args.get('polalign_imsize') is not None and args['polalign_imsize'] < 1:
        fail('--polalign-imsize must be at least 1')
    check_polalign_cells(args, mslist)

    # one group with a single RM interval: the absolute frame sets its psi0 and RM to zero
    from submods.polalign_run import _time_range, changes_nothing, observation_groups
    k = args['soltype_list'].index('polalign')
    if k < len(args['solint_list']):
        entry = args['solint_list'][k]
        nintervals = []
        for m, ms in enumerate(mslist):
            solint = entry[m] if isinstance(entry, (list, tuple)) else entry
            size, ntimes = format_solint(solint, ms, return_ntimes=True)
            nintervals.append(int(math.ceil(ntimes / max(int(size), 1))))
        if changes_nothing(nintervals, [_time_range(ms) for ms in mslist], observation_groups(mslist, groups)):
            if len(mslist) == 1:
                fail('soltype polalign would not change the data: only one MS was given (' + mslist[0]
                     + ') with a single solution interval, and the absolute frame sets its angle offset and RM '
                     'to zero. Give the MSs of the other observations as well (check that the command line '
                     'lists all of them), or use a --solint-list entry for polalign shorter than the '
                     'observation.')
            fail('soltype polalign would not change the data: the MSs form one group (one observation, see '
                 '--polalign-groups) with a single solution interval, and the absolute frame sets the angle '
                 'offset and RM of that group to zero. Use a --solint-list entry for polalign shorter than '
                 'the observation, or add MSs of other observations.')


def check_meerkat_holography_beam(args, mslist, test_wsclean=True):
    """
    Checks for --meerkat-beam-model holography, and the applied-beam keywords of the MeerKAT MSs.

    The holography beam contains the parallactic rotation of the feeds. EveryBeam takes the beam that is
    already applied to the data from the applied-beam keywords of the imaged column
    (submods/applied_beam.py). For every MeerKAT MS:

    - keywords on DATA: used as they are;
    - --meerkatcal output (parallactic angle corrected) without keywords: mode Full at the pointing centre
      (FIELD DELAY_DIR, which a phase shift leaves unchanged) is written on DATA;
    - any other MS without keywords: refused, its frame (corrected or not) is not known.

    Parameters
    ----------
    args : dict
        Parsed facetselfcal options.
    mslist : list of str
        Measurement Sets.
    test_wsclean : bool, optional
        Test that WSClean can apply the holography beam (False for unit tests). Default True.
    """
    def fail(msg):
        terminal_print(msg)
        raise Exception(msg)

    if args.get('meerkat_beam_model', 'polynomial') != 'holography':
        return
    meerkat = [ms for ms in mslist if telescope_of(ms) == 'MeerKAT']
    if not meerkat:
        terminal_print('--meerkat-beam-model holography: no MeerKAT Measurement Sets, the option has no effect')
        return
    aperture_arrays = sorted({telescope_of(ms) for ms in mslist} & {'LOFAR', 'MWA'})
    if aperture_arrays:
        fail('--meerkat-beam-model holography cannot be combined with ' + ' and '.join(aperture_arrays)
             + ' data: WSClean would pass the MeerKAT beam model to their element beam')
    if args['makeimage_fullpol'] and not args['disable_primary_beam']:
        msg = ('--makeimage-fullpol with --meerkat-beam-model holography: full-polarisation images made with '
               'facets (--DDE) are corrected with the holography beam; images made without facets (a run '
               'without --DDE, and with --DDE the images before the facet layout exists) are not, because '
               'the image-plane correction of WSClean (-apply-primary-beam) is only right for Stokes I with '
               'this beam')
        terminal_print('WARNING: ' + msg)
        get_logger().warning(msg)
    if test_wsclean and not args['disable_primary_beam']:
        ok, error = meerkat_holography_available(meerkat[0])
        if not ok:
            fail('--meerkat-beam-model holography: WSClean cannot apply the MeerKAT holography beam (' + error
                 + '). It needs a WSClean newer than 3.8 and an EveryBeam with the MEERKAT_HOLOGRAPHY model '
                 'and its beam file.')

    for ms in meerkat:
        keywords = read_applied_beam(ms, 'DATA')
        if keywords is not None:
            terminal_print(ms + ': ' + describe_applied_beam(keywords))
            get_logger().info('Holography beam, ' + ms + ': ' + describe_applied_beam(keywords))
            continue
        if meerkatcal_applied(ms):
            if not meerkatcal_parang_applied(ms):
                fail(ms + ': --meerkatcal output that is not corrected for the parallactic angle '
                     '(MEERKATCAL_APPLIED without parang, or MEERKATCAL_FRAME not sky); set the applied-beam '
                     'keywords on the DATA column before using --meerkat-beam-model holography')
            pointing = field_direction(ms, 'DELAY_DIR')
            reference = field_direction(ms, 'REFERENCE_DIR')
            if separation_arcsec(pointing, reference) > 1.:
                msg = (ms + ': FIELD DELAY_DIR and REFERENCE_DIR differ, the applied-beam keywords are written '
                       'at DELAY_DIR (the pointing)')
                terminal_print('WARNING: ' + msg)
                get_logger().warning(msg)
            write_applied_beam(ms, 'DATA', 'Full', pointing)
            keywords = read_applied_beam(ms, 'DATA')
            msg = (ms + ': --meerkatcal output without applied-beam keywords (parallactic angle corrected), '
                   'written: ' + describe_applied_beam(keywords))
            terminal_print(msg)
            get_logger().info(msg)
            continue
        fail(ms + ': MeerKAT data without applied-beam keywords (LOFAR_APPLIED_BEAM_MODE on the DATA column). '
             'The holography beam contains the parallactic rotation, so it needs to know whether the data are '
             'corrected for the parallactic angle. Corrected data: '
             'DP3 msin=' + ms + ' msout=. steps=[sb] sb.type=setbeam sb.beammode=full '
             'sb.direction=[<ra>,<dec>] (the direction of the correction, normally the pointing centre). '
             'Uncorrected data: python3 -c "from casacore.tables import table; '
             "table('" + ms + "', readonly=False).putcolkeyword('DATA', 'LOFAR_APPLIED_BEAM_MODE', 'None')\"")


def check_per_solve_uvcuts(args):
    """
    Checks of the per-solve uv-cuts (--uvmin, --uvmax given as a list, one entry per --soltype-list
    entry): no negative values, no more entries than solves, uvmax above uvmin for each solve, and a
    warning where --uvminscalarphasediff replaces a --uvmin value of a phase-difference solve.

    Parameters
    ----------
    args : dict
        facetselfcal options.
    """
    nsolve = len(args['soltype_list'])
    for key in ('uvmin', 'uvmax'):
        value = args[key]
        if type(value) is not list:
            continue
        if len(value) > nsolve and not args['auto']:
            terminal_print('--' + key + ' has more entries (' + str(len(value)) + ') than --soltype-list (' + str(nsolve) + ')')
            raise Exception('--' + key + ' has more entries than --soltype-list')
        for entry in value:
            if entry is not None and (entry < 0.0 or (key == 'uvmax' and entry == 0.0)):
                terminal_print('--' + key + ' values need to be positive')
                raise Exception('--' + key + ' values need to be positive')
    for k in range(nsolve):
        lo = per_solve_value(args['uvmin'], k)
        hi = per_solve_value(args['uvmax'], k)
        if lo is not None and hi is not None and hi <= lo:
            terminal_print('--uvmax needs to be larger than --uvmin (solve ' + str(k) + ', ' + str(args['soltype_list'][k]) + ')')
            raise Exception('--uvmax needs to be larger than --uvmin')
        if (args['uvminscalarphasediff'] is not None and lo is not None
                and args['soltype_list'][k] in ('scalarphasediff', 'scalarphasediffFR', 'treemfphasediff')
                and lo != args['uvminscalarphasediff']):
            terminal_print('Warning: --uvminscalarphasediff (' + str(args['uvminscalarphasediff']) + ') replaces the --uvmin value '
                           + str(lo) + ' of solve ' + str(k) + ' (' + args['soltype_list'][k] + ')')


def inputchecker(args, mslist):
    """
    Check input validity.

    Parameters
    ----------
    args : dict
        argparse inputs.
    mslist : str list
        list of ms
    """

    # telescopes of the input MSs (args['telescope'] has one name per input MS)
    telescopes = set([args['telescope']] if isinstance(args['telescope'], str) else args['telescope'])
    check_mixed_telescope_options(args, telescopes)
    check_blcal_options(args, telescopes)
    check_wrnnls_ddpsfgrid(args)
    check_polalign(args, mslist)
    check_meerkat_holography_beam(args, mslist)

    if args['remove_outside_center_box'] is not None:
         # carry out checks to see if args['remove_outside_center_box'] is correctly set by user
         # check if the box can be converted to a float number
         # check if it is a strong 'keepall' or 'auto'
         # if it is a string but not 'keepall' or 'auto' it must be a file name and then we need to check of the file exists
        try:
            float(args['remove_outside_center_box'])
        except ValueError:
            if args['remove_outside_center_box'] != 'keepall' and args['remove_outside_center_box'] != 'auto':
                if not os.path.exists(args['remove_outside_center_box']):
                    terminal_print(f"File {args['remove_outside_center_box']} does not exist.")
                    raise Exception(f"File {args['remove_outside_center_box']} does not exist.")
                # one box, circle, ellipse or polygon in sky coordinates; fail here rather than after imaging
                read_extract_region(args['remove_outside_center_box'])

    if args['channel_image_quantize_level'] < 0:
        terminal_print('--channel-image-quantize-level must be >= 0 (0 means lossless)')
        raise Exception('--channel-image-quantize-level must be >= 0 (0 means lossless)')

    if args['remove_outside_center_predict_maxms'] is not None and args['remove_outside_center_predict_maxms'] < 1:
        terminal_print('--remove-outside-center-predict-maxms must be at least 1')
        raise Exception('--remove-outside-center-predict-maxms must be at least 1')

    if args['remove_outside_center_reuse_image']:
        if not args['remove_outside_center'] or args['start'] < 1 or args['stop'] != args['start'] or args['stack']:
            msg = ('--remove-outside-center-reuse-image needs --remove-outside-center and --start=N --stop=N with '
                   'N > 0 (and no --stack)')
            terminal_print(msg)
            raise Exception(msg)

    # if args['smoothnessrefdistance_list'] contains a number higher than 0.0
    if any(x > 0.0 for x in args['smoothnessrefdistance_list']):
        # so we have a non-zero value in the list, in that case check that the list has the same length as args['soltype_list']
        if len(args['smoothnessrefdistance_list']) != len(args['soltype_list']):
            terminal_print('--smoothnessrefdistance-list and --soltype-list must have the same length')
            raise Exception('--smoothnessrefdistance-list and --soltype-list must have the same length')

    # check that the number of CPUs is >= 1 for WSClean 
    if args['ncpu_max_WSClean'] is not None:
        if args['ncpu_max_WSClean'] < 1:
            terminal_print('--ncpu-max-WSClean must be >= 1')
            raise Exception('--ncpu-max-WSClean must be >= 1')

    if args.get('max_memory_GB') is not None and args['max_memory_GB'] <= 0:
        terminal_print('--max-memory-GB must be > 0')
        raise Exception('--max-memory-GB must be > 0')

    # check that the number of CPUs is >= 1 for DP3
    if args['ncpu_max_DP3solve'] is not None:
        if args['ncpu_max_DP3solve'] < 1:
            terminal_print('--ncpu-max-DP3solve must be >= 1')
            raise Exception('--ncpu-max-DP3solve must be >= 1')

    # check that the file exists 
    if isinstance(args['imsize'], str):
        if not os.path.exists(args['imsize']):
            terminal_print(f"File {args['imsize']} does not exist.")
            raise Exception(f"File {args['imsize']} does not exist.")

    # check that the MS has only one FIELD_ID if split_fieldname is not set, otherwise the splitting will be done on the fieldname column
    if args['split_fieldname'] is None:
        for ms in mslist:
            with table(ms, readonly=True, ack=False) as t:
                if len(np.unique(t.getcol('FIELD_ID'))) != 1:
                    terminal_print(f"Measurement Set {ms} is already not a single source MS, it contains multiple FIELD_IDs. Please split the MS into single source MSs before running facetselfcal.")
                    raise Exception(f"Measurement Set {ms} is already not a single source MS, it contains multiple FIELD_IDs. Please split the MS into single source MSs before running facetselfcal.")
 
    if telescopes & {'MeerKAT', 'GMRT'}:
        # prevent users from doing a bandpass correction for a DDE solve
        if (args['preapplybandpassH5_list'][0]) is not None and args['DDE']:
            terminal_print('Pre-applying bandpass correction is not allowed for DDE solve')
            raise Exception('Pre-applying bandpass correction is not allowed for DDE solve')
        
    #if args['telescope'] == 'GMRT':
    #    # do not allow any time averaging for GMRT data
    #    # this is because of issues with the UVW coordinates for time gaps that are filled with DP3
    #    # the UVW coordinates in this filled gaps are not correct and lead to image artifacts 
    #    if args['avgtimestep'] is not None:
    #        if args['avgtimestep'] > 1:
    #            print('Time averaging cannot be used for GMRT data due to UVW issues')
    #            raise Exception('Time averaging cannot be used for GMRT data due to UVW issues')
    #    if args['remove_outside_center_avgtimestep'] > 1:
    #        print('Time averaging cannot be used for GMRT data due to UVW issues')
    #        raise Exception('Time averaging cannot be used for GMRT data due to UVW issues')        

    assert args['start'] >= 0, '--start must be >= 0'
    if args['stop'] is not None:
        assert args['stop'] >= 1, '--stop must be >= 1'

    if args['start'] > 0 and args['stop'] is None:
        terminal_print('--start>0 cannot be used without specifying --stop')
        raise Exception('--start>0 cannot be used without specifying --stop')

    if args['stop'] is not None and args['stop'] < args['start']:
        terminal_print('--stop must be greater or equal to --start')
        raise Exception('--stop must be greater or equal to --start')

    if not args['remove_outside_center'] and not args['createresidualdatacolumn']:
        # do not allow start to be the same as stop when --remove-outside-center is not set
        if args['stop'] is not None:
            if args['start'] == args['stop']:
                terminal_print('--start cannot be equal to --stop when --remove-outside-center/createresidualdatacolumn is not set')
                raise Exception('--start cannot be equal to --stop when --remove-outside-center/createresidualdatacolumn is not set')

    if 0 in args['aoflagger_correcteddata_selfcalcycle_list']:
        terminal_print('--aoflagger-correcteddata-selfcalcycle-list cannot contain 0')
        raise Exception('--aoflagger-correcteddata-selfcalcycle-list cannot contain 0') 

    if 0 in args['aoflagger_residualdata_selfcalcycle_list']:
        terminal_print('--aoflagger-residualdata-selfcalcycle-list cannot contain 0')
        raise Exception('--aoflagger-residualdata-selfcalcycle-list cannot contain 0') 

    if type(args['channelsout']) is str:
        if args['channelsout'] != 'auto':
            raise Exception("channelsout needs to be an integer or 'auto'")
    else:
        if args['channelsout'] < 1:
            terminal_print('channelsout', args['channelsout'])
            raise Exception("channelsout needs to be a positive integer")

    if type(args['channelsout']) is not str and type(args['fitspectralpol']) is not str:
        if args['fitspectralpol'] >= args['channelsout']:
            terminal_print('--fitspectralpol must be less than --channelsout')
            raise Exception('--fitspectralpol must be less than --channelsout')

    if args['aoflagger_correcteddata'] and args['DDE']:
        terminal_print('--aoflagger-correcteddata cannot be used together with --DDE')
        raise Exception('--aoflagger-correcteddata cannot be used together with --DDE')

    if args['aoflagger_strategy'] is not None:
        if not os.path.isfile(args['aoflagger_strategy']): # try full location first
            if not os.path.isfile(f'{datapath}/flagging_strategies/' + args['aoflagger_strategy']):
                terminal_print('Flagging strategy file not found:', args['aoflagger_strategy'])
                raise Exception('Flagging strategy file not found:', args['aoflagger_strategy'])
    
    if args['aoflagger_strategy_correcteddata'] is not None:
        if not os.path.isfile(args['aoflagger_strategy_correcteddata']): # try full location first
            if not os.path.isfile(f'{datapath}/flagging_strategies/' + args['aoflagger_strategy_correcteddata']):
                terminal_print('Flagging strategy file not found:', args['aoflagger_strategy_correcteddata'])
                raise Exception('Flagging strategy file not found:', args['aoflagger_strategy_correcteddata'])  

    if args['aoflagger_strategy_residualdata'] is not None:
        if not os.path.isfile(args['aoflagger_strategy_residualdata']): # try full location first
            if not os.path.isfile(f'{datapath}/flagging_strategies/' + args['aoflagger_strategy_residualdata']):
                terminal_print('Flagging strategy file not found:', args['aoflagger_strategy_residualdata'])
                raise Exception('Flagging strategy file not found:', args['aoflagger_strategy_residualdata'])  
    
    if args['aoflagger_strategy_afterbandpassapply'] is not None:
        if not os.path.isfile(args['aoflagger_strategy_afterbandpassapply']): # try full location first
            if not os.path.isfile(f'{datapath}/flagging_strategies/' + args['aoflagger_strategy_afterbandpassapply']):
                terminal_print('Flagging strategy file not found:', args['aoflagger_strategy_afterbandpassapply'])
                raise Exception('Flagging strategy file not found:', args['aoflagger_strategy_afterbandpassapply'])  

    if args['skymodelsetjy'] and args['skymodel'] is not None:
        terminal_print('--skymodelsetjy cannot be used together with --skymodel')
        raise Exception('--skymodelsetjy cannot be used together with --skymodel')
    
    if args['skymodelsetjy'] and args['skymodelpointsource'] is not None:
        terminal_print('--skymodelsetjy cannot be used together with --skymodelpointsource')
        raise Exception('--skymodelsetjy cannot be used together with --skymodelpointsource')
    
    if args['skymodelsetjy'] and args['wscleanskymodel'] is not None:
        terminal_print('--skymodelsetjy cannot be used together with --wscleanskymodel')
        raise Exception('--skymodelsetjy cannot be used together with --wscleanskymodel')

    if args['auto_directions'] and not args['DDE']:
       terminal_print('--auto_directions can only be used in combination with --DDE')
       raise Exception('--auto_directions can only be used in combination with --DDE')

    if args['auto_directions'] and not (len(telescopes) == 1 and telescopes <= {'LOFAR', 'MeerKAT'}):
       terminal_print('--auto_directions can only be used with LOFAR and MeerKAT observations for now')
       raise Exception('--auto_directions can only be used with LOFAR  and MeerKAT observations for now')

    if args['DP3_BDA_imaging'] and not args['DDE']:
        terminal_print('--DP3-BDA-imaging can only be used in combination with --DDE')
        raise Exception('--DP3-BDA-imaging can only be used in combination with --DDE')

    if args['DP3_BDA_imaging'] and args['groupms_h5facetspeedup']:
        terminal_print('--DP3-BDA-imaging cannot be used together with --groupms-h5facetspeedup')
        raise Exception('--DP3-BDA-imaging cannot be used together with --groupms-h5facetspeedup')

    if True in args['BLsmooth_list']:
        if len(args['soltypecycles_list']) != len(args['BLsmooth_list']):
            terminal_print('--BLsmooth-list length does not match the length of --soltype-list')
            raise Exception('--BLsmooth-list length does not match the length of --soltype-list')

    if args['modelstoragemanager'] not in ['stokes_i', 'sisco', 'auto', 'sisco_stokes_i', 'sisco_diagonal', 'None', 'none', None]:
         terminal_print('Model storage manager:', args['modelstoragemanager'])
         terminal_print('Wrong input for --modelstoragemanager, needs to be "stokes_i", "sisco" , "auto", "sisco_stokes_i", "sisco_diagonal", or "None"')
         raise Exception('Wrong input for --modelstoragemanager, needs to be stokes_i, sisco, auto, sisco_stokes_i, sisco_diagonal, or None')

    if args['bandpass']:
        if args['stack'] or args['DDE'] or args['stopafterskysolve'] or args['stopafterpreapply']:
            terminal_print('--bandpass cannot be used with --stack, --DDE, --stopafterskysolve, or --stopafterpreapply')
            raise Exception('--bandpass cannot be used with --stack or --DDE')
        if args['skymodel'] is None and args['skymodelpointsource'] is None \
            and args['wscleanskymodel'] is None and not args['skymodelsetjy'] \
            and telescopes != {'MeerKAT'}:
            terminal_print('skymodel, skymodelpointsource, skymodelsetjy, or wscleanskymodel needs to be set')
            raise Exception('skymodel, skymodelpointsource, or wscleanskymodel needs to be set')

    for tmp in args['BLsmooth_list']:
        # print(args['BLsmooth_list'])
        if not (isinstance(tmp, bool)):
            terminal_print('Baseline smoothing settings:', args['BLsmooth_list'])
            terminal_print('--BLsmooth-list is not a list of booleans')
            raise Exception('--BLsmooth-list is not a list of booleans')

    if args['stack']:  # avoid options that cannot be used when --stack is set
        if args['DDE']:
            terminal_print('--dde cannot be used with --stack')
            raise Exception('--dde cannot be used with --stack')
        if args['compute_phasediffstat']:
            terminal_print('--compute-phasediffstat cannot be used with --stack')
            raise Exception('--compute-phasediffstat cannot be used with --stack')
        if args['fitsmask'] is not None:
            terminal_print('--fitsmask cannot be used with --stack')
            raise Exception('--fitsmask cannot be used with --stack')
        if args['update_uvmin']:
            terminal_print('--update-uvmin cannot be used with --stack')
            raise Exception('--update-uvmin cannot be used with --stack')
        if args['update_multiscale']:
            terminal_print('--update-multiscale cannot be used with --stack')
            raise Exception('--update-multiscale cannot be used with --stack')
        if args['remove_outside_center']:
            terminal_print('--remove-outside-center cannot be used with --stack')
            raise Exception('--remove-outside-center cannot be used with --stack')
        if args['auto']:
            terminal_print('--auto cannot be used with --stack')
            raise Exception('--auto cannot be used with --stack')
        if args['tgssfitsimage'] is not None:
            terminal_print('--tgssfitsimage cannot be used with --stack')
            raise Exception('--tgssfitsimage cannot be used with --stack')
        if args['QualityBasedWeights']:
            terminal_print('--QualityBasedWeights cannot be used with --stack')
            raise Exception('--QualityBasedWeights cannot be used with --stack')

    if not args['stack']:
        if type(args['skymodel']) is list:
            terminal_print('Skymodel cannot be a list if --stack is not set')
            raise Exception('Skymodel cannot be a list if --stack is not set')

    if args['DDE'] and args['preapplyH5_list'][0] is not None:
        terminal_print('--DDE and --preapplyH5-list cannot be used together')
        raise Exception('--DDE and --preapplyH5_list cannot be used together')

    if args['DDE'] and args['startfromcorrecteddata']:
        terminal_print('--DDE and --startfromcorrecteddata cannot be used together')
        raise Exception('--DDE and --startfromcorrecteddata cannot be used together')

    if args['DDE']:
        for ms in mslist:
            with table(ms, readonly=True, ack=False) as t:
                if 'CORRECTED_DATA' in t.colnames():  # not allowed for DDE runs (because solving from DATA and imaging from DATA with an h5)
                    terminal_print(
                        'Measurement Set:',
                        ms,
                        'contains a CORRECTED_DATA column, this is not allowed when using --DDE',
                    )
                    raise Exception('CORRECTED_DATA should not be present when using option --DDE')

    if args['DDE'] and args['idg']:
        terminal_print('Option --idg cannot be used with option --DDE')
        raise Exception('Option --idg cannot be used with option --DDE')

    if not args['stack']:
        if type(args['skymodelpointsource']) is list:
            terminal_print('skymodelpointsource cannot be a list if --stack is not set')
            raise Exception('skymodelpointsource cannot be a list if --stack is not set')

    if not args['stack']:
        if type(args['wscleanskymodel']) is list:
            terminal_print('wscleanskymodel cannot be a list if --stack is not set')
            raise Exception('wscleanskymodel cannot be a list if --stack is not set')

            # sanity check for resetdir_list input
    if type(args['resetdir_list']) is not list:
        terminal_print('--resetdir-list needs to be of type list')
        raise Exception('--resetdir-list needs to be of type list')
    for resetdir in args['resetdir_list']:  # check if it contains None or a integer list-type
        if resetdir is not None:
            if type(resetdir) is not list:
                terminal_print('--resetdir-list needs to None list-items, or contain a list of directions_id')
                raise Exception('--resetdir-list needs to None list-items, or contain a list of directions_id')
            else:
                for dir_id in resetdir:
                    if type(dir_id) is not int:
                        terminal_print('--resetdir-list, direction IDs provided need to be integers')
                        raise Exception('--resetdir-list, direction IDs provided need to be integers')
                    if dir_id < 0:  # if we get here we have an integer
                        terminal_print('--resetdir-list, direction IDs provided need to be integers >= 0')
                        raise Exception('--resetdir-list, direction IDs provided need to be integers >= 0')
                    data = ascii.read(args['facetdirections'])
                    if dir_id + 1 > len(data):
                        terminal_print(
                            '--direction IDs provided for reset is too high for the number of directions provided by ' +
                            args['facetdirections'])
                        raise Exception(
                            '--direction IDs provided for reset is too high for the number of directions provided by ' +
                            args['facetdirections'])

    if args['groupms_h5facetspeedup']:
        if not args['DDE']:
            terminal_print('--groupms-h5facetspeedup can only be used with --DDE')
            raise Exception('--groupms-h5facetspeedup can only be used with --DDE')
    if args['DDE_predict'] == 'DP3':
        if args['fitspectralpol'] < 1:
            terminal_print(
                '--fitspectralpol needs to be turned on, otherwise no skymodel is produced by WSClean and we cannot predict these components with DP3. Put --DDE-predict=WSCLEAN or fitspectralpol>0')
            raise Exception('--Invalid combination of --fitspectralpol and --DDE-predict')
        if type(args['fitspectralpol']) is not str:
            if args['fitspectralpol'] < 1:
                terminal_print(
                    '--fitspectralpol needs to be turned on, otherwise no skymodel is produced by WSClean and we cannot predict these components with DP3. Put --DDE-predict=WSCLEAN or fitspectralpol>0')
                raise Exception('--Invalid combination of --fitspectralpol and --DDE-predict')

    if args['uvmin'] is not None and type(args['uvmin']) is not list:
        if args['uvmin'] < 0.0:
            terminal_print('--uvmin needs to be positive')
            raise Exception('--uvmin needs to be positive')
    check_per_solve_uvcuts(args)
    if args['uvminim'] is not None and type(args['uvminim']) is not list:
        if args['uvminim'] <= 0.0:
            terminal_print('--uvminim needs to be positive and non-zero')
            raise Exception('--uvminim needs to be positive')
    if args['wrnnls_min_dr'] is not None and args['wrnnls_min_dr'] <= 0.0:
        terminal_print('--wrnnls-min-dr needs to be positive')
        raise Exception('--wrnnls-min-dr needs to be positive')
    if args['tapergaussian'] is not None:
        if args['tapergaussian'] <= 0.0:
            terminal_print('--tapergaussian needs to be positive')
            raise Exception('--tapergaussian needs to be positive')
        if args['imager'] == 'DDFACET':
            terminal_print('--tapergaussian is only implemented for WSClean, not for DDFacet')
            raise Exception('--tapergaussian is only implemented for WSClean')
    if args['tapertukey'] is not None:
        if args['tapertukey'] <= 0.0:
            terminal_print('--tapertukey needs to be positive')
            raise Exception('--tapertukey needs to be positive')
        if args['uvmaxim'] is None:
            terminal_print('--tapertukey needs --uvmaxim (the taper rolls off the weights up to --uvmaxim)')
            raise Exception('--tapertukey needs --uvmaxim')
        if type(args['uvmaxim']) is not list and args['uvminim'] is not None and type(args['uvminim']) is not list:
            if args['uvmaxim'] - args['tapertukey'] <= args['uvminim']:
                terminal_print('--tapertukey is too wide: --uvmaxim minus --tapertukey needs to be larger than --uvminim')
                raise Exception('--tapertukey is too wide: --uvmaxim minus --tapertukey needs to be larger than --uvminim')
    if args['uvmaxim'] is not None and args['uvminim'] is not None and type(args['uvmaxim']) is not list and type(
            args['uvminim']) is not list:
        if args['uvmaxim'] <= args['uvminim']:
            terminal_print('--uvmaxim needs to be larger than --uvminim')
            raise Exception('--uvmaxim needs to be larger than --uvminim')
    if args['uvmax'] is not None and args['uvmin'] is not None and type(args['uvmax']) is not list and type(
            args['uvmin']) is not list:
        if args['uvmax'] <= args['uvmin']:
            terminal_print('--uvmax needs to be larger than --uvmin')
            raise Exception('--uvmaxim needs to be larger than --uvmin')
            # print(args['uvmax'], args['uvmin'], args['uvminim'],args['uvmaxim'])

    if ('fulljones' in args['soltype_list'] or 'leakage' in args['soltype_list'] or 'leakageamplitude' in args['soltype_list']) and args['doflagging'] and not args['forwidefield']:
        terminal_print('--doflagging is True, cannot be combined with fulljones solve, set it to False or use --forwidefield')
        raise Exception('--doflagging is True, cannot be combined with fulljones solve')

    if args['iontimefactor'] <= 0.0:
        terminal_print('BLsmooth iontimefactor needs to be positive')
        raise Exception('BLsmooth iontimefactor needs to be positive')
    if args['iontimefactor'] > 10.0:
        terminal_print('BLsmooth iontimefactor is way too high')
        raise Exception('BLsmooth iontimefactor is way too high')

    if args['ionfreqfactor'] <= 0.0:
        terminal_print('BLsmooth tecfactor needs to be positive')
        raise Exception('BLsmooth tecfactor needs to be positive')
    if args['ionfreqfactor'] > 10000.0:
        terminal_print('BLsmooth tecfactor is way too high')
        raise Exception('BLsmooth tecfactor is way too high')

    if args['phaseshiftbox'] is not None:
        if not os.path.isfile(args['phaseshiftbox']):
            terminal_print('Cannot find:', args['phaseshiftbox'])
            raise Exception('Cannot find:' + args['phaseshiftbox'])

    if args['beamcor'] not in ['auto', 'yes', 'no']:
        terminal_print('beamcor is not auto, yes, or no')
        raise Exception('Invalid input, beamcor is not auto, yes, or no')

    if args['beamcor'] != 'auto' and 'LOFAR' not in telescopes:  # (only applied to the LOFAR MSs)
        terminal_print('beamcor is a LOFAR specific option, keep this at "auto"')
        raise Exception('beamcor is a LOFAR specific option, keep this at "auto"')

    if args['DDE_predict'] not in ['DP3', 'WSCLEAN']:
        terminal_print('DDE-predict is not DP3 or WSCLEAN')
        raise Exception('DDE-predict is not DP3 or WSCLEAN')

    for nrtmp in args['normamps_list']:
        if nrtmp not in ['normamps_per_ant', 'normslope', 'normamps', 'normslope+normamps',
                         'normslope+normamps_per_ant'] and nrtmp is not None:
            terminal_print(
                'Invalid input: --normamps_list can only contain "normamps", "normslope", "normamps_per_ant", "normslope+normamps", "normslope+normamps_per_ant" or None')
            raise Exception(
                'Invalid input: --normamps_list can only contain "normamps", "normslope", "normamps_per_ant", "normslope+normamps", "normslope+normamps_per_ant" or None')

    for antennaconstraint in args['antennaconstraint_list']:
        if antennaconstraint not in ['superterp', 'coreandfirstremotes', 'core', 'remote',
                                     'all', 'international', 'alldutch', 'core-remote',
                                     'coreandallbutmostdistantremotes', 'alldutchbutnoST001',
                                     'distantremote', 'alldutchandclosegerman', 'corebutsuperterp'] \
                and antennaconstraint is not None:
            terminal_print(
                'Invalid input, antennaconstraint can only be core, superterp, corebutsuperterp, coreandfirstremotes, remote, alldutch, international, alldutchandclosegerman, or all')
            raise Exception(
                'Invalid input, antennaconstraint can only be core, superterp, corebutsuperterp, coreandfirstremotes, remote, alldutch, international, alldutchandclosegerman, or all')

    for resetsols in args['resetsols_list']:
        if resetsols not in ['superterp', 'coreandfirstremotes', 'core', 'remote', 'corebutsuperterp',
                             'all', 'international', 'alldutch', 'core-remote', 'coreandallbutmostdistantremotes',
                             'alldutchbutnoST001', 'distantremote', 'alldutchandclosegerman'] \
                and resetsols is not None:
            terminal_print(
                'Invalid input, resetsols can only be core, superterp, corebutsuperterp, coreandfirstremotes, remote, alldutch, international, distantremote, alldutchandclosegerman, or all')
            raise Exception(
                'Invalid input, resetsols can only be core, superterp, corebutsuperterp, coreandfirstremotes, remote, alldutch, international, distantremote, alldutchandclosegerman, or all')

    # most antenna constraint types are LOFAR station groups, check what exists for the telescopes.
    # With several telescopes a group only needs to exist for one of them; it is skipped for the MSs
    # of the others (see runDPPPbase).
    for ctype in args['antennaconstraint_list'] + args['resetsols_list']:
        if ctype is None:
            continue
        has_ctype = [tel for tel in sorted(telescopes) if ctype in available_antennaconstraints(tel)]
        if len(has_ctype) == 0:
            available = sorted({c for tel in telescopes for c in available_antennaconstraints(tel)})
            msg = ("antennaconstraint/resetsols '" + ctype + "' is not defined for telescope " +
                   ', '.join(sorted(telescopes)) + ', available: ' + ', '.join(available))
            terminal_print(msg)
            raise Exception(msg)
        if len(has_ctype) < len(telescopes):
            terminal_print("antennaconstraint/resetsols '" + ctype + "' is only defined for " + ', '.join(has_ctype)
                           + ', it is not used for the MSs of the other telescopes')

    # the reference antenna must be in every MS (ST001 is created later with --phaseupstations).
    # With MSs from several telescopes --refant takes one name per telescope (comma-separated),
    # and every MS must contain one of them.
    if args['refant'] is not None:
        refants = [name.strip() for name in args['refant'].split(',') if name.strip()]
        for ms in mslist:
            if 'ST001' in refants and args['phaseupstations'] is not None and telescope_of(ms) == 'LOFAR':
                continue
            with table(ms + '::ANTENNA', ack=False) as t:
                names = list(t.getcol('NAME'))
            present = [name for name in refants if name in names]
            if len(present) != 1:
                msg = ('--refant ' + args['refant'] + (' is not an antenna of ' if len(present) == 0 else
                       ' gives more than one antenna of ') + ms
                       + (' (give one reference antenna per telescope, comma-separated)' if len(telescopes) > 1 else ''))
                terminal_print(msg)
                raise Exception(msg)

    for soltype in args['soltype_list']:
        if soltype in ['phaseonly_slope', 'scalarphase_slope']:
            msg = "soltype '%s' is not available; use 'treemf' (tec+phase+delay with the Python treeMF solver)" % soltype
            terminal_print(msg)
            raise Exception(msg)
        if soltype not in ['complexgain', 'scalarcomplexgain', 'scalaramplitude',
                           'amplitudeonly', 'phaseonly', 'fulljones', 'rotation',
                           'rotation+diagonal', 'rotation+diagonalphase',
                           'rotation+diagonalamplitude', 'rotation+scalar',
                           'rotation+scalaramplitude', 'rotation+scalarphase', 'tec',
                           'tecandphase', 'scalarphase',
                           'scalarphasediff', 'scalarphasediffFR', 'phaseonly_phmin',
                           'rotation_phmin', 'tec_phmin',
                           'tecandphase_phmin', 'scalarphase_phmin',
                           'faradayrotation', 'faradayrotation+diagonal',
                           'faradayrotation+diagonalphase', 'faradayrotation+diagonalamplitude',
                           'faradayrotation+scalar', 'faradayrotation+scalaramplitude',
                           'faradayrotation+scalarphase', 'leakage', 'leakageamplitude',
                           'tec+phase', 'tec+delay', 'tec+phase+delay', 'treemf',
                           'treemfphasediff', 'polalign'] and soltype is not None:
            terminal_print('Invalid soltype input')
            raise Exception('Invalid soltype input')

    # check that there is only on scalarphasediff solve and it the first entry
    phasediff_types = ['scalarphasediff', 'scalarphasediffFR', 'treemfphasediff']
    if any(soltype in phasediff_types for soltype in args['soltype_list']):
        if args['soltype_list'][0] not in phasediff_types:
            terminal_print('scalarphasediff/scalarphasediffFR/treemfphasediff need to be to first solves in the list')
            raise Exception('scalarphasediff/scalarphasediffFR/treemfphasediff need to be to first solves in the list')
        sccount = 0
        for soltype in args['soltype_list']:
            if soltype in phasediff_types:
                sccount = sccount + 1
        if sccount > 1:
            terminal_print('only one scalarphasediff/scalarphasediffFR/treemfphasediff solve allowed')
            raise Exception('only one scalarphasediff/scalarphasediffFR/treemfphasediff solve allowed')

    # check if args['facetdirections'] is a string and if the file exists
    if args['facetdirections'] is not None:
        if type(args['facetdirections']) is str:
            if not os.path.isfile(args['facetdirections']):
                terminal_print('--facetdirections file does not exist')
                raise Exception('--facetdirections file does not exist')
        # check if args['facetdirections'] is a list and if each item is a file that exists
        elif type(args['facetdirections']) is list:
            # do not allow list of length 1, because then the user should just provide a string input instead of a list
            if len(args['facetdirections']) == 1:
                terminal_print('If only one facetdirections file is provided, it should be provided as a string, not as a list of strings')
                raise Exception('If only one facetdirections file is provided, it should be provided as a string, not as a list of strings')
            for facetdirections in args['facetdirections']:
                if not os.path.isfile(facetdirections):
                    terminal_print('--facetdirections file does not exist:', facetdirections)
                    raise Exception('--facetdirections file does not exist:' + facetdirections)
            # check that the facetdirections files have the same number of directions and that the soltypelist_includedir_ref have the same dimensions for each file, otherwise we cannot use the same reference list for all files in the DDE solve
            dirs_ref, solints_ref, smoothness_ref, soltypelist_includedir_ref = parse_facetdirections(args['facetdirections'][0], 1000, args=args)
            
            if solints_ref is not None:
                    solints_ref = np.swapaxes(np.array([solints_ref] * len(mslist)), 1, 0).T.tolist()
            if smoothness_ref is not None:
                    smoothness_ref = np.swapaxes(np.array([smoothness_ref] * len(mslist)), 1, 0).T.tolist()
            if soltypelist_includedir_ref is not None:
                soltypelist_includedir_ref = np.swapaxes(np.array([soltypelist_includedir_ref] * len(mslist)), 1, 0).T.tolist()
            for facetdirections in args['facetdirections'][1:]:
                dirs, solints, smoothness, soltypelist_includedir = parse_facetdirections(facetdirections, 1000, args=args)
                if solints is not None:
                    solints = np.swapaxes(np.array([solints] * len(mslist)), 1, 0).T.tolist()
                if smoothness is not None:
                    smoothness = np.swapaxes(np.array([smoothness] * len(mslist)), 1, 0).T.tolist()
                if soltypelist_includedir is not None:
                    soltypelist_includedir = np.swapaxes(np.array([soltypelist_includedir] * len(mslist)), 1, 0).T.tolist()

                if len(dirs) != len(dirs_ref):
                    terminal_print('All facetdirections files need to have the same number of directions')
                    raise Exception('All facetdirections files need to have the same number of directions')
                if solints_ref is not None:
                    # check that the shapes match for all files
                    if solints is None:
                        terminal_print('All facetdirections files need to have solints if one of them has solints')
                        raise Exception('All facetdirections files need to have solints if one of them has solints')
                    if np.array(solints).shape != np.array(solints_ref).shape:
                        terminal_print('All facetdirections files need to have the same solints shape')
                        raise Exception('All facetdirections files need to have the same solints shape')
                if smoothness_ref is not None:
                    # check that the shapes match for all files
                    if smoothness is None:
                        terminal_print('All facetdirections files need to have smoothness if one of them has smoothness')
                        raise Exception('All facetdirections files need to have smoothness if one of them has smoothness')
                    if np.array(smoothness).shape != np.array(smoothness_ref).shape:
                        terminal_print('All facetdirections files need to have the same smoothness shape')
                        raise Exception('All facetdirections files need to have the same smoothness shape')
                if soltypelist_includedir_ref is not None:
                    # check that the shapes match for all files
                    if soltypelist_includedir is None:
                        terminal_print('All facetdirections files need to have soltypelist_includedir if one of them has soltypelist_includedir')
                        raise Exception('All facetdirections files need to have soltypelist_includedir if one of them has soltypelist_includedir')
                # check that shapes of dirs match for all files
                if np.array(dirs).shape != np.array(dirs_ref).shape:
                    terminal_print('All facetdirections files need to have the same dirs shape')
                    raise Exception('All facetdirections files need to have the same dirs shape')
                # check that the dirs themselves match for all files
                if not np.array_equal(dirs, dirs_ref):
                    terminal_print('All facetdirections files need to have the same directions')
                    raise Exception('All facetdirections files need to have the same directions')             
            # check that the length of this list equals the length of mslist
            assert len(args['facetdirections']) == len(mslist), 'If --facetdirections is a list, its length needs to match the length of the mslist'
            
            # check that the start values for the selfcalcycle_sel are the same for all files, otherwise we cannot use the same reference list for all files in the DDE solve
            startvals_ref = parse_facetdirections(args['facetdirections'][0], 0, return_only_selfcalcycle_sel=True, args=args)
            for facetdirections in args['facetdirections'][1:]:
                startvals = parse_facetdirections(facetdirections, 0, return_only_selfcalcycle_sel=True, args=args)
                # check that arrays are the same
                if not np.array_equal(startvals, startvals_ref):
                    terminal_print('All facetdirections files need to have the same selfcalcycle_sel start values if they are provided')
                    raise Exception('All facetdirections files need to have the same selfcalcycle_sel start values if they are provided')

        else: # raise errror if args['facetdirections'] is not a string or a list
            terminal_print('--facetdirections needs to be a string or a list of strings')
            raise Exception('--facetdirections needs to be a string or a list of strings')            

    if args['DDE']:
        check_dde_circular_beam(args, mslist)
        if 'fulljones' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'rotation' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'rotation+diagonal' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'rotation+diagonalamplitude' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'rotation+diagonalphase' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'rotation+scalar' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'rotation+scalarphase' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'rotation+scalaramplitude' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'faradayrotation' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'faradayrotation+diagonal' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'faradayrotation+diagonalamplitude' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'faradayrotation+diagonalphase' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'faradayrotation+scalar' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'faradayrotation+scalarphase' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'faradayrotation+scalaramplitude' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'leakage' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')
        if 'leakageamplitude' in args['soltype_list']:
            terminal_print('Invalid soltype input in combination with --DDE')
            raise Exception('Invalid soltype input in combination with --DDE')    


        if args['wscleanskymodel'] is not None and args['facetdirections'] is None:
            terminal_print('If --DDE and --wscleanskymodel are set provide a direction file via --facetdirections')
            raise Exception('DDE with a wscleanskymodel requires a user-specified facetdirections')
        if args['wscleanskymodel'] is not None and args['Nfacets'] > 0:
            terminal_print('If --DDE and --wscleanskymodel are set you cannot use Nfacets')
            raise Exception('If --DDE and --wscleanskymodel are set you cannot use Nfacets')

    for ms in mslist:
        if not check_phaseup_station(ms):
            for soltype_id, soltype in enumerate(args['soltype_list']):
                if soltype in ['scalarphasediff', 'scalarphasediff', 'treemfphasediff']:
                    if args['antennaconstraint_list'][soltype_id] not in ['superterp', 'coreandfirstremotes', 'core',
                                                                          'remote', 'distantremote',
                                                                          'all', 'international', 'alldutch',
                                                                          'core-remote', 'corebutsuperterp',
                                                                          'coreandallbutmostdistantremotes',
                                                                          'alldutchbutnoST001',
                                                                          'alldutchandclosegerman'] and args[
                        'phaseupstations'] is None:
                        terminal_print(
                            'scalarphasediff/scalarphasediff type solves require a antennaconstraint, for example "core", or phased-up data')
                        raise Exception(
                            'scalarphasediff/scalarphasediff type solves require a antennaconstraint, or phased-up data')

    if args['boxfile'] is not None:
        if not (os.path.isfile(args['boxfile'])):
            terminal_print('Cannot find boxfile, file does not exist')
            raise Exception('Cannot find boxfile, file does not exist')

    if args['fitsmask'] is not None and args['fitsmask'] != 'nofitsmask':
        if not (os.path.isfile(args['fitsmask'])):
            terminal_print('Cannot find fitsmask, file does not exist')
            raise Exception('Cannot find fitsmask, file does not exist')

    if args['fitsmask'] is not None and args['fitsmask_start'] is not None:
        if not (os.path.isfile(args['fitsmask'])):
            terminal_print('Cannot set fitsmask and fitsmask-start at the same time')
            raise Exception('Cannot set fitsmask and fitsmask-start at the same time')

    if args['DS9cleanmaskregionfile'] is not None: 
        if not (os.path.isfile(args['DS9cleanmaskregionfile'])):
            terminal_print('Cannot find DS9cleanmaskregionfile, file does not exist')
            raise Exception('Cannot find DS9cleanmaskregionfile, file does not exist')

    if args['DS9cleanmaskregionfile_exclude'] is not None: 
        if not (os.path.isfile(args['DS9cleanmaskregionfile_exclude'])):
            terminal_print('Cannot find DS9cleanmaskregionfile_exclude, file does not exist')
            raise Exception('Cannot find DS9cleanmaskregionfile_exclude, file does not exist')

    if args['skymodel'] is not None:
        if type(args['skymodel']) is str:
            # print(type(args['skymodel']), args['skymodel'][0])
            if not (os.path.isfile(args['skymodel'])) and not (os.path.isdir(args['skymodel'])):
                terminal_print('Cannot find skymodel, file does not exist', args['skymodel'])
                raise Exception('Cannot find skymodel, file does not exist')
        if type(args['skymodel']) is list:
            for skym in args['skymodel']:
                if not os.path.isfile(skym) and not os.path.isdir(skym):
                    terminal_print('Cannot find skymodel, file does not exist', skym)
                    raise Exception('Cannot find skymodel, file does not exist')

    if args['docircular'] and args['dolinear']:
        terminal_print('Conflicting input, docircular and dolinear used')
        raise Exception('Conflicting input, docircular and dolinear used')

    if which('DP3') is None:
        terminal_print('Cannot find DP3, forgot to source lofarinit.[c]sh?')
        raise Exception('Cannot find DP3, forgot to source lofarinit.[c]sh?')

    if which('wsclean') is None:
        terminal_print('Cannot find WSclean, forgot to source lofarinit.[c]sh?')
        raise Exception('Cannot find WSClean, forgot to source lofarinit.[c]sh?')

    if which('breizorro') is None:
        terminal_print('Cannot find breizorro, forgot to install it?')
        raise Exception('Cannot find breizorro, forgot to install it?')

    if which('taql') is None:
        terminal_print('Cannot find taql, forgot to install it?')
        raise Exception('Cannot find taql, forgot to install it?')

    # Check boxfile and imsize settings
    if args['boxfile'] is None and args['imsize'] is None:
        if not checklongbaseline(sorted(args['ms'])[0]) and telescopes == {'LOFAR'}:
            terminal_print('Incomplete input detected, either boxfile or imsize is required')
            raise Exception('Incomplete input detected, either boxfile or imsize is required')
        elif telescopes == {'MeerKAT'}:
            if not args['auto'] or args['DDE']:  # auto will set imsize for MeerKAT
                terminal_print('Incomplete input detected, either boxfile or imsize is required')
                raise Exception('Incomplete input detected, either boxfile or imsize is required')
        else:
            terminal_print('Incomplete input detected, either boxfile or imsize is required')
            raise Exception('Incomplete input detected, either boxfile or imsize is required')       

    if args['boxfile'] is not None and args['imsize'] is not None:
        terminal_print('Wrong input detected, both boxfile and imsize are set')
        raise Exception('Wrong input detected, both boxfile and imsize are set')

    if args['imager'] not in ['DDFACET', 'WSCLEAN']:
        terminal_print('Wrong input detected for option --imager, should be DDFACET or WSCLEAN')
        raise Exception('Wrong input detected for option --imager, should be DDFACET or WSCLEAN')

    if args['phaseupstations'] is not None:
        if args['phaseupstations'] not in ['core', 'superterp']:
            terminal_print('Wrong input detected for option --phaseupstations, should be core or superterp')
            raise Exception('Wrong input detected for option --phaseupstations, should be core or superterp')
    if args['phaseupstations'] is not None:
        if args['phaseupstations'] in args['antennaconstraint_list']:
            terminal_print(
                'Wrong input detected for option --antennaconstraint-list, --phaseupstations is set and phased-up stations are not available anymore for --antennaconstraint-list')
            raise Exception(
                'Wrong input detected for option --antennaconstraint-list, --phaseupstations is set and phased-up stations are not available anymore for --antennaconstraint-list')

    if args['soltypecycles_list'][0] != 0:
        terminal_print('Wrong input detected for option --soltypecycles-list should always start with 0')
        raise Exception('Wrong input detected for option --soltypecycles-list should always start with 0')

    for entry in args['soltypecycles_list']:
        if isinstance(entry, dict):
            unknown = sorted(set(entry) - telescopes)
            if unknown or not all(isinstance(v, int) for v in entry.values()):
                msg = ('A --soltypecycles-list dict maps telescope names of the MSs (' + ', '.join(sorted(telescopes))
                       + ') to a start cycle, got ' + str(entry))
                terminal_print(msg)
                raise Exception(msg)
    if len(args['soltypecycles_list']) != len(args['soltype_list']):
        terminal_print('Wrong input detected, length soltypecycles-list does not match that of soltype-list')
        raise Exception('Wrong input detected, length soltypecycles-list does not match that of soltype-list')

    # DP3 applies the smoothness constraint before the tec/delay or Faraday-rotation fit, so it smooths
    # over phase wraps the fit itself handles; the fitted frequency model already makes the solutions smooth
    for soltype_id, soltype in enumerate(args['soltype_list']):
        wronginput = False
        if soltype in ['tecandphase', 'tec', 'tec_phmin', 'tecandphase_phmin', 'tec+phase', 'tec+delay', 'tec+phase+delay', 'treemf', 'delay',
                       'treemfphasediff',
                       'faradayrotation', 'faradayrotation+diagonal', 'faradayrotation+diagonalphase',
                       'faradayrotation+diagonalamplitude', 'faradayrotation+scalar',
                       'faradayrotation+scalaramplitude', 'faradayrotation+scalarphase']:
            try:  # in smoothnessconstraint_list is not filled by the user
                if args['smoothnessconstraint_list'][soltype_id] > 0.0:
                    terminal_print('smoothnessconstraint should be 0.0 for a tec/delay/faradayrotation-like solve')
                    wronginput = True
            except:
                pass
            if wronginput:
                raise Exception('smoothnessconstraint should be 0.0 for a tec/delay/faradayrotation-like solve')

    if 'treemf' in args['soltype_list']:
        check_treemf_per_solve(args)

    for smoothnessconstraint in args['smoothnessconstraint_list']:
        if smoothnessconstraint < 0.0:
            terminal_print('Smoothnessconstraint must be equal or larger than 0.0')
            raise Exception('Smoothnessconstraint must be equal or larger than 0.0')
    for smoothnessreffrequency in args['smoothnessreffrequency_list']:
        if smoothnessreffrequency < 0.0:
            terminal_print('Smoothnessreffrequency must be equal or larger than 0.0')
            raise Exception('Smoothnessreffrequency must be equal or larger than 0.0')

    if (args['skymodel'] is not None) and (args['skymodelpointsource']) is not None:
        terminal_print('Wrong input, you cannot use a separate skymodel file and then also set skymodelpointsource')
        raise Exception('Wrong input, you cannot use a separate skymodel file and then also set skymodelpointsource')
    if (args['skymodelpointsource'] is not None and type(args['skymodelpointsource']) is not list):
        if args['skymodelpointsource'] <= 0.0:
            terminal_print('Wrong input, flux density provided for skymodelpointsource is <= 0.0')
            raise Exception('Wrong input, flux density provided for skymodelpointsource is <= 0.0')
    if type(args['skymodelpointsource']) is list:
        for skymp in args['skymodelpointsource']:
            if float(skymp) <= 0.0:
                terminal_print('Wrong input, flux density provided for skymodelpointsource is <= 0.0')
                raise Exception('Wrong input, flux density provided for skymodelpointsource is <= 0.0')

    if (args['msinstartchan'] < 0):
        terminal_print('Wrong input for msinstartchan, must be larger than zero')
        raise Exception('Wrong input for msinstartchan, must be larger than zero')

    if (args['msinnchan'] is not None):
        if (args['msinnchan'] <= 0):
            terminal_print('Wrong input for msinnchan, must be larger than zero')
            raise Exception('Wrong input for msinnchan, must be larger than zero')
    if (args['msinntimes'] is not None):
        if (args['msinntimes'] <= 1):
            terminal_print('Wrong input for msinntimes, must be larger than 1')
            raise Exception('Wrong input for msinntimes, must be larger than 1')

    if (args['skymodelpointsource'] is not None) and (args['predictskywithbeam']):
        terminal_print('Combination of skymodelpointsource and predictskywithbeam not supported')
        terminal_print('Provide a skymodel file to predict the sky with the beam')
        raise Exception('Combination of skymodelpointsource and predictskywithbeam not supported')

    if (args['wscleanskymodel'] is not None) and (args['skymodelpointsource']) is not None:
        terminal_print('Wrong input, you cannot use a wscleanskymodel and then also set skymodelpointsource')
        raise Exception('Wrong input, you cannot use a wscleanskymodel and then also set skymodelpointsource')

    if (args['wscleanskymodel'] is not None) and (args['skymodel']) is not None:
        terminal_print('Wrong input, you cannot use a wscleanskymodel and then also set skymodel')
        raise Exception('Wrong input, you cannot use a wscleanskymodel and then also set skymodel')

    if (args['wscleanskymodel'] is not None) and (args['predictskywithbeam']):
        terminal_print('Combination of wscleanskymodel and predictskywithbeam not supported')
        terminal_print('Provide a skymodel component file to predict the sky with the beam')
        raise Exception('Combination of wscleanskymodel and predictskywithbeam not supported')

    if args['solve_imaging_weights'] and (args['imager'] != 'WSCLEAN' or args['stack']):
        terminal_print('--solve-imaging-weights needs WSClean imaging and cannot be used with --stack')
        raise Exception('--solve-imaging-weights needs WSClean imaging and cannot be used with --stack')

    if (args['wscleanskymodel'] is not None) and (args['imager'] == 'DDFACET'):
        terminal_print('Combination of wscleanskymodel and DDFACET as an imager is not supported')
        raise Exception('Combination of wscleanskymodel and DDFACET as an imager is not supported')
    if (args['wscleanskymodel'] is not None):
        if len(glob.glob(args['wscleanskymodel'] + '-????-model.fits')) < 2 and len(glob.glob(args['wscleanskymodel'] + '-????-model.fits.gz')) < 2:
            terminal_print('Not enough WSClean channel model images found')
            terminal_print(
                'Matching WSClean model images:',
                glob.glob(args['wscleanskymodel'] + '-????-model.fits*'),
            )
            raise Exception('Not enough WSClean channel model images found')
        if (args['wscleanskymodel'].find('/') != -1):
            terminal_print('wscleanskymodel contains a slash, not allowed, needs to be in pwd')
            raise Exception('wscleanskymodel contains a slash, not allowed, needs to be in pwd')
        if (args['wscleanskymodel'].find('..') != -1):
            terminal_print('wscleanskymodel contains .., not allowed, needs to be in pwd')
            raise Exception('wscleanskymodel contains .., not allowed, needs to be in pwd')
    return


def check_if_ms_exists(mslist):
    """
    Check if all measurement sets in the provided list exist.

    Parameters
    ----------
    mslist : list of str
        List of paths to Measurement Set directories to check.

    Returns
    -------
    None

    Raises
    ------
    Exception
        If any MS directory does not exist.
    """
    for ms in mslist:
        if not os.path.isdir(ms):
            # print in red color
            terminal_print("\033[91m" + ms + "\033[0m", "\033[91m does not exist\033[0m")
            raise Exception('ms does not exist')
    return


def removenonms(mslist):
    """
    Remove files that are not MS (ending on wrong extension)

    Parameters
    ----------
    mslist : list of str
        Candidate paths from which non-Measurement-Set files are removed.

    Returns
    -------
    New list
    """
    newmslist = []
    for ms in mslist:
        if ms.lower().endswith(('.h5', '.png', '.parset', '.fits', '.backup', '.obj', '.log', '.reg', '.gz', '.tar',
                                '.tmp', '.ddfcache')) or \
                ms.lower().startswith(('solution_plots_', 'solintimage')):
            terminal_print('WARNING, removing ', ms, 'not a ms-type? Removed it!')
        else:
            newmslist.append(ms)
    return newmslist


def check_valid_ms(mslist):
    """
    Validates a list of Measurement Set (MS) directories.
    This function performs the following checks on each MS in the provided list:
    1. Verifies that each MS path exists and is a directory.
    2. Ensures that no MS path starts with a '.' character (to avoid relative or hidden paths).
    3. Checks that each MS contains more than 20 unique time steps (sufficient data for self-calibration).
    4. Ensures there are no duplicate MS entries in the list.
    5. Checks that there is only one spectral window (SPW) in each MS.
    6. Validates that each MS has a perfectly regularized time-baseline grid structure.
    7. Checks that the MS is a directory and not some other file type.

    Parameters
    ----------
    mslist : list of str
        List of paths to Measurement Set directories to validate.

    Returns
    -------
    None

    Raises
    ------
    Exception
        If any MS directory does not exist.
    Exception
        If any MS path starts with a '.' character.
    Exception
        If any MS contains 20 or fewer unique time steps.
    Exception
        If there are duplicate MS entries in the list.
    Exception
        If any MS contains more than one spectral window (SPW).
    Exception
        If any MS is not perfectly regularized.
    Exception
        If any MS path is not a directory.
    """
    for ms in mslist:
        if not os.path.isdir(ms):
            terminal_print('Measurement Set:', ms, ' does not exist')
            raise Exception('ms does not exist')
        if ms.startswith("."):
            terminal_print('Measurement Set:', ms, ' This ms starts with a "." character, this is not allowed')
            raise Exception('Invalid ms name, do not use relative paths')

    # check we have a directory and not some other file type 
    for ms in mslist:
        if not os.path.isdir(ms):
            terminal_print('Measurement Set:', ms, ' is not a directory, this is not allowed')
            raise Exception('Invalid ms name, do not use relative paths')

    # check that each MS contains only one spectral window (SPW)
    for ms in mslist:
        with table(ms + '::SPECTRAL_WINDOW', readonly=True, ack=False) as t:
            n_spws = t.nrows()
        if n_spws != 1:
            terminal_print('Measurement Set:', ms, ' contains more than one spectral window (SPW)')
            raise Exception('Each MS must contain exactly one spectral window (SPW)')

    # check if MS is regularized
    for ms in mslist:
        if not is_ms_regularized(ms):
            # non-regular input MSs are regularised before this check (regularise_mslist),
            # so this means that regularisation failed or was skipped
            terminal_print('Measurement Set:', ms, ' is not perfectly regularized')
            raise Exception('Each MS must have a perfectly regularized time-baseline grid structure '
                            '(the same baselines at every time stamp)')

    # check that each MS contains more than 20 unique time steps
    for ms in mslist:
        t = table(ms, ack=False)
        times = np.unique(t.getcol('TIME'))
        telescope = telescope_of(ms)
        if (len(times) <= 20) and not (telescope == 'MWA'): # MWA has many very short scans
            terminal_print('---------------------------------------------------------------------------')
            terminal_print('ERROR, ', ms, 'not enough timesteps in ms/too short observation')
            terminal_print('---------------------------------------------------------------------------')
            raise Exception(
                'You are providing an MS with less than 21 timeslots, that is not enough to self-calibrate on')
        t.close()

    # check for duplicates in the mslist
    if any(mslist.count(x) > 1 for x in mslist):
        terminal_print('There are duplicates in the mslist, please remove them')
        raise Exception('There are duplicates in the mslist, please remove them')
    return
