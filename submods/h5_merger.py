import os
import sys
import warnings
from glob import glob
from argparse import ArgumentParser
from collections import OrderedDict
import ast

from numpy import (
    zeros, ones, round, unique, array_equal, append, isfinite, complex128,
    expand_dims, pi, array, all, exp, angle, sort, sum, take,
    diff, transpose, abs, cos, sin, float32, arange, broadcast_to, repeat, asarray)
from scipy.interpolate import interp1d
import tables
from astropy.coordinates import SkyCoord
from astropy import units as u
from casacore import tables as ct
from losoto.h5parm import h5parm
from losoto.lib_operations import reorderAxes

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
try:
    from .h5_helpers.polchange import PolChange, overwrite_table
    from .h5_helpers.slicing import get_slices, get_double_slice
    from .h5_helpers.general_utils import remove_numbers, make_utf8, find_closest_indices, repack, running_mean, _degree_to_radian
    from .h5_helpers.make_template_h5 import Template
    from .h5_helpers.multidir_h5 import same_weights_multidir, is_multidir
    from .fair_log.config import add_config_to_h5, add_version_to_h5, get_config_from_h5, get_facetselfcal_version_from_h5
except ImportError:
    from h5_helpers.polchange import PolChange, overwrite_table
    from h5_helpers.slicing import get_slices, get_double_slice
    from h5_helpers.general_utils import remove_numbers, make_utf8, find_closest_indices, repack, running_mean, _degree_to_radian
    from h5_helpers.make_template_h5 import Template
    from h5_helpers.multidir_h5 import same_weights_multidir, is_multidir
    from fair_log.config import add_config_to_h5, add_version_to_h5, get_config_from_h5, get_facetselfcal_version_from_h5

__all__ = ['merge_h5', 'output_check', 'move_source_in_sourcetable', 'h5_check']

__author__ = "Jurjen de Jong (jurjendejong@strw.leidenuniv.nl)"

diagdiag_math = r"""
Diagonal times Diagonal
-------------------------------------------------

 /Axx  0 \     /Bxx  0 \     /Axx*Bxx   0   \ 
|         | X |         | = |                |
 \ 0  Ayy/     \ 0  Byy/     \   0   Ayy*Byy/

-------------------------------------------------
 """

diagfull_math = r"""
Diagonal times Fulljones
-------------------------------------------------

 /Axx  0 \     /Bxx Bxy\     /Axx*Bxx  Axx*Bxy\ 
|         | X |         | = |                  |
 \ 0  Ayy/     \Byx Byy/     \Ayy*Byx  Ayy*Byy/

-------------------------------------------------
 """

fulldiag_math = r"""
 Fulljones times Diagonal
-------------------------------------------------

 /Axx Axy \     /Bxx  0 \     /Axx*Bxx  Axy*Byy\ 
|          | X |         | = |                  |
 \Ayx  Ayy/     \ 0  Byy/     \Ayx*Bxx  Ayy*Byy/

-------------------------------------------------
"""

doublefulljones_math = r"""
 Fulljones times Fulljones
-------------------------------------------------

 /Axx Axy \     /Bxx  Bxy \     /Axx*Bxx + Axy*Byx  Axy*Byy + Axx*Bxy\ 
|          | X |           | = |                                      |
 \Ayx  Ayy/     \ Byx  Byy/     \Ayx*Bxx + Ayy*Byx  Ayy*Byy + Ayx*Bxy/

-------------------------------------------------
"""

debug_message = 'Please contact jurjendejong@strw.leidenuniv.nl.'


def copy_antennas_from_MS_to_h5(MS, h5, solset):
    """
    Copy the antennas from an MS to an h5 file

    :param MS: measurement set
    :param h5: h5 file
    :param solset: solution set name
    """

    # Read MS antennas
    with ct.table(MS + "::ANTENNA", ack=False) as t:
        new_antlist = t.getcol('NAME')
        new_antpos = t.getcol('POSITION')
        antennas_ms = list(zip(new_antlist, new_antpos))

    # Open H5 antenna table
    with tables.open_file(h5, 'r+') as T:
        ss = T.root._f_get_child(solset)
        ants_h5 = [a.decode('utf8') if type(a) != str else a for a in
                   T.root._f_get_child(solset)._f_get_child(list(ss._v_groups.keys())[0]).ant[:]]
        # Write antenna table
        if ants_h5 == new_antlist:
            overwrite_table(T, solset, 'antenna', antennas_ms, title=None)
        else:
            new_antennas = list(zip(ants_h5, [[0., 0., 0.]] * len(ants_h5)))
            for n, ant in enumerate(antennas_ms):
                ant_ms = make_utf8(ant[0])
                # add antenna from ms if not in H5
                if ant_ms in list(ants_h5):
                    new_antennas[ants_h5.index(ant_ms)] = ant
            ss.antenna._f_remove()
            T.create_table(ss, 'antenna', array(new_antennas, dtype=[('name', 'S16'), ('position', '<f4', (3,))]),
                           title='Antenna names and positions')

    return


def has_rotation(h5_table):
    """
    Verify if h5parm has a rotation table
    """

    with tables.open_file(h5_table, mode='r') as H:
        for solset in H.root._v_groups.values():
            for soltab in solset._v_groups.keys():
                if 'rotation' in soltab:
                    return True
        return False


def coordinate_distance(c1, c2):
    """
    Find distance between sources

    :param c1: first coordinate
    :param c2: second coordinate
    """
    if sys.version_info.major == 2:
        print("WARNING: --min_distance function does not work in Python 2")
        return 9999

    if abs(c1[0]) < 2 * pi and abs(c1[1]) < pi / 2 and abs(c2[0]) < 2 * pi and abs(c2[1]) < pi / 2:
        c1 = SkyCoord(c1[0], c1[1], unit='radian', frame='icrs')  # your coords
        c2 = SkyCoord(c2[0], c2[1], unit='radian', frame='icrs')
    else:
        c1 = SkyCoord(c1[0], c1[1], unit='degree', frame='icrs')  # your coords
        c2 = SkyCoord(c2[0], c2[1], unit='degree', frame='icrs')
    return c1.separation(c2).to(u.degree).value


class MergeH5:
    """Merge multiple h5 tables"""

    def __init__(self, h5_out, h5_tables=None, ms_files=None, h5_time_freq=None, freq_res=None, time_res=None,
                 convert_tec=True, convert_delay=True, merge_all_in_one=False, solset='sol000', filtered_dir=None, no_antenna_crash=None,
                 freq_concat=None, time_concat=None):
        """
        :param h5_out: name of merged output h5 table
        :param h5_tables: h5 tables to merge, can be both list and string
        :param ms_files: read time and frequency from measurement set
        :param h5_time_freq: read time and frequency from h5
        :param freq_res: frequency resolution in kHz
        :param time_res: time resolution in seconds
        :param convert_tec: convert TEC to phase or not
        :param convert_delay: convert delay to phase or not
        :param merge_all_in_one: merge all in one direction
        :param solset: solset name
        :param filtered_dir: directions to filter (needs to be list with indices)
        :param no_antenna_crash: do not crash if antenna tables are not the same between h5s
        :param freq_concat: merging tables with different frequencies
        :param time_concat: merging tables with different time chunks
        """
        self.h5name_out = h5_out
        self.solset = solset
        self.convert_tec = convert_tec
        self.convert_delay = convert_delay
        self.has_converted_tec = False
        self.has_converted_delay = False
        self.merge_all_in_one = merge_all_in_one
        self.freq_concat = freq_concat
        self.time_concat = time_concat
        self.filtered_dir = filtered_dir if filtered_dir else None
        # possible solution axis in order used for our merging script
        self.solaxnames = ['pol', 'dir', 'ant', 'freq', 'time']

        # Load MS files
        if isinstance(ms_files, list):
            self.ms = ms_files
        elif isinstance(ms_files, str):
            self.ms = glob(ms_files)
        else:
            self.ms = []

        # Load H5 tables
        if isinstance(h5_tables, list):
            self.h5_tables = h5_tables
        elif isinstance(h5_tables, str):
            self.h5_tables = glob(h5_tables)
        else:
            print('No H5 table given. Using all H5 files in the current folder.')
            self.h5_tables = glob('*.h5')

        # get time and freq axis
        if type(h5_time_freq) == bool and h5_time_freq == True:
            if len(self.ms) > 0:
                print('Ignore MS for time and freq axis, as --h5_time_freq is given.')
            self.ax_time = array([])
            self.ax_freq = array([])
            for h5_name in self.h5_tables:
                with tables.open_file(h5_name) as h5:
                    for solset in h5.root._v_groups.keys():
                        ss = h5.root._f_get_child(solset)
                        for soltab in ss._v_groups.keys():
                            st = ss._f_get_child(soltab)
                            axes = make_utf8(st.val.attrs['AXES']).split(',')
                            if 'time' in axes:
                                time = st._f_get_child('time')[:]
                                self.ax_time = sort(unique(append(self.ax_time, time)))
                            else:
                                print('No time axes in ' + h5_name + '/' + solset + '/' + soltab)
                            if 'freq' in axes:
                                freq = st._f_get_child('freq')[:]
                                self.ax_freq = sort(unique(append(self.ax_freq, freq)))
                            else:
                                print('No freq axes in ' + h5_name + '/' + solset + '/' + soltab)
        elif type(h5_time_freq) == str:
            if len(self.ms) > 0:
                print('Ignore MS for time and freq axis, as --h5_time_freq is given.')
            print('Take the time and freq from the following h5 solution file:\n' + h5_time_freq)
            with tables.open_file(h5_time_freq) as T:
                self.ax_time = T.root.sol000.phase000.time[:]
                self.ax_freq = T.root.sol000.phase000.freq[:]

        # use ms files for available information
        elif len(self.ms) > 0:
            print('Take the time and freq from the following measurement sets:\n' + '\n'.join(self.ms))
            self.ax_time = array([])
            self.ax_freq = array([])
            for m in self.ms:
                with ct.taql('SELECT CHAN_FREQ, CHAN_WIDTH FROM ' + os.path.abspath(m) + '::SPECTRAL_WINDOW') as t:
                    self.ax_freq = append(self.ax_freq, t.getcol('CHAN_FREQ')[0])

                with ct.table(m, ack=False) as t:
                    self.ax_time = append(self.ax_time, t.getcol('TIME'))

            self.ax_time = array(sorted(unique(self.ax_time)))
            self.ax_freq = array(sorted(unique(self.ax_freq)))

        # if no ms files, use the longest time and frequency resolution from h5 tables
        else:
            print(
                'No MS or h5 file given for time/freq axis.\nUse frequency and time axis by combining all input h5 tables.')
            self.ax_time = array([])
            self.ax_freq = array([])
            for h5_name in self.h5_tables:
                with tables.open_file(h5_name) as h5:
                    for solset in h5.root._v_groups.keys():
                        ss = h5.root._f_get_child(solset)
                        for soltab in ss._v_groups.keys():
                            st = ss._f_get_child(soltab)
                            axes = make_utf8(st.val.attrs['AXES']).split(',')
                            if 'time' in axes:
                                time = st._f_get_child('time')[:]
                                self.ax_time = sort(unique(append(self.ax_time, time)))
                            else:
                                print('No time axes in ' + h5_name + '/' + solset + '/' + soltab)
                            if 'freq' in axes:
                                freq = st._f_get_child('freq')[:]
                                self.ax_freq = sort(unique(append(self.ax_freq, freq)))
                            else:
                                print('No freq axes in ' + h5_name + '/' + solset + '/' + soltab)

        if time_res is not None:
            if self.ax_time.min() == self.ax_time.max():
                print("WARNING: Only one time value in input --> Cannot use `time_res`.")
            else:
                self.ax_time = arange(self.ax_time.min(), self.ax_time.max(), time_res)

        if freq_res is not None:
            if self.ax_freq.min() == self.ax_freq.max():
                print("WARNING: Only one frequency value in input --> Cannot use `freq_res`.")
            else:
                self.ax_freq = arange(self.ax_freq.min(), self.ax_freq.max(), freq_res*1000)

        # get polarization output axis and check number of error and tec tables in merge list
        self.polarizations, polarizations = [], []
        self.doublefulljones = False
        self.tecnum, self.errornum = 0, 0  # to average in case of multiple tables
        self.fulljones_h5num = None  # index in h5_tables of the (first) fulljones table
        for n, h5_name in enumerate(self.h5_tables):
            with tables.open_file(h5_name) as h5:
                if 'phase000' in h5.root.sol000._v_children.keys() \
                        and 'pol' in make_utf8(h5.root.sol000.phase000.val.attrs["AXES"]).split(','):
                    polarizations = h5.root.sol000.phase000.pol[:]

                    # having two fulljones solution files to merge --> we will use a matrix multiplication for this type of merge
                    if len(polarizations) == len(self.polarizations) == 4:
                        self.doublefulljones = True
                        self.fulljones_phases = OrderedDict()
                        self.fulljones_amplitudes = OrderedDict()

                # amplitude-only table (no phase000) with a polarization axis
                elif 'amplitude000' in h5.root.sol000._v_children.keys() \
                        and 'pol' in make_utf8(h5.root.sol000.amplitude000.val.attrs["AXES"]).split(','):
                    polarizations = h5.root.sol000.amplitude000.pol[:]

                if len(polarizations) == 4 and self.fulljones_h5num is None:
                    self.fulljones_h5num = n

                # take largest polarization list/array
                if len(polarizations) > len(self.polarizations):
                    if type(self.polarizations) == list:
                        self.polarizations = polarizations
                    else:
                        self.polarizations = polarizations.copy()

                if 'tec000' in h5.root.sol000._v_children.keys():
                    self.tecnum += 1
                if 'error000' in h5.root.sol000._v_children.keys():
                    self.errornum += 1

        if time_concat:
            self.tecnum=1
            self.errornum=1

        # check if fulljones
        if len(self.polarizations) == 4:
            self.fulljones = True
        elif len(self.polarizations) > 4 or len(self.polarizations) == 3:
            sys.exit('Output solutions cannot have ' + str(len(self.polarizations)) + ' solutions')
        else:
            self.fulljones = False

        print('Output polarization:\n' + str(self.polarizations))
        self.poldim = len(self.polarizations)

        # validation checks
        if len(self.ax_freq) == 0:
            sys.exit('ERROR: Cannot read frequency axis from input MS set or input H5.')
        if len(self.ax_time) == 0:
            sys.exit('ERROR: Cannot read time axis from input MS or input H5.')
        if not self.have_same_antennas and not no_antenna_crash:
            sys.exit('ERROR: Antenna tables are not the same')

        # directions in an ordered dictionary
        self.directions = OrderedDict()
        if self.doublefulljones:
            # the matrix product of two fulljones tables (matrix_multiplication) has no direction axis
            for h5_name in self.h5_tables:
                with tables.open_file(h5_name) as h5:
                    for st in ('phase000', 'amplitude000'):
                        if st in h5.root.sol000._v_children.keys() \
                                and len(h5.root.sol000._f_get_child(st).dir[:]) > 1:
                            sys.exit('ERROR: merging two fulljones tables is only supported for one direction; '
                                     + h5_name + ' has several')

    @property
    def have_same_antennas(self):
        """
        Compare antenna tables across all H5 files.
        All antenna tables should be the same.

        :return: Boolean indicating whether antennas are the same (True/False).
        """

        for i, h5_name1 in enumerate(self.h5_tables):
            with tables.open_file(h5_name1, mode='r') as H_ref:
                for solset1 in H_ref.root._v_groups.values():
                    ss1 = solset1
                    antennas_ref = ss1.antenna[:]

                    # Check antennas within the same file
                    for soltab1 in ss1._v_groups.values():
                        antennas1 = soltab1.ant[:]
                        if len(antennas_ref['name']) != len(antennas1) or not array_equal(antennas_ref['name'],
                                                                                          antennas1):
                            self._print_antenna_mismatch(h5_name1, solset1._v_name, antennas_ref['name'],
                                                         soltab1._v_name, antennas1)
                            return False

                    # Check antennas across other H5 files
                    for h5_name2 in self.h5_tables[i + 1:]:
                        with tables.open_file(h5_name2, mode='r') as H:
                            for solset2 in H.root._v_groups.values():
                                antennas2 = solset2.antenna[:]
                                if len(antennas_ref['name']) != len(antennas2['name']) or not array_equal(
                                        antennas_ref['name'], antennas2['name']):
                                    self._print_antenna_mismatch_between_files(h5_name1, h5_name2, antennas_ref['name'],
                                                                               antennas2['name'])
                                    return False
        return True

    @staticmethod
    def _print_antenna_mismatch(h5_name, solset_name, antennas_ref, soltab_name, antennas):
        """
        Print a message for antenna mismatch within the same H5 file.
        """
        message = '\n'.join([
            f'\nMismatch in antenna tables in {h5_name}',
            f'Antennas from {solset_name}/antenna: {antennas_ref}',
            f'Antennas from {solset_name}/{soltab_name}/ant: {antennas}'
        ])
        print(message)

    @staticmethod
    def _print_antenna_mismatch_between_files(h5_name1, h5_name2, antennas_ref, antennas):
        """
        Print a message for antenna mismatch between two H5 files.
        """
        message = '\n'.join([
            f'\nMismatch between antenna tables from {h5_name1} and {h5_name2}',
            f'Antennas from {h5_name1}: {antennas_ref}',
            f'Antennas from {h5_name2}: {antennas}'
        ])
        print(message)

    def concat(self, values, soltab, axes, ax_name):
        """
        Concat instead of interpolation

        :param values: values (phase or amplitude)
        :param soltab: amplitude or phase soltab
        :param axes: h5 axes (to be concatted)
        :param ax_name: over time or freq

        :return: concattenated
        """

        if ax_name == 'freq':
            axes_new = self.ax_freq
        elif ax_name == 'time':
            axes_new = self.ax_time
        else:
            sys.exit("ERROR: Should not arrive here")

        shape = list(values.shape)
        shape[self.axes_current.index(ax_name)] = len(axes_new)
        values_tmp = zeros(shape)
        if 'pol' in self.axes_current and 'amplitude' in soltab:
            values_tmp[get_slices(values_tmp, -1, self.axes_current.index('pol'))] = 1
            values_tmp[get_slices(values_tmp, 0, self.axes_current.index('pol'))] = 1

        idx = find_closest_indices(axes, axes_new)

        values_tmp[get_slices(values_tmp, idx, self.axes_current.index(ax_name))] = values[:]

        return values_tmp

    def _unpack_h5(self, st, solset, soltab):
        """
        Unpack, check, and reorder the values from the h5 table to merge.

        :param st: solution table
        :param solset: solset name
        :param soltab: soltab name

        :return: values, time axis, frequency axis
        """

        # Check if there is a polarization axes
        if 'pol' in st.getAxesNames():
            print("polarization is in {solset}/{soltab}".format(solset=solset, soltab=soltab))
        else:
            print("polarization is not in {solset}/{soltab}".format(solset=solset, soltab=soltab))

        # Get time axes
        time_axes = st.getAxisValues('time')

        # Get freq axes
        if 'freq' in st.getAxesNames():
            freq_axes = st.getAxisValues('freq')
        else:
            freq_axes = self.ax_freq

        # Do checks
        if (self.ax_time[0] > time_axes[-1] or time_axes[0] > self.ax_time[-1]) and (
                len(time_axes) > 1 and len(self.ax_time) > 1):
            sys.exit("ERROR: Time axes of h5 and MS are not overlapping.\n"
                     "SUGGESTION: add --h5_time_freq=true if you want to use the input h5 files to construct the time and freq axis.")
        if (self.ax_freq[0] > freq_axes[-1] or freq_axes[0] > self.ax_freq[-1]) and (
                len(freq_axes) > 1 and len(self.ax_freq) > 1) and not self.freq_concat:
            sys.exit("ERROR: Frequency axes of h5 and MS are not overlapping.\n"
                     "SUGGESTION: add --h5_time_freq=true if you want to use the input h5 files to construct the time and freq axis.")
        if float(soltab[-3:]) > 0:
            sys.exit("ERROR: {soltab} does not end on 000".format(soltab=soltab))
        for av in self.axes_final:
            if av in st.getAxesNames() and st.getAxisLen(av) == 0:
                print("No {av} in {solset}/{soltab}".format(av=av, solset=solset, soltab=soltab))

        if len(st.getAxesNames()) != len(st.getValues()[0].shape):
            sys.exit('ERROR: Axes ({axlen}) and Value dimensions ({vallen}) are not equal'.format(
                axlen=len(st.getAxesNames()), vallen=len(st.getValues()[0].shape)))

        print('Value shape before --> {values}'.format(values=st.getValues()[0].shape))

        # Reorder and add dir
        axes_current = [an for an in self.solaxnames if an in st.getAxesNames()]
        if 'dir' in st.getAxesNames():
            values = reorderAxes(st.getValues()[0], st.getAxesNames(), axes_current)
        else:
            print('Add dir axis.')
            origin_values = st.getValues()[0]
            if 'dir' not in axes_current:
                if 'pol' not in axes_current:
                    axes_current.insert(0, 'dir')
                else:
                    axes_current.insert(1, 'dir')
            values = reorderAxes(origin_values.reshape(origin_values.shape + (1,)), st.getAxesNames() + ['dir'],
                                 axes_current)

        # current axes for reordering of axes
        self.axes_current = [an for an in self.solaxnames if an in st.getAxesNames()]

        if 'dir' not in self.axes_current:
            if 'pol' in self.axes_current:
                self.axes_current.insert(1, 'dir')
            else:
                self.axes_current.insert(0, 'dir')

        # remove invalid values
        values = self.remove_invalid_values(st.getType(), values, self.axes_current)

        if remove_numbers(st.getType()) in {'tec', 'delay'}:

            # Add frequency axis if missing
            if 'freq' not in st.getAxesNames():
                freq_axis = self.axes_final.index('freq') - len(self.axes_final)

                values = expand_dims(values, axis=freq_axis)
                self.axes_current.insert(-1, 'freq')

                values = append(
                    *([values] * len(self.ax_freq)),
                    axis=-2
                )

            # Prepare frequency reshape once
            freq_shape = [1] * values.ndim
            freq_shape[self.axes_current.index('freq')] = -1
            freq_values = self.ax_freq.reshape(freq_shape)

            converters = {
                'tec': (self.convert_tec, self.tecphase_conver),
                'delay': (self.convert_delay, self.delay_conver),
            }

            do_convert, converter = converters[remove_numbers(st.getType())]

            if do_convert:
                values = converter(values, freq_values)
                soltab = 'phase'

        # expand pol dimensions
        if self.fulljones:
            if 'pol' not in self.axes_current:
                values = self._expand_poldim(values, 4, remove_numbers(soltab), False)
                self.axes_current.insert(0, 'pol')
            elif st.getAxisLen('pol') != 4:
                values = self._expand_poldim(values, 4, remove_numbers(soltab), True)
        elif 'pol' in self.axes_current and 'pol' in self.axes_final:
            if st.getAxisLen('pol') > self.phases.shape[0]:
                self.phases = self._expand_poldim(self.phases, st.getAxisLen('pol'), remove_numbers(soltab), True)
            elif len(self.polarizations) > st.getAxisLen('pol'):
                values = self._expand_poldim(values, len(self.polarizations), remove_numbers(soltab), True)
        elif 'pol' not in self.axes_current and 'pol' in self.axes_final:
            values = self._expand_poldim(values, len(self.polarizations), remove_numbers(soltab), False)
            self.axes_current.insert(0, 'pol')
        elif 'pol' in self.axes_current and 'pol' not in self.axes_final:
            self.phases = self._expand_poldim(self.phases, st.getAxisLen('pol'), remove_numbers(soltab), False)
            self.axes_final.insert(0, 'pol')
        elif 'pol' not in self.axes_current and 'pol' not in self.axes_final and len(
                self.polarizations) > 0:
            if len(self.phases.shape) != 5:
                self.phases = self._expand_poldim(self.phases, len(self.polarizations), remove_numbers(soltab), False)
                if 'pol' not in self.axes_final:
                    self.axes_final.insert(0, 'pol')
            values = self._expand_poldim(values, len(self.polarizations), remove_numbers(soltab), False)
            self.axes_final.insert(0, 'pol')

        # time interpolation
        if self.time_concat:
            values = self.concat(values, st.getType(), time_axes, 'time')
        else:
            values = self._interp_along_axis(values, time_axes, self.ax_time,
                                             self.axes_current.index('time'))

        # freq interpolation
        if self.freq_concat:
            values = self.concat(values, st.getType(), freq_axes, 'freq')
        elif remove_numbers(st.getType()) != 'tec' and remove_numbers(st.getType()) != 'error' and remove_numbers(st.getType()) != 'delay':
            values = self._interp_along_axis(values, freq_axes, self.ax_freq,
                                             self.axes_current.index('freq'))

        return values

    def _sort_soltabs(self, soltabs):
        """
        Sort solution tables.
        This is important to run the steps and add directions according to our algorithm.

        :param soltabs: solutions tables

        :return: sorted phase, tec, amplitude, rotation, error tables
        """

        soltabs = set(soltabs)
        if self.convert_tec and self.convert_delay:
            tp_phasetec = [li for li in soltabs if 'tec' in li or 'phase' in li or 'delay' in li]
            tp_amplitude = [li for li in soltabs if 'amplitude' in li]
            tp_rotation = [li for li in soltabs if 'rotation' in li]
            tp_error = [li for li in soltabs if 'error' in li]
            return [sorted(tp_amplitude, key=lambda x: float(x[-3:])),
                    sorted(tp_rotation, key=lambda x: float(x[-3:])),
                    sorted(sorted(tp_phasetec), key=lambda x: (x != 'phase000', float(x[-3:]))),
                    sorted(tp_error, key=lambda x: float(x[-3:]))]
        elif self.convert_tec: # Currently not used, but in case we want to convert only tec and not delay, we can use this order
            tp_phasetec = [li for li in soltabs if 'tec' in li or 'phase' in li]
            tp_delay = [li for li in soltabs if 'delay' in li]
            tp_amplitude = [li for li in soltabs if 'amplitude' in li]
            tp_rotation = [li for li in soltabs if 'rotation' in li]
            tp_error = [li for li in soltabs if 'error' in li]
            return [sorted(tp_amplitude, key=lambda x: float(x[-3:])),
                    sorted(tp_rotation, key=lambda x: float(x[-3:])),
                    sorted(sorted(tp_phasetec), key=lambda x: (x != 'phase000', float(x[-3:]))),
                    sorted(tp_delay, key=lambda x: float(x[-3:])),
                    sorted(tp_error, key=lambda x: float(x[-3:]))]
        elif self.convert_delay: # Currently not used, but in case we want to convert only tec and not delay, we can use this order
            tp_phasetec = [li for li in soltabs if 'delay' in li or 'phase' in li]
            tp_tec = [li for li in soltabs if 'tec' in li]
            tp_amplitude = [li for li in soltabs if 'amplitude' in li]
            tp_rotation = [li for li in soltabs if 'rotation' in li]
            tp_error = [li for li in soltabs if 'error' in li]
            return [sorted(tp_amplitude, key=lambda x: float(x[-3:])),
                    sorted(tp_rotation, key=lambda x: float(x[-3:])),
                    sorted(sorted(tp_phasetec), key=lambda x: (x != 'phase000', float(x[-3:]))),
                    sorted(tp_tec, key=lambda x: float(x[-3:])),
                    sorted(tp_error, key=lambda x: float(x[-3:]))]
        else:
            tp_phase = [li for li in soltabs if 'phase' in li]
            tp_tec = [li for li in soltabs if 'tec' in li]
            tp_delay = [li for li in soltabs if 'delay' in li]
            tp_amplitude = [li for li in soltabs if 'amplitude' in li]
            tp_rotation = [li for li in soltabs if 'rotation' in li]
            tp_error = [li for li in soltabs if 'error' in li]
            return [sorted(tp_phase, key=lambda x: float(x[-3:])),
                    sorted(tp_tec, key=lambda x: float(x[-3:])),
                    sorted(tp_delay, key=lambda x: float(x[-3:])),
                    sorted(tp_amplitude, key=lambda x: float(x[-3:])),
                    sorted(tp_rotation, key=lambda x: float(x[-3:])),
                    sorted(tp_error, key=lambda x: float(x[-3:]))]

    def get_allkeys(self):
        """
        Get all solution sets, solutions tables, and ax names in lists.
        This returns an order that is optimized for this code.
        """

        self.all_soltabs, self.all_solsets, self.all_axes, self.ant = [], [], [], []

        for h5_name in self.h5_tables:
            h5 = h5parm(h5_name)
            for solset in h5.getSolsetNames():
                self.all_solsets += [solset]
                ss = h5.getSolset(solset)
                for n, soltab in enumerate(ss.getSoltabNames()):
                    self.all_soltabs += [soltab]
                    st = ss.getSoltab(soltab)
                    self.all_axes += ['/'.join([solset, soltab, an]) for an in st.getAxesNames()]
                    if n == 0:
                        self.ant = st.getAxisValues('ant')  # check if same for all h5
                    elif list(self.ant) != list(st.getAxisValues('ant')):
                        sys.exit('ERROR: antennas not the same.')
            h5.close()
        self.all_soltabs = self._sort_soltabs(self.all_soltabs)
        self.all_solsets = set(self.all_solsets)
        self.all_axes = set(self.all_axes)
        return self

    def _make_template_values(self, soltab):
        """
        Make template numpy array to fill up during merging.

        :param soltab: solution table name
        :param st: solution table itself
        """

        num_dir = max(len(self.directions), 1)

        if 'amplitude' in soltab and len(self.polarizations) > 0:
            self.amplitudes = ones(
                (max(len(self.polarizations), 1), num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))
            if len(self.polarizations) == 4:
                self.amplitudes[1, ...] = 0.
                self.amplitudes[2, ...] = 0.
        else:
            self.amplitudes = ones((num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))

        if 'phase' in soltab and len(self.polarizations) > 0:
            self.phases = zeros(
                (max(len(self.polarizations), 1), num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))
        elif 'rotation' in soltab:
            self.phases = zeros((num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))
        else:
            self.phases = zeros((num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))

        if 'tec' in soltab and not self.convert_tec and len(self.polarizations) > 0:
            self.tec = zeros(
                (max(len(self.polarizations), 1), num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))
        elif 'tec' in soltab and not self.convert_tec:
            self.tec = zeros((num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))

        if 'delay' in soltab and not self.convert_delay and len(self.polarizations) > 0:
            self.delay = zeros(
                (max(len(self.polarizations), 1), num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))
        elif 'delay' in soltab and not self.convert_delay:
            self.delay = zeros((num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))

        if 'error' in soltab and len(self.polarizations) > 0:
            self.error = zeros(
                (max(len(self.polarizations), 1), num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))
        elif 'error' in soltab:
            self.error = zeros((num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))

        if self.doublefulljones:
            self.fullgains = ones((4, num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time)))

        self.n = len(self.directions)  # direction number reset

        return self

    def tecphase_conver(self, tec, freqs):
        """
        convert tec to phase --> See Equation 1 from Sweijen et al. 2022

        :param tec: TEC
        :param freqs: frequencies

        :return: tec phase converted values
        """

        self.has_converted_tec = True

        return -8.44797245e9 * tec / freqs

    def delay_conver(self, delay, freqs):
        """
        convert delay to phase

        :param delay: delay
        :param freqs: frequencies

        :return: phase values
        """

        self.has_converted_delay = True

        return 2 * pi * delay * freqs

    @staticmethod
    def _interp_along_axis(x, interp_from, interp_to, axis, fill_value='extrapolate'):
        """
        Interpolate along axis.

        :param x: frequency or time axis. Must be equal to the length of interp_from.
        :param interp_from: interpolate from this axis.
        :param interp_to: interpolate to this axis
        :param axis: interpolation axis

        :return: the interpolated result
        """

        # axis with length 1
        if len(interp_from) == 1:
            new_vals = x
            for _ in range(len(interp_to) - 1):
                new_vals = append(new_vals, x, axis=axis)
        else:
            if x.shape[axis] != interp_from.shape[0]:
                sys.exit(f"ERROR: {x.shape[axis]}!={interp_from.shape[0]} during interpolation.\n"
                         f"Issue related to axes shape mismatch between different h5 input.\n"
                         f"This can be fixed, with submods/h5_helpers/reset_h5parm_structure.py/fix_h5")
            interp_vals = interp1d(interp_from, x, axis=axis, kind='nearest', fill_value=fill_value, bounds_error=False)
            new_vals = interp_vals(interp_to)
        return new_vals

    def get_model_h5(self, solset, soltab):
        """
        Get model (clean) h5 table.

        :param solset: solution set name (sol000)
        :param soltab: solution table name
        """

        if '000' in soltab:

            # make template
            for h5_name in self.h5_tables:

                h5_to_merge = h5parm(h5_name)

                if solset not in h5_to_merge.getSolsetNames():
                    h5_to_merge.close()
                    sys.exit('ERROR ' + solset + ' does not exist in ' + h5_name)
                else:
                    ss = h5_to_merge.getSolset(solset)
                if soltab not in ss.getSoltabNames():
                    h5_to_merge.close()
                    continue  # use other h5 table with soltab
                else:
                    st = ss.getSoltab(soltab)


                if 'tec' in soltab and self.convert_tec:
                    for st_group in self.all_soltabs:
                        if soltab in st_group and 'phase000' not in st_group and soltab == st_group[0]:
                            self._make_template_values(soltab)
                            self.axes_final = [an for an in self.solaxnames if an in st.getAxesNames()]
                            if len(self.polarizations) > 1 and 'pol' not in st.getAxesNames():
                                self.axes_final = ['pol'] + self.axes_final
                elif 'delay' in soltab and self.convert_delay:
                    for st_group in self.all_soltabs:
                        if soltab in st_group and 'phase000' not in st_group and soltab == st_group[0]:
                            self._make_template_values(soltab)
                            self.axes_final = [an for an in self.solaxnames if an in st.getAxesNames()]
                            if len(self.polarizations) > 1 and 'pol' not in st.getAxesNames():
                                self.axes_final = ['pol'] + self.axes_final
                elif not self.convert_tec or (self.convert_tec and 'tec' not in soltab):
                    self._make_template_values(soltab)
                    self.axes_final = [an for an in self.solaxnames if an in st.getAxesNames()]
                    if len(self.polarizations) > 1 and 'pol' not in st.getAxesNames():
                        self.axes_final.insert(0, 'pol')

                # add dir if missing
                if 'dir' not in self.axes_final:
                    if 'pol' in self.axes_final:
                        self.axes_final.insert(1, 'dir')
                    else:
                        self.axes_final.insert(0, 'dir')

                h5_to_merge.close()
                break

        return self

    @staticmethod
    def get_number_of_directions(st):
        """
        Get number of directions in solution table

        :param st: solution table

        :return: number of directions
        """

        if 'dir' in st.getAxesNames():
            dir_index = st.getAxesNames().index('dir')
            return st.getValues()[0].shape[dir_index]
        else:
            return 1

    def add_direction(self, source):
        """
        Add direction to dictionary

        :param source: source direction
        """

        self.directions.update(source)
        self.directions = OrderedDict(sorted(self.directions.items()))

        return self

    @staticmethod
    def remove_invalid_values(soltab, values, axlist):
        """
        Correct invalid values in tables (infinite, nan).

        Only finite values allowed.

        :param soltab: solution table name
        :param values: numpy array values
        :param axlist: list with axes

        :return: new values
        """

        if 'phase' in soltab or 'tec' in soltab or 'delay' in soltab or 'error' in soltab:
            values[~isfinite(values)] = 0.
        elif 'amplitude' in soltab:
            if 'pol' in axlist:
                if axlist.index('pol') == 0:
                    values[(~isfinite(values))] = 0.
                    values[0, ...][(~isfinite(values[0, ...])) | (values[0, ...] == 0.)] = 1.
                    values[-1, ...][(~isfinite(values[-1, ...])) | (values[-1, ...] == 0.)] = 1.
                elif axlist.index('pol') - len(axlist) == -1:
                    values[(~isfinite(values))] = 0.
                    values[..., 0][(~isfinite(values[..., 0])) | (values[..., 0] == 0.)] = 1.
                    values[..., -1][(~isfinite(values[..., -1])) | (values[..., -1] == 0.)] = 1.
                else:
                    sys.exit('ERROR: polarization found at unexpected axis ' + str(axlist))
            else:
                values[(~isfinite(values)) | (values == 0.)] = 1.

        return values

    @staticmethod
    def _expand_poldim(values, dim_pol, type, haspol):
        """
        Add extra polarization dimensions

        :param values: values which need to get a polarization
        :param dim_pol: number of dimensions
        :param type: phase or amplitude
        :param haspol: has polarization in input values

        :return: input values with extra polarization axis
        """

        if dim_pol == 3 or dim_pol > 4:
            sys.exit('ERROR: Invalid number of polarizations.'
                     '\nOnly 1, 2, or 4 are allowed. '
                     'This corresponds to XX, (XY, YX,) YY or RR, (RL, LR,) LL.')

        if dim_pol == 4:
            print("Convert matrix to fulljones for merge")

        if values.ndim < 5 and not haspol:
            if type == 'amplitude':
                values_new = ones((dim_pol,) + values.shape)
                if dim_pol == 4:
                    values_new[1, ...] = 0
                    values_new[2, ...] = 0
            elif type in ['phase', 'error', 'tec', 'delay']:
                values_new = zeros((dim_pol,) + values.shape)
            else:
                sys.exit('ERROR: Only type in [amplitude, phase] allowed [%s requested].' % str(type))
            for i in range(dim_pol):
                if dim_pol == 4:
                    if i in [0, 3]:
                        values_new[i, ...] = values
                else:
                    values_new[i, ...] = values

        elif values.shape[0] in [1, 2] and dim_pol in [2, 4] and haspol:
            if type == 'amplitude':
                values_new = ones((dim_pol,) + values.shape[1:])
                if dim_pol == 4:
                    values_new[1, ...] = 0
                    values_new[2, ...] = 0
            elif type in ['phase', 'error', 'tec', 'delay']:
                values_new = zeros((dim_pol,) + values.shape[1:])
            else:
                sys.exit('ERROR: Only type in [amplitude, phase] allowed [%s requested].' % str(type))
            values_new[0, ...] = values[0, ...]
            if values.shape[0] == 2:
                values_new[-1, ...] = values[1, ...]
            elif values.shape[0] == 1:
                values_new[-1, ...] = values[0, ...]
        else:
            print('WARNING: No pol ax dimension changed.')
            return values

        return values_new

    def merge_tables(self, solset=None, soltab=None, min_distance=0.):
        """
        Merge solution files

        :param solset: solution set name
        :param soltab: solution table name
        """

        # loop over all tables
        for h5num, h5_name in enumerate(self.h5_tables):

            h5 = h5parm(h5_name)
            if solset not in h5.getSolsetNames():
                h5.close()
                continue

            ss = h5.getSolset(solset)

            if soltab not in ss.getSoltabNames():
                h5.close()
                continue

            st = ss.getSoltab(soltab)

            print('Solution table from {table}'.format(table=h5_name.split('/')[-1]))
            num_dirs = self.get_number_of_directions(st)  # number of directions
            print('This table has {dircount} direction(s)'.format(dircount=num_dirs))

            # get values from h5 file
            table_values = self._unpack_h5(st, solset, soltab)

            for dir_idx in range(num_dirs):  # loop over all directions in h5

                if self.filtered_dir != None:
                    if len(self.filtered_dir) > 0 and dir_idx not in self.filtered_dir:
                        continue

                # different axes if pol in output
                if 'pol' in self.axes_final:
                    values = table_values[:, dir_idx, ...]
                else:
                    values = table_values[dir_idx, ...]

                # get source coordinates
                dirs = ss.getSou()
                if 'dir' in list(dirs.keys())[0].lower() and list(dirs.keys())[0][-1].isnumeric():
                    dirs = OrderedDict(sorted(dirs.items()))
                elif len(dirs) > 1 and (
                        sys.version_info.major == 2 or (sys.version_info.major == 3 and sys.version_info.minor < 6)):
                    print(
                        'WARNING: Order of source directions from h5 table might not be ordered. This is an old Python issue.'
                        '\nSuggest to switch to Python 3.6 or higher')

                # coordinate list
                source_coords = dirs[list(dirs.keys())[dir_idx]]

                if self.merge_all_in_one and self.n == 1:
                    idx = 0
                    print('Merging direction {:f},{:f} with previous direction'.format(*source_coords))
                    if abs(self.directions['Dir00'][0]) > 0 and abs(self.directions['Dir00'][1]) > 0:
                        self.add_direction({'Dir00': source_coords})  # 0.0 coordinate bug
                        print('Adding new direction {:f},{:f}'.format(*source_coords))
                elif any([array_equal(source_coords, list(sv)) for sv in self.directions.values()]):
                    # Direction already exists, add to the existing solutions.
                    print('Direction {:f},{:f} already exists. Adding to this direction.'.format(*source_coords))
                    # Matching on 5 decimals rounding
                    idx = list([[round(l[0], 5), round(l[1], 5)] for l in self.directions.values()]). \
                        index([round(source_coords[0], 5), round(source_coords[1], 5)])
                elif any([coordinate_distance(source_coords, list(sv)) <= min_distance for sv in
                          self.directions.values()]):
                    # Direction closer than minimal allowed distance.
                    md = 999
                    for i, d in enumerate(self.directions.values()):
                        if coordinate_distance(source_coords, list(d)) < md:
                            md = coordinate_distance(source_coords, list(d))
                            idx = i
                    print('Direction {:f},{:f}'.format(*source_coords) + ' is closer than minimal distance of '
                          + str(min_distance) + ' to ' + str(list(self.directions.values())[idx])
                          .replace('[', '').replace(']', '').replace('  ', ','))

                else:  # new direction
                    if abs(source_coords[0]) > 0 and abs(source_coords[1]) > 0:
                        print('Adding new direction {:f},{:f}'.format(*source_coords))
                    idx = self.n
                    self.add_direction({'Dir{:02d}'.format(self.n): source_coords})
                    if not self.merge_all_in_one:
                        self.n += 1
                    if self.n > 1:  # for self.n==1 --> dont have to do anything
                        if (st.getType() in ['tec', 'phase', 'rotation'] and self.convert_tec) \
                                or (st.getType() in ['phase', 'rotation'] and not self.convert_tec and not self.convert_delay) \
                                or (st.getType() == 'delay' and self.convert_delay):
                            shape = list(self.phases.shape)
                            dir_index = self.phases.ndim - 4
                            if dir_index < 0:
                                sys.exit('ERROR: Missing dir axes.')
                            if self.n > shape[dir_index]:
                                shape[dir_index] = 1
                                self.phases = append(self.phases, zeros(shape),
                                                     axis=dir_index)  # add clean phase to merge with
                        elif st.getType() == 'amplitude':
                            shape = list(self.amplitudes.shape)
                            dir_index = self.amplitudes.ndim - 4
                            if dir_index < 0:
                                sys.exit('ERROR: Missing dir axes.')
                            if self.n > shape[dir_index]:
                                shape[dir_index] = 1
                                self.amplitudes = append(self.amplitudes, ones(shape),
                                                         axis=dir_index)  # add clean gain to merge with
                        elif st.getType() == 'tec' and not self.convert_tec:
                            shape = list(self.tec.shape)
                            dir_index = self.tec.ndim - 4
                            if dir_index < 0:
                                sys.exit('ERROR: Missing dir axes.')
                            if self.n > shape[dir_index]:
                                shape[dir_index] = 1
                                self.tec = append(self.tec, zeros(shape),
                                                  axis=dir_index)  # add clean phase to merge with
                        elif st.getType() == 'delay' and not self.convert_delay:
                            shape = list(self.delay.shape)
                            dir_index = self.delay.ndim - 4
                            if dir_index < 0:
                                sys.exit('ERROR: Missing dir axes.')
                            if self.n > shape[dir_index]:
                                shape[dir_index] = 1
                                self.delay = append(self.delay, zeros(shape),
                                                     axis=dir_index)  # add clean delay to merge with
                        elif st.getType() == 'error':
                            dir_index = self.error.ndim - 4
                            if dir_index < 0:
                                sys.exit('ERROR: Missing dir axes.')
                            if self.n > shape[dir_index]:
                                shape[dir_index] = 1
                                self.error = append(self.error, zeros(shape),
                                                    axis=dir_index)  # add clean phase to merge with
                        else:
                            sys.exit(f'ERROR: Unknown solution type combinations --- {st.getType()} --- convert_tec: {self.convert_tec} --- convert_delay: {self.convert_delay}')

                # Add the solution table axis --> tec, phase, rotation, amplitude, or error
                if (st.getType() == 'tec' and self.convert_tec) or (st.getType() == 'delay' and self.convert_delay) or st.getType() == 'phase' or st.getType() == 'rotation':

                    # add values
                    if self.fulljones and not self.doublefulljones:
                        # Phases add, so each table's contribution to the off-diagonal terms
                        # follows from its place in h5_tables relative to the fulljones table B,
                        # also for tec/delay tables, which are merged in a later merge_tables call
                        # than phase000.
                        if 'pol' in st.getAxesNames() and st.getAxisLen('pol') == 4:
                            self.phases[1, idx, ...] += values[1, ...]  # Bxy
                            self.phases[2, idx, ...] += values[2, ...]  # Byx
                        elif self.fulljones_h5num is None or h5num <= self.fulljones_h5num:
                            self.phases[1, idx, ...] += values[0, ...]  # Axx * Bxy
                            self.phases[2, idx, ...] += values[-1, ...]  # Ayy * Byx
                            print(diagfull_math)
                        else:
                            self.phases[1, idx, ...] += values[-1, ...]  # Bxy * Cyy
                            self.phases[2, idx, ...] += values[0, ...]  # Byx * Cxx
                            print(fulldiag_math)

                        self.phases[0, idx, ...] += values[0, ...]  # Axx * Bxx
                        self.phases[-1, idx, ...] += values[-1, ...]  # Ayy * Byy

                    elif not self.doublefulljones:
                        if 'pol' in self.axes_current:
                            self.phases[:, idx, ...] += values[:, ...]
                        else:
                            self.phases[idx, ...] += values[...]
                        print(diagdiag_math)

                    elif self.doublefulljones:  # save table for in later double fulljones merge
                        self.fulljones_phases.update({h5_name: values})

                    else:
                        sys.exit("ERROR: Broken code. Should not be here.")

                elif st.getType() == 'tec' and not self.convert_tec:

                    # add values
                    if len(self.polarizations) > 0:
                        # average tec
                        self.tec[:, idx, ...] += values[:, ...] / max(self.tecnum, 1)
                    else:
                        # average tec
                        self.tec[idx, ...] += values[...] / max(self.tecnum, 1)

                elif st.getType() == 'delay' and not self.convert_delay:

                    # add values
                    if len(self.polarizations) > 0:
                        # average delay
                        self.delay[:, idx, ...] += values[:, ...]
                    else:
                        # average delay
                        self.delay[idx, ...] += values[...]

                elif st.getType() == 'error':

                    # add values
                    if len(self.polarizations) > 0:
                        # average error
                        self.error[:, idx, ...] += values[:, ...] / max(self.errornum, 1)
                    else:
                        # average error
                        self.error[idx, ...] += values[...] / max(self.errornum, 1)


                elif st.getType() == 'amplitude':

                    # add values
                    if self.fulljones and not self.doublefulljones:

                        # the position relative to the fulljones table decides the off-diagonal
                        # terms (per table, not per direction: every direction of a table passes here)
                        if 'pol' in st.getAxesNames() and st.getAxisLen('pol') == 4:
                            self.amplitudes[1, idx, ...] = self.amplitudes[0, idx, ...] * values[
                                1, ...]  # Axx * Bxy
                            self.amplitudes[2, idx, ...] = self.amplitudes[-1, idx, ...] * values[
                                2, ...]  # Ayy * Byx
                            print(diagfull_math)

                        elif self.fulljones_h5num is not None and h5num > self.fulljones_h5num:
                            self.amplitudes[1, idx, ...] *= values[-1, ...]  # Axy * Byy
                            self.amplitudes[2, idx, ...] *= values[0, ...]  # Ayx * Bxx
                            print(fulldiag_math)

                        self.amplitudes[0, idx, ...] *= values[0, ...]  # Axx * Bxx
                        self.amplitudes[-1, idx, ...] *= values[-1, ...]  # Ayy * Byy

                    elif not self.doublefulljones:
                        if 'pol' in self.axes_current:
                            self.amplitudes[:, idx, ...] *= values[:, ...]
                        else:
                            self.amplitudes[idx, ...] *= values[...]
                        print(diagdiag_math)

                    elif self.doublefulljones:  # save table for doublefulljones merge
                        self.fulljones_amplitudes.update({h5_name: values})

                    else:
                        sys.exit("ERROR: Broken code. Should not be here.")

            h5.close()

        return self

    def matrix_multiplication(self):
        """
        Matrix multiplication for double fulljones matrices
        """

        def reshape_dir(arr):
            """
            Reshape with dir in it
            """
            shape = list(arr.shape)
            shape.insert(1, 1)
            return arr.reshape(shape)

        print(doublefulljones_math)

        tables = []
        for h5, t in self.fulljones_phases.items():
            if h5 in self.fulljones_amplitudes.keys():
                tables.append(self.fulljones_amplitudes[h5].astype(complex128) * exp(t * 1j))
            else:
                out = exp(t * 1j)
                out[1] = 0.
                out[2] = 0.
                tables.append(out)

        pol_ax = self.axes_final.index('pol')
        output_table = self.amplitudes.astype(complex128) * exp(self.phases * 1j)
        print("Calculating...")

        # Set template matrix
        Axx = take(output_table, indices=[0], axis=pol_ax)
        Axy = zeros(Axx.shape).astype(complex128)
        Ayx = zeros(Axx.shape).astype(complex128)
        Ayy = take(output_table, indices=[3], axis=pol_ax)

        # Looping over tables to construct output
        for n, input_table in enumerate(tables):
            Bxx = reshape_dir(take(input_table, indices=[0], axis=pol_ax))
            Bxy = reshape_dir(take(input_table, indices=[1], axis=pol_ax))
            Byx = reshape_dir(take(input_table, indices=[2], axis=pol_ax))
            Byy = reshape_dir(take(input_table, indices=[3], axis=pol_ax))

            # Necessary to make sure Axx, .. Ayy are not overwritten during calculations
            nAxx = Axx * Bxx + Axy * Byx
            nAxy = Axy * Byy + Axx * Bxy
            nAyx = Ayx * Bxx + Ayy * Byx
            nAyy = Ayy * Byy + Ayx * Bxy

            # Set final new values
            Axx = nAxx.copy()
            Axy = nAxy.copy()
            Ayx = nAyx.copy()
            Ayy = nAyy.copy()

        print('Done\n')

        # Construct final output matrix
        if pol_ax == 0:
            output_table[0, ...] = Axx
            output_table[1, ...] = Axy
            output_table[2, ...] = Ayx
            output_table[3, ...] = Ayy
        else:
            sys.exit('ERROR: double fulljones merge error --> polarization axis is not 0')

        # Convert output matrix to phases and amplitudes
        self.phases = angle(output_table)
        self.amplitudes = abs(output_table)

        return self

    def _DP3_order(self, soltab):
        """
        Reorder the axes in the same way as DP3 output because that is needed for other LOFAR software

        :param soltab: Solution table

        :return: New DP3 axes
        """

        if 'pol' in self.axes_final and len(self.axes_final) == 5:
            DP3_axes = ['time', 'freq', 'ant', 'dir', 'pol']
        elif 'pol' not in self.axes_final and len(self.axes_final) == 4:
            DP3_axes = ['time', 'ant', 'dir', 'freq']
            if self.phases.ndim == 5:
                self.phases = self.phases[0]
        else:
            DP3_axes = []

        if 'phase' in soltab or ('tec' in soltab and self.convert_tec) or ('delay' in soltab and self.convert_delay):
            self.phases = reorderAxes(self.phases, self.axes_final, DP3_axes)
        elif 'amplitude' in soltab:
            self.amplitudes = reorderAxes(self.amplitudes, self.axes_final, DP3_axes)
        elif 'tec' in soltab and not self.convert_tec:
            self.tec = reorderAxes(self.tec, self.axes_final, DP3_axes)
        elif 'delay' in soltab and not self.convert_delay:
            self.delay = reorderAxes(self.delay, self.axes_final, DP3_axes)
        elif 'error' in soltab:
            self.error = reorderAxes(self.error, self.axes_final, DP3_axes)

        return DP3_axes

    def reorder_directions(self):
        """
        This method will be called when the user is using Python 2, as there was a bug in the direction that can be resolved
        with this extra step.
        """

        H = tables.open_file(self.h5name_out, 'r+')
        for solset in H.root._v_groups.keys():
            ss = H.root._f_get_child(solset)
            # Not needed if only 1 source
            if len(ss.source[:]) == 1:
                H.close()
                return self
            # Problem when source table is empty
            elif len(ss.source[:]) == 0:
                H.close()
                sys.exit('ERROR: No sources in output table ' + '/'.join([solset, 'source']))
            # No reordering needed
            elif all(ss.source[:]['name'] == ss._f_get_child(list(ss._v_groups.keys())[0]).dir[:]):
                H.close()
                return self
            # Reordering needed
            else:
                sources = array(sort(ss.source[:]), dtype=[('name', 'S128'), ('dir', '<f4', (2,))])
                overwrite_table(H, solset, 'source', sources)
                for soltab in ss._v_groups.keys():
                    st = ss._f_get_child(soltab)
                    st.dir._f_remove()
                    H.create_array(st, 'dir', array(sources['name'], dtype='|S5'))
        H.close()
        return self

    def reduce_memory_source(self):
        """
        Store the data in 136 bytes per directions.
        Python 3 saves it automatically in more than that number (for yet some unknown reason).
        """

        T = tables.open_file(self.h5name_out, 'r+')
        for solset in T.root._v_groups.keys():
            ss = T.root._f_get_child(solset)
            if ss.source[:][0].nbytes > 140:
                overwrite_table(T, solset, 'source', ss.source[:])
        T.close()
        return self

    @staticmethod
    def keep_new_sources(current_sources, new_sources):
        """
        Remove sources from new_sources that are already in current_sources

        :param current_sources: current sources that need to be compared with new_sources
        :param new_sources: new sources to be add

        :return: New unique sources
        """

        current_sources_dir = [source[0].decode('UTF-8') for source in current_sources]
        current_sources_coor = [source[1] for source in current_sources]
        new_sources = [source for source in new_sources if source[0] not in current_sources_dir]
        del_index = []
        for coor in current_sources_coor:
            for n, source in enumerate(new_sources):
                if round(coor[0], 5) == round(source[1][0], 5) and round(coor[1], 5) == round(source[1][1], 5):
                    del_index.append(n)

        return [source for i, source in enumerate(new_sources) if i not in del_index]

    def create_new_dataset(self, solset, soltab):
        """
        Create a new dataset in the h5 table

        :param solset: solution set name
        :param soltab: solution table name
        """

        if len(self.directions.keys()) == 0:  # return if no directions
            return self

        self.h5_out = h5parm(self.h5name_out, readonly=False)
        if solset in self.h5_out.getSolsetNames():
            solsetout = self.h5_out.getSolset(solset)
        else:
            solsetout = self.h5_out.makeSolset(solset)

        new_sources = self.keep_new_sources(solsetout.obj.source[:], list(self.directions.items()))

        if len(new_sources) > 0:
            solsetout.obj.source.append(new_sources)

        axes_vals = {'dir': list(self.directions.keys()),
                     'ant': self.ant,
                     'freq': self.ax_freq,
                     'time': self.ax_time}

        DP3_axes = self._DP3_order(soltab)  # reorder the axis to DP3 style

        if 'pol' in self.axes_final:
            axes_vals.update({'pol': self.polarizations})
            self.axes_final = DP3_axes
        elif len(self.axes_final) == 4 and len(DP3_axes) > 0:
            self.axes_final = DP3_axes

        # right order vals
        axes_vals = [v[1] for v in sorted(axes_vals.items(), key=lambda pair: self.axes_final.index(pair[0]))]
        shape_axes_vals = tuple(len(s) for s in axes_vals)

        # make new solution table
        if 'phase' in soltab:
            if shape_axes_vals != self.phases.shape:
                self.phases = reorderAxes(self.phases, self.axes_current, self.axes_final)
            weights = ones(self.phases.shape)
            print('Value shape after --> {values}'.format(values=weights.shape))
            solsetout.makeSoltab('phase', axesNames=self.axes_final, axesVals=axes_vals, vals=self.phases,
                                 weights=weights)
        elif 'amplitude' in soltab:
            if shape_axes_vals != self.amplitudes.shape:
                self.amplitudes = reorderAxes(self.amplitudes, self.axes_current, self.axes_final)
            weights = ones(self.amplitudes.shape)
            print('Value shape after --> {values}'.format(values=weights.shape))
            solsetout.makeSoltab('amplitude', axesNames=self.axes_final, axesVals=axes_vals, vals=self.amplitudes,
                                 weights=weights)
        elif 'tec' in soltab and not self.convert_tec:
            if shape_axes_vals != self.tec.shape:
                self.tec = reorderAxes(self.tec, self.axes_current, self.axes_final)
            weights = ones(self.tec.shape)
            print('Value shape after --> {values}'.format(values=weights.shape))
            solsetout.makeSoltab('tec', axesNames=self.axes_final,
                                 axesVals=axes_vals,
                                 vals=self.tec, weights=weights)
        elif 'delay' in soltab and not self.convert_delay:
            if shape_axes_vals != self.delay.shape:
                self.delay = reorderAxes(self.delay, self.axes_current, self.axes_final)
            weights = ones(self.delay.shape)
            print('Value shape after --> {values}'.format(values=weights.shape))
            solsetout.makeSoltab('delay', axesNames=self.axes_final,
                                 axesVals=axes_vals,
                                 vals=self.delay, weights=weights)
        elif 'error' in soltab:
            if shape_axes_vals != self.error.shape:
                self.error = reorderAxes(self.error, self.axes_current, self.axes_final)
            weights = ones(self.error.shape)
            print('Value shape after --> {values}'.format(values=weights.shape))
            solsetout.makeSoltab('error', axesNames=self.axes_final,
                                 axesVals=axes_vals,
                                 vals=self.error, weights=weights)

        print('DONE: {solset}/{soltab}'.format(solset=solset, soltab=soltab))

        self.h5_out.close()

        return self

    def change_pol(self, single=False, nopol=False):
        """
        Change polarization dimension
        (Standard output is poldim=1)

        :param single: if True --> leave a single pole such that values have shape=(..., 1), if False --> remove pol-axis entirely
        :param nopol: if True --> no polarization in output
        """

        T = tables.open_file(self.h5name_out, 'r+')

        # DP3 axes order
        if self.poldim == 5 or single:
            output_axes = ['time', 'freq', 'ant', 'dir', 'pol']
        else:
            output_axes = ['time', 'ant', 'dir', 'freq']

        for solset in T.root._v_groups.keys():
            ss = T.root._f_get_child(solset)
            for soltab in ss._v_groups.keys():
                st = ss._f_get_child(soltab)

                if self.poldim == 0:
                    print('No polarization in ' + solset + '/' + soltab)
                    if nopol:
                        continue
                    elif single:
                        T.create_array(st, 'pol', array([b'I'], dtype='|S2'))

                elif self.poldim == 1:
                    st.pol._f_remove()
                    T.create_array(st, 'pol', array([b'I'], dtype='|S2'))
                elif self.poldim > 1 and (single or nopol):
                    for axes in ['val', 'weight']:
                        if not all(st._f_get_child(axes)[..., 0] == \
                                   st._f_get_child(axes)[..., -1]):
                            sys.exit('WARNING: ' + '/'.join([soltab, axes]) +
                                     ' does not have the same values for XX and YY polarization.'
                                     '\nERROR: No polarization reduction will be done.'
                                     '\nERROR: Do not use --no_pol or --single_pol.')

                for axes in ['val', 'weight']:
                    if self.poldim > 0 and single:
                        newval = st._f_get_child(axes)[:, :, :, :, 0:1]
                        st.pol._f_remove()
                        T.create_array(st, 'pol', array([b'I'], dtype='|S2'))
                    elif nopol and self.poldim > 0:
                        newval = st._f_get_child(axes)[:, :, :, :, 0]
                        try:
                            st.pol._f_remove()
                        except:
                            pass
                    elif self.poldim == 0 and single:
                        newval = expand_dims(st._f_get_child(axes)[:], len(st._f_get_child(axes).shape))
                        try:
                            st.pol._f_remove()
                        except:
                            pass
                        T.create_array(st, 'pol', array([b'I'], dtype='|S2'))
                    else:
                        continue

                    valtype = str(st._f_get_child(axes).dtype)
                    if '16' in valtype:
                        atomtype = tables.Float16Atom()
                    elif '32' in valtype:
                        atomtype = tables.Float32Atom()
                    elif '64' in valtype:
                        atomtype = tables.Float64Atom()
                    else:
                        atomtype = tables.Float64Atom()

                    old_axes = [ax for ax in st._f_get_child(axes).attrs['AXES'].decode('utf8').split(',') + ['pol']
                                if ax in output_axes]
                    idx = [old_axes.index(ax) for ax in output_axes]
                    newval = transpose(newval, idx)
                    st._f_get_child(axes)._f_remove()
                    T.create_array(st, axes, newval.astype(valtype), atom=atomtype)
                    if sys.version_info.major > 2:
                        st._f_get_child(axes).attrs['AXES'] = bytes(','.join(output_axes), 'utf-8')
                    else:
                        st._f_get_child(axes).attrs['AXES'] = bytes(','.join(output_axes))

                print('Value shape after changing poldim --> ' + str(st._f_get_child('val')[:].shape))
                print('Polarization --> ' + str(st.pol[:]))

        T.close()

        return self

    def add_h5_antennas(self):
        """
        Add antennas to output table from H5 list.
        """

        print('Add antenna table from ' + self.h5_tables[0])
        T = tables.open_file(self.h5_tables[0])
        antennas = T.root.sol000.antenna[:]
        T.close()
        H = tables.open_file(self.h5name_out, 'r+')
        for solset in H.root._v_groups.keys():
            overwrite_table(H, solset, 'antenna', antennas)
        H.close()

        return self

    def add_ms_antennas(self, keep_h5_interstations=None):
        """
        Add antennas from MS.

        :param keep_h5_interstations: keep h5 international stations
        """

        print('Add antenna table from ' + self.ms[0])
        if len(self.ms) == 0:
            sys.exit("ERROR: Measurement set needed to add antennas. Use --ms.")

        with ct.table(self.ms[0] + "::ANTENNA", ack=False) as t:
            try:
                ms_antlist = [n.decode('utf8') for n in t.getcol('NAME')]
            except AttributeError:
                ms_antlist = t.getcol('NAME')
            ms_antpos = t.getcol('POSITION')
            ms_antennas = array([list(zip(*(ms_antlist, ms_antpos)))], dtype=[('name', 'S16'), ('position', '<f4', (3,))])

        with tables.open_file(self.h5name_out, 'r+') as H:

            for solset in H.root._v_groups.keys():
                ss = H.root._f_get_child(solset)

                with tables.open_file(self.h5_tables[0]) as F:
                    h5_antennas = F.root._f_get_child(solset).antenna[:]

                for soltab in ss._v_groups.keys():
                    st = ss._f_get_child(soltab)
                    AXES = st.val.attrs['AXES']
                    attrsaxes = AXES.decode('utf8').split(',')
                    antenna_index = attrsaxes.index('ant')

                    if 'pol' in attrsaxes:
                        pol_index = attrsaxes.index('pol')
                    else:
                        pol_index = None

                    h5_antlist = [v.decode('utf8') for v in list(st.ant[:])]

                    if keep_h5_interstations:  # keep international stations if these are not in MS
                        new_antlist = [station for station in ms_antlist if 'CS' in station] + \
                                      [station for station in h5_antlist if 'ST' not in station]
                        all_antennas = [a for a in unique(append(ms_antennas, h5_antennas), axis=0) if a[0] != 'ST001']
                        antennas_new = [all_antennas[[a[0].decode('utf8') for a in all_antennas].index(na)] for na in
                                        new_antlist]  # sorting
                    else:
                        new_antlist = ms_antlist
                        antennas_new = ms_antennas

                    st.ant._f_remove()
                    overwrite_table(H, solset, 'antenna', antennas_new)
                    H.create_array(st, 'ant', array(list(new_antlist), dtype='|S16'))

                    try:
                        superstation_index = h5_antlist.index('ST001')
                        superstation = True
                    except ValueError:
                        superstation = False
                        print('No super station (ST001) in antennas.')

                    for axes in ['val', 'weight']:
                        assert axes in list(
                            st._v_children.keys()), axes + ' not in .root.' + solset + '.' + soltab + ' (not in axes)'
                        h5_values = st._f_get_child(axes)[:]
                        shape = list(h5_values.shape)
                        shape[antenna_index] = len(new_antlist)
                        ms_values = zeros(shape)

                        for idx, antenna in enumerate(new_antlist):
                            if antenna in h5_antlist:
                                idx_h5 = h5_antlist.index(antenna)
                                ms_values[get_slices(ms_values, idx, antenna_index)] += h5_values[get_slices(h5_values, idx_h5, antenna_index)]
                            elif 'CS' in antenna and superstation:  # core stations
                                ms_values[get_slices(ms_values, idx, antenna_index)] += h5_values[get_slices(h5_values, superstation_index, antenna_index)]
                            elif antenna not in h5_antlist and ('amplitude' in soltab or axes == 'weight'):
                                if axes == 'val':
                                    print('Add ' + antenna + ' to output H5 from MS')
                                ms_values[get_slices(ms_values, idx, antenna_index)] = 1
                                if pol_index is not None and axes != 'weight' and shape[pol_index]==4:
                                    ms_values[get_double_slice(ms_values, [idx, 1], [antenna_index, pol_index])] = 0
                                    ms_values[get_double_slice(ms_values, [idx, 2], [antenna_index, pol_index])] = 0

                        valtype = str(st._f_get_child(axes).dtype)
                        if '16' in valtype:
                            atomtype = tables.Float16Atom()
                        elif '32' in valtype:
                            atomtype = tables.Float32Atom()
                        elif '64' in valtype:
                            atomtype = tables.Float64Atom()
                        else:
                            atomtype = tables.Float64Atom()

                        st._f_get_child(axes)._f_remove()
                        H.create_array(st, axes, ms_values.astype(valtype), atom=atomtype)
                        st._f_get_child(axes).attrs['AXES'] = AXES
                    print('Value shape after --> ' + str(st.val.shape))

        return self

    def add_template(self):
        """
        Make template for phase000 and/or amplitude000 if missing.
        """

        with tables.open_file(self.h5name_out, 'r+') as H:
            soltabs = list(H.root.sol000._v_groups.keys())
            if 'amplitude000' not in soltabs:
                if 'phase000' in soltabs:
                    self.amplitudes = ones(H.root.sol000.phase000.val.shape)
                    if len(self.polarizations) == 4:
                        self.amplitudes[..., 1] = 0.
                        self.amplitudes[..., 2] = 0.
                    self.create_new_dataset('sol000', 'amplitude')
            if 'phase000' not in soltabs:
                if 'amplitude000' in soltabs:
                    self.phases = zeros(H.root.sol000.amplitude000.val.shape)
                    self.create_new_dataset('sol000', 'phase')

        return self

    def add_weights(self):
        """
        Upsample weights (propagate flags to weights)

        """

        print("\nPropagating weights in:")
        with tables.open_file(self.h5name_out, 'r+') as H:
            for solset in H.root._v_groups.keys():
                ss = H.root._f_get_child(solset)
                soltabs = list(ss._v_groups.keys())

                if self.has_converted_tec and not any(['tec' in i for i in soltabs]):
                    soltabs += ['tec000']
                if self.has_converted_delay and not any(['delay' in i for i in soltabs]):
                    soltabs += ['delay000']

                for n, soltab in enumerate(soltabs):
                    print(soltab + ', from:')

                    if 'tec' in soltab and soltab not in list(ss._v_groups.keys()):
                        st = ss._f_get_child(soltab.replace('tec', 'phase'))
                    elif 'delay' in soltab and soltab not in list(ss._v_groups.keys()):
                        st = ss._f_get_child(soltab.replace('delay', 'phase'))
                    else:
                        st = ss._f_get_child(soltab)

                    shape = st.val.shape

                    if self.has_converted_tec and 'tec' in soltab:
                        weight_out = ss._f_get_child(soltab.replace('tec', 'phase')).weight[:]
                    elif self.has_converted_delay and 'delay' in soltab:
                        weight_out = ss._f_get_child(soltab.replace('delay', 'phase')).weight[:]
                    else:
                        weight_out = ones(shape)

                    axes_new = make_utf8(st.val.attrs["AXES"]).split(',')
                    for m, input_h5 in enumerate(self.h5_tables):
                        print(input_h5)
                        with tables.open_file(input_h5) as T:
                            if soltab not in list(T.root._f_get_child(solset)._v_groups.keys()):
                                print(soltab + ' not in ' + input_h5)
                                continue
                            st2 = T.root._f_get_child(solset)._f_get_child(soltab)
                            axes = make_utf8(st2.val.attrs["AXES"]).split(',')
                            weight = st2.weight[:]
                            weight[(weight>0) & (weight<1)] = 1
                            weight = reorderAxes(weight, axes, [a for a in axes_new if a in axes])

                            # important to do the following in case the input tables are not all different directions
                            m = min(weight_out.shape[axes_new.index('dir')] - 1, m)
                            if self.merge_all_in_one:
                                m = 0

                            newvals = self._interp_along_axis(weight, st2.time[:], st.time[:], axes_new.index('time')).astype(float32)
                            newvals = self._interp_along_axis(newvals, st2.freq[:], st.freq[:], axes_new.index('freq')).astype(float32)

                            if weight.shape[-2] != 1 and len(weight.shape) == 5:
                                print("Merge multi-dir weights")
                                if weight.shape[-2] != weight_out.shape[-2]:
                                    sys.exit("ERROR: multi-dirs do not have equal shape.")
                                if 'pol' not in axes and 'pol' in axes_new:
                                    newvals = expand_dims(newvals, axis=axes_new.index('pol'))
                                for n in range(weight_out.shape[-1]):
                                    weight_out[..., n] *= newvals[..., -1]

                            elif weight.ndim != weight_out.ndim:  # not the same value shape
                                if 'pol' not in axes and 'pol' in axes_new:
                                    newvals = expand_dims(newvals, axis=axes_new.index('pol'))
                                    if newvals.shape[-1] != weight_out.shape[-1]:
                                        temp = ones(shape)
                                        for n in range(temp.shape[-1]):
                                            temp[..., m, n] *= newvals[..., 0, 0]
                                        newvals = temp
                                    weight_out *= newvals
                                else:
                                    sys.exit(
                                        'ERROR: Upsampling of weights bug due to unexpected missing axes.\n axes from '
                                        + input_h5 + ': ' + str(axes) + '\n axes from '
                                        + self.h5name_out + ': ' + str(axes_new) + '.\n'
                                        + debug_message)
                            elif set(axes) == set(axes_new) and 'pol' in axes:  # same axes
                                pol_index = axes_new.index('pol')
                                if weight_out.shape[pol_index] == newvals.shape[pol_index]:  # same pol numbers
                                    weight_out[:, :, :, m, ...] *= newvals[:, :, :, 0, ...]
                                else:  # not the same polarization axis
                                    if newvals.shape[pol_index] != newvals.shape[-1]:
                                        sys.exit('ERROR: Upsampling of weights bug due to polarization axis mismatch.\n'
                                                 + debug_message)
                                    if newvals.shape[pol_index] == 1:  # new values have only 1 pol axis
                                        for i in range(weight_out.shape[pol_index]):
                                            weight_out[:, :, :, m, i] *= newvals[:, :, :, 0, 0]
                                    elif newvals.shape[pol_index] == 2 and weight_out.shape[pol_index] == 1:
                                        for i in range(newvals.shape[pol_index]):
                                            weight_out[:, :, :, m, 0] *= newvals[:, :, :, 0, i]
                                    elif newvals.shape[pol_index] == 2 and weight_out.shape[pol_index] == 4:
                                        weight_out[:, :, :, m, 0] *= newvals[:, :, :, 0, 0]
                                        weight_out[:, :, :, m, 1] *= newvals[:, :, :, 0, 0] * newvals[:, :, :, 0, -1]
                                        weight_out[:, :, :, m, 2] *= newvals[:, :, :, 0, 0] * newvals[:, :, :, 0, -1]
                                        weight_out[:, :, :, m, -1] *= newvals[:, :, :, 0, -1]
                                    else:
                                        sys.exit(
                                            'ERROR: Upsampling of weights bug due to unexpected polarization mismatch.\n'
                                            + debug_message)
                            elif set(axes) == set(axes_new) and 'pol' not in axes:  # same axes but no pol
                                dirind = axes_new.index('dir')
                                if weight_out.shape[dirind] != newvals.shape[dirind] and newvals.shape[dirind] == 1:
                                    if len(weight_out.shape) == 4:
                                        weight_out[:, :, m, :] *= newvals[:, :, 0, :]
                                    elif len(weight_out.shape) == 5:
                                        weight_out[:, :, :, m, :] *= newvals[:, :, :, 0, :]
                                elif weight_out.shape[dirind] != newvals.shape[dirind]:
                                    sys.exit(
                                        'ERROR: Upsampling of weights because same direction exists multiple times in input h5 '
                                        '(verify and/or update directions or add --no_weight_prop)')
                                else:
                                    weight_out *= newvals

                            else:
                                sys.exit('ERROR: Upsampling of weights bug due to unexpected missing axes.\n axes from '
                                         + input_h5 + ': ' + str(axes) + '\n axes from '
                                         + self.h5name_out + ': ' + str(axes_new) + '.\n'
                                         + debug_message)

                    st.weight[:] = weight_out

        print('\n')
        return self

    def format_tables(self):
        """
        Format direction tables (making sure dir and sources are the same).
        """

        with tables.open_file(self.h5name_out, 'r+') as H:
            for solset in H.root._v_groups.keys():
                ss = H.root._f_get_child(solset)
                sources = ss.source[:]['name']
                for soltab in ss._v_groups.keys():
                    st = ss._f_get_child(soltab)
                    dirs = st._f_get_child('dir')[:]
                    if len(sources[:]) > len(dirs):
                        difference = list(set(sources) - set(dirs))

                        newdir = list(st._f_get_child('dir')[:]) + difference
                        st._f_get_child('dir')._f_remove()
                        H.create_array(st, 'dir', array(newdir).astype('|S5'))

                        dir_ind = st.val.attrs['AXES'].decode('utf8').split(',').index('dir')

                        for axes in ['val', 'weight']:
                            axs = st._f_get_child(axes).attrs['AXES']
                            newval = st._f_get_child(axes)[:]

                            shape = list(newval.shape)
                            for _ in difference:
                                shape[dir_ind] = 1
                                if 'amplitude' in soltab or axes == 'weight':
                                    newval = append(newval, ones(shape),
                                                    axis=dir_ind)
                                else:
                                    newval = append(newval, zeros(shape),
                                                    axis=dir_ind)

                            valtype = str(st._f_get_child(axes).dtype)
                            if '16' in valtype:
                                atomtype = tables.Float16Atom()
                            elif '32' in valtype:
                                atomtype = tables.Float32Atom()
                            elif '64' in valtype:
                                atomtype = tables.Float64Atom()
                            else:
                                atomtype = tables.Float64Atom()

                            st._f_get_child(axes)._f_remove()
                            H.create_array(st, axes, newval.astype(valtype), atom=atomtype)
                            st._f_get_child(axes).attrs['AXES'] = axs
                    elif len(sources[:]) < len(dirs):
                        output_check(self.h5name_out)

        return self


def _create_h5_name(h5_name):
    """
    Correct such that output has always .h5 as extension

    :param h5_name: h5 input file name

    :return: h5 corrected name with .h5 extension
    """

    if '.h5' != h5_name[-3:]:
        h5_name += '.h5'
    return h5_name


def _change_solset(h5, solset_in, solset_out, delete=True, overwrite=True):
    """
    This function is to change the solset numbers.

    :param h5: h5 input file
    :param solset_in: solution set name input
    :param solset_out: solution set name output
    :param delete: delete solution set input
    :param overwrite: overwrite if solution set out already exists

    1) Copy solset_in to solset_out (overwriting if overwrite==True)
    2) Delete solset_in if delete==True
    """

    with tables.open_file(h5, 'r+') as H:
        H.root._f_get_child(solset_in)._f_copy(H.root, newname=solset_out, overwrite=overwrite, recursive=True)
        print('Succesfully copied ' + solset_in + ' to ' + solset_out)
        if delete:
            H.root._f_get_child(solset_in)._f_remove(recursive=True)
            print('Removed ' + solset_in + ' in output')

    return


def output_check(h5):
    """
    Validate output by checking and comparing tables.

    :param h5: h5 file

    :return: True if output passed
    """

    print('\nChecking output...')

    with tables.open_file(h5) as H:

        # check number of solset
        assert len(list(H.root._v_groups.keys())) == 1, \
            'More than 1 solset in ' + str(list(H.root._v_groups.keys())) + '. Only 1 is allowed for h5_merger.py.'

        for solset in H.root._v_groups.keys():

            # check sol00.. name
            assert 'sol' in solset, solset + ' is a wrong solset name, should be sol***'
            ss = H.root._f_get_child(solset)

            # check antennas
            antennas = ss.antenna
            assert antennas.attrs.FIELD_0_NAME == 'name', 'No name in ' + '/'.join([solset, 'antenna'])
            assert antennas.attrs.FIELD_1_NAME == 'position', 'No coordinate in ' + '/'.join([solset, 'antenna'])

            # check sources
            sources = ss.source
            assert sources.attrs.FIELD_0_NAME == 'name', 'No name in ' + '/'.join([solset, 'source'])
            assert sources.attrs.FIELD_1_NAME == 'dir', 'No coordinate in ' + '/'.join([solset, 'source'])

            for soltab in ss._v_groups.keys():
                st = ss._f_get_child(soltab)
                assert st.val.shape == st.weight.shape, \
                    'weight ' + str(st.weight.shape) + ' and values ' + str(st.val.shape) + ' do not have same shape'

                # check if pol and/or dir are missing
                for pd in ['pol', 'dir']:
                    assert not (st.val.ndim == 5 and pd not in list(st._v_children.keys())), \
                        '/'.join([solset, soltab, pd]) + ' is missing'

                # check if freq, time, and ant arrays are missing
                for fta in ['freq', 'time', 'ant']:
                    assert fta in list(st._v_children.keys()), \
                        '/'.join([solset, soltab, fta]) + ' is missing'

                # check if val and weight have AXES
                for vw in ['val', 'weight']:
                    assert 'AXES' in st._f_get_child(vw).attrs._f_list("user"), \
                        'AXES missing in ' + '/'.join([solset, soltab, vw])

                # check if dimensions of values match with length of arrays
                for ax_index, ax in enumerate(st.val.attrs['AXES'].decode('utf8').split(',')):
                    assert st.val.shape[ax_index] == len(st._f_get_child(ax)[:]), \
                        ax + ' length is not matching with dimension from val in ' + '/'.join([solset, soltab, ax])

                    # check if ant and antennas have equal sizes
                    if ax == 'ant':
                        assert len(antennas[:]) == len(st._f_get_child(ax)[:]), \
                            '/'.join([solset, 'antenna']) + ' and ' + '/'.join(
                                [solset, soltab, ax]) + ' do not have same length'

                    # check if dir and sources have equal sizes
                    if ax == 'dir':
                        assert len(sources[:]) == len(st._f_get_child(ax)[:]), \
                            '/'.join([solset, 'source']) + ' and ' + '/'.join(
                                [solset, soltab, ax]) + ' do not have same length'

                # check if phase and amplitude have same shapes
                for soltab1 in ss._v_groups.keys():
                    if ('phase' in soltab or 'amplitude' in soltab) and ('phase' in soltab1 or 'amplitude' in soltab1):
                        st1 = ss._f_get_child(soltab1)
                        assert st.val.shape == st1.val.shape, \
                            '/'.join([solset, soltab, 'val']) + ' shape: ' + str(st.weight.shape) + \
                            '/'.join([solset, soltab1, 'val']) + ' shape: ' + str(st1.weight.shape)

    print('Awesome! Output has all necessary information and correct dimensions.')

    return True

def _get_rm_freqs(ms_files, h5_time_freq, h5_tables):
    """
    Frequency axis on which a rotationmeasure table is evaluated (same priority as MergeH5 uses for its output axis)
    """

    if isinstance(h5_time_freq, str):
        with tables.open_file(h5_time_freq) as T:
            return T.root.sol000.phase000.freq[:]

    ms = glob(ms_files) if isinstance(ms_files, str) else (ms_files or [])
    freqs = array([])
    if len(ms) > 0 and not h5_time_freq:
        for m in ms:
            with ct.taql('SELECT CHAN_FREQ FROM ' + os.path.abspath(m) + '::SPECTRAL_WINDOW') as t:
                freqs = append(freqs, t.getcol('CHAN_FREQ')[0])
    else:
        for h5_name in h5_tables:
            with tables.open_file(h5_name) as H:
                for ss in H.root._v_groups.values():
                    for st in ss._v_groups.values():
                        if 'freq' in make_utf8(st.val.attrs['AXES']).split(','):
                            freqs = append(freqs, st.freq[:])
    return sort(unique(freqs))


def split_rotation(h5_in, freqs=None):
    """
    Split rotation (rotation000 or rotationmeasure000) from input h5 and return fulljones output matrix h5
    See Eq. B1 in https://www.aanda.org/articles/aa/pdf/2019/02/aa33867-18.pdf

    :param freqs: frequencies [Hz] to evaluate a rotationmeasure table on (rotation angle = RM * lambda^2)
    """

    rot_h5 = f'{h5_in}.rotation.h5'

    os.system(f'cp {h5_in} {rot_h5}')

    with tables.open_file(rot_h5, 'r+') as H:
        rotnames = [st for st in H.root.sol000._v_groups.keys() if 'rotation' in st]
        if len(rotnames) != 1:
            sys.exit(f'ERROR: expected exactly one rotation table in {h5_in}, found {rotnames}')
        rotname = rotnames[0]
        # the other soltabs (phase, amplitude, tec, delay, ...) go into the copy without the
        # rotation; the rotation copy keeps only the phase/amplitude built from the rotation
        others = [st for st in H.root.sol000._v_groups.keys() if st != rotname]
        if not others:
            phaseamp_h5 = None
            hasphase = False
            hasamp = False
        else:
            phaseamp_h5 = f'{h5_in}.phase_amp.h5'
            os.system(f'cp {h5_in} {phaseamp_h5}')

    if phaseamp_h5 is not None:
        with tables.open_file(phaseamp_h5, 'r+') as H:
            H.remove_node("/sol000", rotname, recursive=True)

            if 'phase000' in H.root.sol000._v_children.keys():
                hasphase = True
            else:
                hasphase = False

            if 'amplitude000' in H.root.sol000._v_children.keys():
                hasamp = True
            else:
                hasamp = False

    with tables.open_file(rot_h5, 'r+') as H:
        rt = H.root.sol000._f_get_child(rotname)
        axlist = make_utf8(rt.val.attrs["AXES"]).split(',')
        rot = rt.val[:]
        rot_freq = rt.freq[:]
        rot_w = rt.weight[:] if 'weight' in rt._v_children.keys() else ones(rot.shape)

        # rotation measure --> rotation angle per frequency
        if 'rotationmeasure' in rotname:
            if 'freq' in axlist:
                freq_shape = [1] * rot.ndim
                freq_shape[axlist.index('freq')] = -1
                rot = rot * ((299792458.0 / rot_freq) ** 2).reshape(freq_shape)
            else:
                if freqs is None or len(freqs) == 0:
                    print(f'WARNING: no frequency axis available to evaluate {rotname} on, '
                          f'using its reference frequency only. Better provide --ms.')
                    freqs = rot_freq
                rot = rot[..., None] * (299792458.0 / array(freqs)) ** 2
                rot_w = broadcast_to(rot_w[..., None], rot.shape)
                axlist.append('freq')
                rot_freq = array(freqs)

        axes = ','.join(axlist) + ',pol'
        Axx = cos(rot)
        Axy = -sin(rot)
        Ayx = sin(rot)
        Ayy = cos(rot)

        phasesxx = angle(Axx)
        amplitudesxx = abs(Axx)
        phasesxy = angle(Axy)
        amplitudesxy = abs(Axy)
        phasesyx = angle(Ayx)
        amplitudesyx = abs(Ayx)
        phasesyy = angle(Ayy)
        amplitudesyy = abs(Ayy)

        new_shape = list(rot.shape) + [4]
        newphase = zeros(new_shape)
        newamps = zeros(new_shape)

        newphase[..., 0] = phasesxx
        newphase[..., 1] = phasesxy
        newphase[..., 2] = phasesyx
        newphase[..., 3] = phasesyy

        newamps[..., 0] = amplitudesxx
        newamps[..., 1] = amplitudesxy
        newamps[..., 2] = amplitudesyx
        newamps[..., 3] = amplitudesyy

        # (re)build phase000/amplitude000 on the axes of the rotation table, so that axes and values always match
        for st_name, st_type in [('phase000', 'phase'), ('amplitude000', 'amplitude')]:
            if st_name in H.root.sol000._v_groups.keys():
                H.remove_node("/sol000", st_name, recursive=True)
            H.create_group('/sol000', st_name, st_type)
            H.create_array(f'/sol000/{st_name}', 'time', rt.time[:])
            H.create_array(f'/sol000/{st_name}', 'ant', rt.ant[:])
            H.create_array(f'/sol000/{st_name}', 'freq', rot_freq)
            H.create_array(f'/sol000/{st_name}', 'dir', rt.dir[:])

        H.remove_node("/sol000", rotname, recursive=True)
        for st_name in list(H.root.sol000._v_groups.keys()):
            if st_name not in ('phase000', 'amplitude000'):
                H.remove_node("/sol000", st_name, recursive=True)

        # the rotation's weights (flags) on all four correlations
        neww = repeat(asarray(rot_w, dtype=float)[..., None], 4, axis=-1)
        H.create_array('/sol000/phase000', 'weight', neww)
        H.create_array('/sol000/amplitude000', 'weight', neww.copy())
        H.create_array('/sol000/phase000', 'val', newphase)
        H.create_array('/sol000/amplitude000', 'val', newamps)
        H.create_array('/sol000/phase000', 'pol', array([b'XX', b'XY', b'YX', b'YY']))
        H.create_array('/sol000/amplitude000', 'pol', array([b'XX', b'XY', b'YX', b'YY']))

        H.root.sol000.phase000.val.attrs['AXES'] = bytes(axes, 'utf-8')
        H.root.sol000.phase000.weight.attrs['AXES'] = bytes(axes, 'utf-8')
        H.root.sol000.amplitude000.val.attrs['AXES'] = bytes(axes, 'utf-8')
        H.root.sol000.amplitude000.weight.attrs['AXES'] = bytes(axes, 'utf-8')

    return rot_h5, phaseamp_h5


def h5_check(h5):
    """
    With this function you can print a summary from the h5 solution file

    :param h5: h5 solution file
    """

    print(
        '%%%%%%%%%%%%%%%%%%%%%%%%%\nSOLUTION FILE CHECK START\n%%%%%%%%%%%%%%%%%%%%%%%%%\n\nSolution file name:\n' + h5)
    with tables.open_file(h5) as H:
        solsets = list(H.root._v_groups.keys())
        print('\nFollowing solution sets in ' + h5 + ':\n' + '\n'.join(solsets))
        for solset in solsets:
            ss = H.root._f_get_child(solset)
            soltabs = list(ss._v_groups.keys())
            print('\nFollowing solution tables in ' + solset + ':\n' + '\n'.join(soltabs))
            print('\nFollowing stations in ' + solset + ':\n' + ', '.join(
                [make_utf8(a) for a in list(ss.antenna[:]['name'])]))
            print('\nFollowing sources in ' + solset + ':\n' + '\n'.join(
                [make_utf8(a['name']) + '-->' + str([a['dir'][0], a['dir'][1]]) for a in list(ss.source[:])]))
            for soltab in soltabs:
                st = ss._f_get_child(soltab)
                for table in ['val', 'weight']:
                    axes = make_utf8(st._f_get_child(table).attrs["AXES"])
                    print('\n' + '/'.join([solset, soltab, table]) + ' axes:\n' +
                          axes)
                    print('/'.join([solset, soltab, table]) + ' shape:\n' +
                          str(st._f_get_child(table).shape))
                    if table == 'weight':
                        weights = st._f_get_child(table)[:]
                        element_sum = 1
                        for w in weights.shape: element_sum *= w
                        flagged = round(sum(weights == 0.) / element_sum * 100, 2)
                        print('/'.join([solset, soltab, table]) + ' flagged:\n' + str(flagged) + '%')
                    if 'pol' in axes:
                        print('/'.join([solset, soltab, 'pol']) + ':\n' + ','.join(
                            [make_utf8(p) for p in list(st._f_get_child('pol')[:])]))
                    if 'time' in axes:
                        time = st._f_get_child('time')[:]
                        # print('/'.join([solset, soltab, 'time']) + ' start:\n' + str(time[0]))
                        # print('/'.join([solset, soltab, 'time']) + ' end:\n' + str(time[-1]))
                        if len(st._f_get_child('time')[:]) > 1:
                            print('/'.join([solset, soltab, 'time']) + ' time resolution:\n' + str(
                                diff(st._f_get_child('time')[:])[0]))
                    if 'freq' in axes:
                        freq = st._f_get_child('freq')[:]
                        # print('/'.join([solset, soltab, 'freq']) + ' start:\n' + str(freq[0]))
                        # print('/'.join([solset, soltab, 'freq']) + ' end:\n' + str(freq[-1]))
                        if len(st._f_get_child('freq')[:]) > 1:
                            print('/'.join([solset, soltab, 'freq']) + ' resolution:\n' + str(
                                diff(st._f_get_child('freq')[:])[0]))
    print('\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%\nSOLUTION FILE CHECK FINISHED\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n')

    return


def _checknan_input(h5_file):
    """
    Check h5 on nan or 0 values

    :param h5_file: h5parm file
    """

    with tables.open_file(h5_file, mode='r') as H:
        # Check for amplitude
        try:
            amp = H.root.sol000.amplitude000.val[:]
            nan_or_zero_amp = amp[(~isfinite(amp)) | (amp == 0.)]
            print('Amplitude:')
            print(nan_or_zero_amp)
        except AttributeError:
            print('H.root.sol000.amplitude000 does not exist.')

        # Check for phase
        try:
            phase = H.root.sol000.phase000.val[:]
            nan_or_zero_phase = phase[(~isfinite(phase)) | (phase == 0.)]
            print('Phase:')
            print(nan_or_zero_phase)
        except AttributeError:
            print('H.root.sol000.phase000 does not exist.')

    return


def move_source_in_sourcetable(h5, overwrite=False, dir_idx=None, dra_degrees=0, ddec_degrees=0):
    """
    Change source table for specific direction

    :param overwrite: overwrite input file. If False -> add replace .h5 with _update.h5
    :param dir_idx: directions index
    :param ra_degrees: change right ascension degrees
    :param dec_degrees: change declination degrees
    """

    if not overwrite:
        os.system('cp ' + h5 + ' ' + h5.replace('.h5', '_upd.h5'))
        h5 = h5.replace('.h5', '_upd.h5')
    with tables.open_file(h5, 'r+') as H:
        sources = H.root.sol000.source[:]
        sources[dir_idx][1][0] += _degree_to_radian(dra_degrees)
        sources[dir_idx][1][1] += _degree_to_radian(ddec_degrees)
        overwrite_table(H, 'sol000', 'source', sources)

    return


def check_overlap(h5_tables, check_type='freq'):
    """
    Verify if the frequency bands or time slots between the HDF5 tables overlap.

    :param h5_tables: List of h5parm input tables.
    :param check_type: Type of overlap to check ('freq' for frequency, 'time' for time).
    """

    def _get_data(h5_file, data_type):
        """
        Helper function to extract frequency or time data from an HDF5 file.

        :param h5_file: Opened HDF5 file object.
        :param data_type: 'freq' for frequency data, 'time' for time data.
        :return: Data array, or None if it doesn't exist.
        """
        try:
            if data_type == 'freq':
                return h5_file.root.sol000.phase000.freq[:]
            elif data_type == 'time':
                return h5_file.root.sol000.phase000.time[:]
        except tables.NoSuchNodeError:
            try:
                if data_type == 'freq':
                    return h5_file.root.sol000.amplitude000.freq[:]
                elif data_type == 'time':
                    return h5_file.root.sol000.amplitude000.time[:]
            except tables.NoSuchNodeError:
                return None

    for h51 in h5_tables:
        with tables.open_file(h51, mode='r') as H:
            data_h51 = _get_data(H, check_type)

            for h52 in h5_tables:
                if h51 == h52:
                    continue

                with tables.open_file(h52, mode='r') as F:
                    data_h52 = _get_data(F, check_type)

                    if data_h51 is not None and data_h52 is not None:
                        # a table with one time slot is applied as a constant, nothing is interpolated
                        # (its time is the centre of the solution interval, which can lie past the data)
                        if check_type == 'time' and (len(data_h51) == 1 or len(data_h52) == 1):
                            continue
                        if data_h52.max() < data_h51.min():
                            if check_type == 'freq':
                                print(f"WARNING: Frequency bands between {h51} and {h52} do not overlap. "
                                      "You might want to use --freq_concat to merge over different frequency bands.")
                            elif check_type == 'time':
                                print(f"WARNING: Time slots between {h51} and {h52} do not overlap. "
                                      "This might result in interpolation issues.")

    return


def merge_h5(h5_out=None, h5_tables=None, ms_files=None, h5_time_freq=None, time_res=None, freq_res=None, convert_tec=True, merge_all_in_one=False,
             lin2circ=False, circ2lin=False, add_directions=None, single_pol=None, no_pol=None, use_solset='sol000',
             filtered_dir=None, add_cs=None, add_ms_stations=None, check_output=None, freq_av=None, time_av=None,
             propagate_weights=True, freq_concat=None, time_concat=None, no_antenna_crash=None,
             output_summary=None, min_distance=0.):
    """
    Main function that uses the class MergeH5 to merge h5 tables.

    :param h5_out (string): h5 table name out
    :param h5_tables (string or list): h5 tables to merge
    :param ms_files (string or list): ms files
    :param h5_time_freq (str or boolean): h5 file to take freq and time axis from
    :param freq_av (int): averaging factor frequency axis
    :param time_av (int): averaging factor time axis
    :param convert_tec (boolean): convert TEC (and delay) to phase or not
    :param merge_all_in_one: merge all in one direction
    :param lin2circ: boolean for linear to circular conversion
    :param circ2lin: boolean for circular to linear conversion
    :param add_directions: add default directions by giving a list of directions (coordinates)
    :param single_pol: only one polarization
    :param no_pol: no polarization output
    :param use_solset: use specific solset number
    :param filtered_dir: filter a specific list of directions from h5 file. Only lists allowed.
    :param add_cs: use MS to replace super station with core station
    :param add_ms_stations: return only stations from Measurement set
    :param check_output: check if output has all correct output information
    :param propagate_weights: interpolate weights and return in output file
    :param freq_concat: concat freq blocks
    :param time_concat: concat time blocks
    :param no_antenna_crash: do not crash if antenna tables are not the same between h5s
    :param output_summary: print solution file output
    :param min_distance: Minimal coordinate distance between sources for merging directions (in degrees). If smaller, directions will be merged together.
    """

    tables.file._open_files.close_all()

    if type(h5_tables) == str:
        h5_tables = glob(h5_tables)

    if h5_out is None:
        for h5check in h5_tables:
            h5_check(h5check)
        return

    # Make sure that the h5 output file is not in the input list (as that will cause conflicts)
    if h5_out in h5_tables:
        sys.exit('ERROR: output h5 file cannot be in your input h5 files.\n'
                 'Change your --h5_out and --h5_tables input.')
    elif h5_out.split('/')[-1] in [f.split('/')[-1] for f in glob(h5_out)]:
        os.system('rm {}'.format(h5_out))

    # If alternative solset number is given, we will make a temp h5 file that has the alternative solset number because the code runs on sol000
    if use_solset != 'sol000':
        for h5_ind, h5 in enumerate(h5_tables):
            temph5 = h5.replace('.h5', '_temph5merger.h5')
            print('Using different solset. Make temporary h5 file: ' + temph5)
            os.system('cp ' + h5 + ' ' + temph5)
            _change_solset(temph5, use_solset, 'sol000')
            h5_tables[h5_ind] = temph5

    # If rotation table is given, split this from the list of h5s and add tmp file
    rm_freqs = _get_rm_freqs(ms_files, h5_time_freq, h5_tables) if any(has_rotation(h) for h in h5_tables) else None
    for n, h5_in in enumerate(h5_tables):
        if has_rotation(h5_in):
            print("Rotation table in " + h5_in + " splitting table into fulljones for correct merging")
            rot_h5, phaseamp_h5 = split_rotation(h5_in, freqs=rm_freqs)
            if phaseamp_h5 is not None:
                h5_tables[n] = phaseamp_h5
                h5_tables.insert(n + 1, rot_h5)
            else:
                h5_tables[n] = rot_h5

    # If add direction
    if add_directions:
        if type(add_directions) == list:
            outcoor = add_directions
        else:
            outcoor = ast.literal_eval(add_directions)

        if array(outcoor).ndim == 1:
            T = Template(h5_tables[0], 'add_dir.h5')
            T.make_template(outcoor)
            h5_tables += ['add_dir.h5']
            print(f"Added mock direction add_dir.h5 with coordinates {outcoor}")
        elif array(outcoor).ndim > 1:
            for n, dir in enumerate(outcoor):
                T = Template(h5_tables[0], f'add_dir_{n}.h5')
                T.make_template(dir)
                h5_tables += [f'add_dir_{n}.h5']
                print(f"Added mock direction add_dir_{n}.h5 with coordinates {outcoor}")

    #################################################
    #################### MERGING ####################
    #################################################

    print('\n##################################\nSTART MERGE HDF5 TABLES FOR LOFAR\n##################################'
          '\n\nMerging the following tables:\n' + '\n'.join(h5_tables) + '\n')

    # Check if frequencies from h5_tables overlap
    if not freq_concat:
        check_overlap(h5_tables, 'freq')
    if not time_concat:
        check_overlap(h5_tables, 'time')
    if freq_concat and time_concat:
        sys.exit(
            "ERROR: Cannot do both time and frequency concat (ask Jurjen for assistance to implement this feature)")

    # Merge class setup
    merge = MergeH5(h5_out=h5_out, h5_tables=h5_tables, ms_files=ms_files, convert_tec=convert_tec, convert_delay=convert_tec, # Currently convert_tec also converts delay to phases, as we don't use them separately (yet)
                    merge_all_in_one=merge_all_in_one, h5_time_freq=h5_time_freq, time_res=time_res, freq_res=freq_res,
                    filtered_dir=filtered_dir, no_antenna_crash=no_antenna_crash, freq_concat=freq_concat,
                    time_concat=time_concat)

    # Time averaging
    if time_av:
        print("Time averaging with factor " + str(time_av))
        if len(merge.ax_time) >= time_av:
            merge.ax_time = running_mean(merge.ax_time, time_av)[::int(time_av)]
        else:
            print("WARNING: Time averaging factor larger than time axis, no averaging applied")

    # Freq averaging
    if freq_av:
        print("Frequency averaging with factor " + str(freq_av))
        if len(merge.ax_freq) >= freq_av:
            merge.ax_freq = running_mean(merge.ax_freq, freq_av)[::int(freq_av)]
        else:
            print("WARNING: Frequency averaging factor larger than frequency axis, no averaging applied")

    # Get all keynames
    merge.get_allkeys()

    # Merging
    print(merge.all_soltabs)
    for st_group in merge.all_soltabs:
        if len(st_group) > 0:
            for st in st_group:
                if 'rotation' in st:
                    continue
                merge.get_model_h5('sol000', st)
                merge.merge_tables('sol000', st, min_distance)
            if not merge.doublefulljones:
                if merge.convert_tec and (('phase' in st_group[0]) or ('tec' in st_group[0]) or ('delay' in st_group[0])):
                    # make sure tec and delay are merged in phase only (if convert_tec==True)
                    merge.create_new_dataset('sol000', 'phase')
                else:
                    if not 'rotation' in st:
                        merge.create_new_dataset('sol000', st)

    if merge.doublefulljones:
        merge.matrix_multiplication()
        merge.create_new_dataset('sol000', 'phase')
        merge.create_new_dataset('sol000', 'amplitude')

    # Make sure direction tables are in the same format
    merge.format_tables()

    # Propagate weight flags from input into output
    if propagate_weights:
        merge.add_weights()
        # Multidir-weights
        if len(h5_tables) > 1 and is_multidir(h5_out):
            same_weights_multidir(h5_out)

    # Add antennas
    if (add_cs or add_ms_stations) and len(merge.ms) == 0:
        sys.exit('ERROR: --add_cs and --add_ms_stations need an MS, given with --ms.')
    if add_cs:
        merge.add_ms_antennas(keep_h5_interstations=True)
    elif add_ms_stations:
        merge.add_ms_antennas(keep_h5_interstations=False)
    else:
        merge.add_h5_antennas()

    # Close all remaining open h5 files (should be unnecessary)
    tables.file._open_files.close_all()

    # If amplitude000 or phase000 are missing --> add a template for these
    merge.add_template()

    # Reorder directions for Python 2
    if sys.version_info.major == 2:
        merge.reorder_directions()

    # Check table source size
    merge.reduce_memory_source()

    # Change polarization axis if necessary
    if no_pol:
        print('Remove polarization')
        merge.change_pol(nopol=True)
    elif single_pol or merge.poldim == 0:
        print('Make a single polarization')
        merge.change_pol(single=True)

    #################################################
    ############ POLARIZATION CONVERSION ############
    #################################################

    if lin2circ and circ2lin:
        sys.exit('Both polarization conversions are given, please choose 1.')

    elif lin2circ or circ2lin:

        if lin2circ:
            h5_polchange = h5_out[0:-3] + '_circ.h5'
            print('\nPolarization will be converted from linear to circular')
        else:
            h5_polchange = h5_out[0:-3] + '_lin.h5'
            print('\nPolarization will be converted from circular to linear')

        # Polarization conversion
        Pol = PolChange(h5_in=h5_out, h5_out=h5_polchange)

        Pol.create_template('phase')
        if Pol.G.ndim > 1:
            Pol.create_template('amplitude')

        Pol.create_new_gain_table(lin2circ, circ2lin)
        Pol.add_antenna_source_tables()

        os.system('rm ' + h5_out + ' && cp ' + h5_polchange + ' ' + h5_out + ' && rm ' + h5_polchange)

    # Cleanup temp files
    for h5 in h5_tables:
        if '_temph5merger.h5' in h5:
            os.system('rm ' + h5)

    # Validate output
    if check_output:
        output_check(h5_out)

    print('\nSee output file --> ' + h5_out + '\n\n###################\nEND MERGE H5 TABLES \n###################\n')

    try:
        # Close all tables that are still open
        tables.file._open_files.close_all()
    except:
        pass

    # Transfer facetselfcal parameters to multi-dir merged h5parm
    if not merge_all_in_one and len(h5_tables) > 1:
        try:
            configs = ''
            for h5 in h5_tables:
                config = get_config_from_h5(h5, printlog=False)
                configs+=f'Solution file ==> {h5}\n'+config+'\n'
            add_config_to_h5(h5_out, configs)
            add_version_to_h5(h5_out, get_facetselfcal_version_from_h5(h5_tables[0], False))
        except:
            # If no version logged in h5 (old h5_merger of facetselfcal)
            pass

    repack(h5_out)

    # Check content of h5
    if output_summary:
        h5_check(h5_out)
    return


def parse_input():
    """
    Command line argument parser

    :return: arguments in correct format
    """

    parser = ArgumentParser(description='h5parm merger script for merging h5parms containing phase and/or amplitude solutions for calibrating LOFAR observations')
    parser.add_argument('-out', '--h5_out', type=str, help='Solution file output name. This name cannot be in the list of input solution files.')
    parser.add_argument('-in', '--h5_tables', type=str, nargs='+', help='Solution files to merge (can be both given as list with wildcard or string).', required=True)
    parser.add_argument('-ms', '--ms', type=str, help='Measurement Set input files (can be both given as list with wildcard or string).')
    parser.add_argument('--h5_time_freq', type=str, help='Solution file to use time and frequency arrays from. This is useful if the input solution files do not have the preferred time/freq resolution. '
                             'Input can be boolean (true/fals or 1/0) to use all h5 files or input can be 1 specific h5 file (<H5.h5>).')
    parser.add_argument('--time_res', type=float, help='Time resolution of output h5parm in seconds.')
    parser.add_argument('--freq_res', type=float, help='Frequency resolution of output h5parm in kHz.')
    parser.add_argument('--time_av', type=int, help='Time averaging factor.')
    parser.add_argument('--freq_av', type=int, help='Frequency averaging factor.')
    parser.add_argument('--keep_tec', action='store_true', help='Do not convert TEC (and delay) to phase.')
    parser.add_argument('--merge_all_in_one', action='store_true', help='Merge all solutions into one direction.')
    parser.add_argument('--lin2circ', action='store_true', help='Transform linear polarization to circular.')
    parser.add_argument('--circ2lin', action='store_true', help='Transform circular polarization to linear.')
    parser.add_argument('--add_directions', default=None, help='Add direction with amplitude 1 and phase 0 (example: --add_directions [0.73,0.12]).')
    parser.add_argument('--single_pol', action='store_true', default=None, help='Return only a single polarization axis if both polarizations are the same.')
    parser.add_argument('--no_pol', action='store_true', default=None, help='Remove polarization axis if both polarizations are the same.')
    parser.add_argument('--usesolset', type=str, default='sol000', help='Choose a solset to merge from your input solution files (only necessary if not sol000 is used).')
    parser.add_argument('--filter_directions', type=str, default=None, help='Filter out a list of indexed directions from your output solution file. Only lists allowed (example: --filter_directions [2, 3]).')
    parser.add_argument('--add_cs', action='store_true', default=None, help='Add core stations to antenna output from MS (needs --ms).')
    parser.add_argument('--add_ms_stations', action='store_true', default=None, help='Use only antenna stations from measurement set (needs --ms). Note that this is different from --add_cs, as it does not keep the international stations if these are not in the MS.')
    parser.add_argument('--no_weight_prop', action='store_true', default=None, help='No interpolation of weights.')
    parser.add_argument('--no_antenna_crash', action='store_true', default=None, help='Do not check if antennas are in h5.')
    parser.add_argument('--output_summary', action='store_true', default=None, help='Give output summary.')
    parser.add_argument('--check_output', action='store_true', default=None, help='Check if the output has all the correct output information.')
    parser.add_argument('--merge_diff_freq', action='store_true', default=None, help='Merging tables over different frequency bands --> same as old "freq_concat" setting')
    parser.add_argument('--time_concat', action='store_true', default=None, help='Merging tables over different time slots (ensuring correct interpolation)')
    parser.add_argument('--freq_concat', action='store_true', default=None, help='Merging tables over different frequency bands (ensuring correct interpolation) --> same as old "merge_diff_freq" setting')
    parser.add_argument('--min_distance', type=float, help='(ONLY PYTHON 3) Minimal coordinate distance between sources for merging directions (in degrees). If smaller, directions will be merged together.', default=0.)

    args = parser.parse_args()

    # check if solset name is accepted
    if 'sol' not in args.usesolset or sum([c.isdigit() for c in args.usesolset]) != 3:
        sys.exit(
            args.usesolse + ' not an accepted name. Only sol000, sol001, sol002, ... are accepted names for solsets.')

    if args.filter_directions:
        if (args.filter_directions.startswith("[") and args.filter_directions.endswith("]")):
            filtered_dir = args.filter_directions.replace(' ', '').replace('[', '').replace(']', '').split(',')
            for n, v in enumerate(filtered_dir):
                if not v.isdigit():
                    sys.exit('--filter_directions can only have integers in the list.')
                else:
                    filtered_dir[n] = int(v)
            args.filter_directions = filtered_dir
        else:
            sys.exit('--filter_directions given but no list format. Please pass a list to --filter_directions.')
    else:
        args.filter_directions = []

    # make sure h5 tables in right format
    if '[' in args.h5_tables[0]:
        args.h5_tables = args.h5_tables[0].replace('[', '').replace(']', '').replace(' ', '').split(',')
    elif ' ' in args.h5_tables:
        args.h5_tables = args.h5_tables[0].split()

    if type(args.h5_tables) == str or len(args.h5_tables) == 1:
        if len(args.h5_tables) == 1:
            args.h5_tables = args.h5_tables[0]
        if ' ' not in args.h5_tables:
            args.h5_tables = glob(args.h5_tables)
        else:
            args.h5_tables = args.h5_tables.split()
        if len(args.h5_tables) == 0:
            sys.exit(f"ERROR: parsing of input h5s failed")
    elif type(args.h5_tables) == list and len(args.h5_tables) == 1:
        args.h5_tables = glob(args.h5_tables[0])
    elif type(args.h5_tables) == list:
        h5tablestemp = []
        for h5 in args.h5_tables:
            h5tablestemp += glob(h5)
        args.h5_tables = h5tablestemp

    if args.h5_time_freq is not None:
        if args.h5_time_freq.lower() == 'true' or str(args.h5_time_freq) == '1':
            args.h5_time_freq = True
        elif args.h5_time_freq.lower() == 'false' or str(args.h5_time_freq) == '0':
            args.h5_time_freq = False
    else:
        args.h5_time_freq = False

    return args


def main():
    """
    Main function
    """
    if sys.version_info.major == 2:
        print('WARNING: This code is optimized for Python 3. Please switch to Python 3 if possible.')

    args = parse_input()

    if args.merge_diff_freq:
        print('WARNING: --merge_diff_freq given, please use --freq_concat.')

    merge_h5(h5_out=args.h5_out,
             h5_tables=args.h5_tables,
             ms_files=args.ms,
             h5_time_freq=args.h5_time_freq,
             time_res=args.time_res,
             freq_res=args.freq_res,
             convert_tec=not args.keep_tec,
             merge_all_in_one=args.merge_all_in_one,
             lin2circ=args.lin2circ,
             circ2lin=args.circ2lin,
             add_directions=args.add_directions,
             single_pol=args.single_pol,
             no_pol=args.no_pol,
             use_solset=args.usesolset,
             filtered_dir=args.filter_directions,
             add_cs=args.add_cs,
             add_ms_stations=args.add_ms_stations,
             check_output=args.check_output,
             time_av=args.time_av,
             freq_av=args.freq_av,
             propagate_weights=not args.no_weight_prop,
             freq_concat=args.merge_diff_freq or args.freq_concat,
             time_concat=args.time_concat,
             no_antenna_crash=args.no_antenna_crash,
             output_summary=args.output_summary,
             min_distance=args.min_distance)


if __name__ == '__main__':
    main()