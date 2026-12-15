"""
This code is based on MockPyStep.py from https://dp3.readthedocs.io/en/latest/steps/PythonStep.html
Polarisation-angle alignment solver (polalign): accumulates, per solution cell, the sums for a rotation
of the polarisation angle that is the same for all antennas, of the data with respect to a polarised
model (see polalign_fit.py for the definitions).

To use this script in DPPP/DP3, you can save this file in the same folder as from where you run your DPPP command.
Or you save this python file somewhere you like and run:
export PYTHONPATH=/somewhere/you/like:$PYTHONPATH

Example (sky-frame data in CORRECTED_DATA, polarised model in MODEL_DATA_POL):
DP3 msin=my.ms msin.datacolumn=CORRECTED_DATA msout= steps=[pa] \
    pa.type=PythonDPPP pa.python.module=polalign pa.python.class=PolAlign pa.h5parm=polalign.h5 \
    pa.modelcolumn=MODEL_DATA_POL pa.solint=75 pa.nchan=1
DP3 msin=my.ms msout=. msout.datacolumn=CORRECTED_DATA_ALIGNED steps=[ac] ac.type=applycal \
    ac.parmdb=polalign.h5 ac.correction=rotation000      (circular feeds: ac.correction=phase000)
"""
from subprocess import check_output
import json
import re
import numpy as np
import os
import shutil
import sys
from casacore.tables import table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polalign_fit import (C_LIGHT, RMRATE_DEFAULT, beta_model, cell_terms, feedtype_from_corrtype,  # noqa: E402
                          fill_rm_gaps, fit_psi0_rm, leakage_fraction, write_h5parm)
from xfsolve import XfSolve, balanced_blocks, get_parset_value, read_uv_cut, uv_cut_mask  # noqa: E402

#hacky way to figure out the DPPP/DP3 version (important to run this script properly)
DP3name = shutil.which('DP3')
if not DP3name:
    DP3name = shutil.which('DPPP')
try:
    rgx = r'[0-9]+(\.[0-9]+)+'
    grep_version_string = str(check_output(DP3name+' --version', shell=True), 'utf-8')
    DP3_VERSION = float(re.search(rgx, grep_version_string).group()[0:3])
except AttributeError:
    print('WARNING: grep of DP3 version failed.')
    DP3_VERSION=0.0 # set to default

if DP3_VERSION > 5.3:
    from dp3 import Fields

try:
    from dppp import DPStep as Step
except:
    if DP3_VERSION >= 6:
        from dp3.pydp3 import Step
    else:
        from dp3 import Step


class PolAlign(Step):
    r"""
    Solve for beta(t, nu), the rotation of the polarisation angle of the data with respect to the model,
    the same for all antennas: Q + iU of the data = exp(2i beta) (Q + iU) of the model.

    Per solution cell (time block, channel block) the step accumulates
        S    = sum w (P_d conj(P_m) + conj(Pbar_d) Pbar_m)
        dpow = sum w (|P_d|^2 + |Pbar_d|^2),   mpow = the same for the model,   nvis
    over the cross-correlations (P = Q + iU, Pbar = Q - iU from the 4 correlations; a visibility is used
    when all 4 are unflagged, with the smallest of their weights). At the end it fits
    beta = psi0 + RM_t lambda^2 (one psi0, one RM per time block) and writes it, evaluated per channel
    block, to the h5parm: rotation000 for linear feeds, phase000 (RR +beta, LL -beta) for circular
    feeds, to be applied with DP3 applycal. The sums are saved in <h5parm>.sums.npz, so that the fit can
    be redone, or combined with that of other observations (a common gauge), outside DP3, and the fit
    result in <h5parm>.fit.json. The data pass through unchanged.

    The data and the model must be in the sky frame (parallactic angle corrected, e.g. parang.py).

    Parset keys (prefix pystep.):
      h5parm       output h5parm (required)
      modelcolumn  MS column with the polarised model visibilities, default MODEL_DATA. Only its Q and U
                   are used (Stokes I and V cancel). It is read from the MS directly, so no averaging or
                   other step that changes the time or channel axes may come before this step
                   (msin.startchan/nchan are fine).
      solint       time slots per RM solution, default 0 (one RM for the whole observation)
      nchan        channels per solution cell (frequency block of the sums), default 1. The h5parm has
                   one value per channel block.
      uvlambdamin  leave out the baselines and channels with a uv distance (sqrt(u^2 + v^2), wavelengths)
                   below this value, default 0 (as in DDECal)
      uvlambdamax  leave out those above this value, default no limit
      rmmax        search range of the RM of the data with respect to the model (rad/m^2), default 10
      rmrate       standard deviation of the RM change per hour of the random-walk prior of the
                   time-resolved fit (rad/m^2 per hour), default 0.3; 0 fits every time block on its own
      fitpsi0      1 (default): fit psi0; 0: psi0 = 0 (only an RM)

    The sums file also holds, per cell, the terms of the leakage of Stokes I into Q + iU of the data
    (lsum, ipow; polalign_fit.leakage_fraction), a diagnostic of instrumental leakage.
    """

    read_model = XfSolve.read_model  # model visibilities per time slot, in DP3 baseline order

    def __init__(self, parset, prefix):
        """
        Set up the step (constructor). Read the parset here.

        Args:
          parset: Parameter set for the entire pipeline
          prefix: Prefix for this step."
        """

        super().__init__()

        self.h5parm = get_parset_value(parset, prefix + "h5parm", "")
        if not self.h5parm:
            sys.exit("PolAlign: h5parm is required")
        self.modelcolumn = get_parset_value(parset, prefix + "modelcolumn", "MODEL_DATA")
        self.solint = get_parset_value(parset, prefix + "solint", 0, kind='int')
        self.nchan_sol = max(1, get_parset_value(parset, prefix + "nchan", 1, kind='int'))
        self.rmmax = float(get_parset_value(parset, prefix + "rmmax", "10"))
        self.rmrate = float(get_parset_value(parset, prefix + "rmrate", str(RMRATE_DEFAULT)))
        if self.rmrate < 0:
            sys.exit("PolAlign: rmrate should be 0 or more")
        self.fitpsi0 = get_parset_value(parset, prefix + "fitpsi0", 1, kind='int') != 0
        # channels outside [freqmin, freqmax] (Hz) are left out of the solve, e.g. where the model is
        # extrapolated beyond the band of the MSs it was imaged from
        self.freqmin = float(get_parset_value(parset, prefix + "freqmin", "0"))
        self.freqmax = float(get_parset_value(parset, prefix + "freqmax", "0"))
        self.uvlambdamin, self.uvlambdamax = read_uv_cut(parset, prefix, "PolAlign")

        self.n_slot = 0  # time slots processed
        self.fetch_uvw = True

    def get_required_fields(self):
        if DP3_VERSION>5.3:
            return (Fields.DATA | Fields.FLAGS | Fields.WEIGHTS | Fields.UVW)
        else:
            pass

    def get_provided_fields(self):
        # the data pass through unchanged: providing nothing keeps DP3 from writing the input column back
        # (msout= updates the input MS; with DATA provided, a Dysco column was rewritten and requantised)
        if DP3_VERSION>5.3:
            return Fields()
        else:
            pass

    def update_info(self, dpinfo):
        """
        Process metadata. This will be called before any call to process.
        Sets up the solution grid and the access to the model column.

        Args:
          dpinfo: DPInfo object with all metadata, see docs in pydp3.cc
        """

        super().update_info(dpinfo)

        ms = dpinfo.ms_name
        if dpinfo.n_correlations != 4:
            sys.exit("PolAlign: needs 4 correlations, got " + str(dpinfo.n_correlations))
        with table(ms + '::POLARIZATION', ack=False, readonly=True) as t:
            corr_type = t.getcol('CORR_TYPE')[0]
        try:
            self.feedtype = feedtype_from_corrtype(corr_type)
        except ValueError as e:
            sys.exit("PolAlign: " + str(e))

        self.ant_names = list(dpinfo.antenna_names)
        self.ant_positions = np.array(dpinfo.antenna_positions)
        self.phase_center = list(dpinfo.phase_center)
        self.ant1 = np.array(dpinfo.first_antenna_indices)
        self.ant2 = np.array(dpinfo.second_antenna_indices)
        self.crosscorr = self.ant1 != self.ant2
        self.freqs = np.array(dpinfo.channel_frequencies)
        self.chan_skip = self.freqs < self.freqmin
        if self.freqmax > 0:
            self.chan_skip |= self.freqs > self.freqmax
        self.start_channel = dpinfo.start_channel
        nchan = len(self.freqs)
        self.fblock = balanced_blocks(nchan, self.nchan_sol)
        self.n_fblock = self.fblock[-1] + 1
        self.fblock_start = np.flatnonzero(np.diff(self.fblock, prepend=-1))
        self.freqs_sol = np.array([np.mean(self.freqs[self.fblock == fb]) for fb in range(self.n_fblock)])
        # lambda^2 of a block: the mean over its channels (the rotation is linear in lambda^2)
        self.lam2_sol = np.array([np.mean((C_LIGHT / self.freqs[self.fblock == fb]) ** 2)
                                  for fb in range(self.n_fblock)])
        # time blocks over all time slots DP3 passes on (as in xfsolve.py)
        n_times = max(1, int(dpinfo.n_times))
        self.tblock = balanced_blocks(n_times, self.solint)
        self.n_tblock = self.tblock[-1] + 1
        self.slot_times = float(dpinfo.first_time) + float(dpinfo.time_interval) * np.arange(n_times)
        self.slot_interval = float(dpinfo.time_interval)

        shape = (self.n_tblock, self.n_fblock)
        self.sum = np.zeros(shape, dtype=np.complex128)
        self.dpow = np.zeros(shape)
        self.mpow = np.zeros(shape)
        self.nvis = np.zeros(shape)
        self.lsum = np.zeros(shape, dtype=np.complex128)
        self.ipow = np.zeros(shape)

        self.mstable = table(ms, ack=False, readonly=True)
        if self.modelcolumn not in self.mstable.colnames():
            sys.exit("PolAlign: model column " + self.modelcolumn + " not in " + ms)
        times = self.mstable.getcol('TIME')
        if np.any(np.diff(times) < 0):
            sys.exit("PolAlign: the MS is not sorted in time")
        self.ms_times, self.ms_time_start, self.ms_time_nrow = np.unique(times, return_index=True,
                                                                         return_counts=True)
        with table(ms + '::ANTENNA', ack=False, readonly=True) as t:
            ms_ant_names = list(t.getcol('NAME'))
        self.ms_to_dp3_ant = np.array([self.ant_names.index(n) if n in self.ant_names else -1
                                       for n in ms_ant_names])
        self.n_ant = len(self.ant_names)
        self.bl_index = np.full(self.n_ant * self.n_ant, -1)
        self.bl_index[self.ant1 * self.n_ant + self.ant2] = np.arange(len(self.ant1))

    def solution_times(self):
        """Time of each solution: the mid time of the first and last slot of its block."""
        return np.array([0.5 * (self.slot_times[self.tblock == tb][0] + self.slot_times[self.tblock == tb][-1])
                         for tb in range(self.n_tblock)])

    def show(self):
        """Print a summary of the step and its settings"""

        print("\nPolAlign")
        print("  feed type:     " + self.feedtype)
        print("  modelcolumn:   " + self.modelcolumn)
        print("  solint:        " + str(self.solint) + " (time slots, 0 is the whole observation)")
        print("  nchan:         " + str(self.nchan_sol))
        print("  rmmax:         " + str(self.rmmax) + " rad/m^2")
        print("  rmrate:        " + str(self.rmrate) + " rad/m^2 per hour" + (" (no prior)" if self.rmrate == 0 else ""))
        print("  fitpsi0:       " + str(self.fitpsi0))
        if np.any(self.chan_skip):
            print("  freq range:    %.3f-%.3f MHz (%d channels left out)"
                  % (self.freqmin / 1e6, (self.freqmax if self.freqmax > 0 else self.freqs[-1]) / 1e6,
                     np.sum(self.chan_skip)))
        if self.uvlambdamin > 0 or np.isfinite(self.uvlambdamax):
            print("  uv range:      " + str(self.uvlambdamin) + " - " + str(self.uvlambdamax) + " lambda")
        print("  h5parm:        " + self.h5parm)

    def _pass_on(self, dpbuffer):
        if DP3_VERSION>5.3:
            next_step = self.get_next_step()
            if next_step is not None:
                next_step.process(dpbuffer)
        else:
            self.process_next_step(dpbuffer)

    def process(self, dpbuffer):
        """
        Process one time slot of data. This function MUST call process_next_step.

        Args:
          dpbuffer: DPBuffer object which can contain data, flags and weights
                    for one time slot.
        """

        data = np.array(dpbuffer.get_data(), copy=False)
        flags = np.array(dpbuffer.get_flags(), copy=False)
        weights = np.array(dpbuffer.get_weights(), copy=False)

        slot = min(self.n_slot, len(self.tblock) - 1)
        tb = self.tblock[slot]
        self.slot_times[slot] = dpbuffer.get_time()
        self.n_slot += 1
        if np.all(flags[self.crosscorr]):
            # nothing to add, e.g. a time slot DP3 inserted in a gap between scans (not in the MS)
            self._pass_on(dpbuffer)
            return

        model = self.read_model(dpbuffer.get_time(), data.shape)
        cc = self.crosscorr
        flags_cc = flags[cc]
        if np.any(self.chan_skip):
            flags_cc = flags_cc | self.chan_skip[None, :, None]
        cut = uv_cut_mask(np.array(dpbuffer.get_uvw(), copy=False)[cc], self.freqs,
                          self.uvlambdamin, self.uvlambdamax)
        if cut is not None:
            flags_cc = flags_cc | cut[:, :, None]
        s, dpow, mpow, n, lsum, ipow = cell_terms(data[cc], model[cc], weights[cc], flags_cc, self.feedtype,
                                                  leakage=True)
        # sum over the baselines, then over the channels of each block
        self.sum[tb] += np.add.reduceat(np.sum(s, axis=0), self.fblock_start)
        self.dpow[tb] += np.add.reduceat(np.sum(dpow, axis=0), self.fblock_start)
        self.mpow[tb] += np.add.reduceat(np.sum(mpow, axis=0), self.fblock_start)
        self.nvis[tb] += np.add.reduceat(np.sum(n, axis=0), self.fblock_start)
        self.lsum[tb] += np.add.reduceat(np.sum(lsum, axis=0), self.fblock_start)
        self.ipow[tb] += np.add.reduceat(np.sum(ipow, axis=0), self.fblock_start)

        self._pass_on(dpbuffer)

    def finish(self):
        """
        Fit psi0 + RM_t lambda^2 and write the h5parm, the sums and the fit result.
        """

        self.mstable.close()
        times = self.solution_times()
        edges = np.array([[self.slot_times[self.tblock == tb][0] - 0.5 * self.slot_interval,
                           self.slot_times[self.tblock == tb][-1] + 0.5 * self.slot_interval]
                          for tb in range(self.n_tblock)])
        np.savez(self.h5parm + '.sums.npz', sum=self.sum, dpow=self.dpow, mpow=self.mpow, nvis=self.nvis,
                 lsum=self.lsum, ipow=self.ipow, rmrate=self.rmrate,
                 freqs=self.freqs_sol, lam2=self.lam2_sol, time=times, time_edges=edges, feedtype=self.feedtype,
                 ant_names=np.array(self.ant_names), ant_positions=self.ant_positions,
                 phase_center=np.array(self.phase_center), chan_freqs=self.freqs)
        if not np.any(np.abs(self.sum) > 0):
            sys.exit("PolAlign: no data with a polarised model, nothing to solve (is " + self.modelcolumn +
                     " polarised?)")
        try:
            fit = fit_psi0_rm(self.sum, self.lam2_sol, mpow=self.mpow, dpow=self.dpow, nvis=self.nvis,
                              rmmax=self.rmmax, fitpsi0=self.fitpsi0, times=times, rmrate=self.rmrate)
        except ValueError as e:  # one frequency block: psi0 and RM follow only from a fit with other MSs
            print('PolAlign: sums written to ' + self.h5parm + '.sums.npz, no fit of this MS alone (' + str(e)
                  + ')', flush=True)
            return
        beta = beta_model(fit['psi0'], fill_rm_gaps(times, fit['rm']), self.lam2_sol)
        write_h5parm(self.h5parm, beta, times, self.freqs_sol, self.ant_names, self.ant_positions,
                     self.phase_center, self.feedtype)
        summary = dict(psi0_deg=np.degrees(fit['psi0']), psi0_err_deg=np.degrees(fit['psi0_err']),
                       rm=[None if not np.isfinite(r) else float(r) for r in fit['rm']],
                       rm_err=[None if not np.isfinite(r) else float(r) for r in fit['rm_err']],
                       time=times.tolist(), chi2=fit['chi2'], chi2_free=fit['chi2_free'], nvis=fit['nvis'],
                       sigma2=fit['sigma2'], niter=fit['niter'], feedtype=self.feedtype,
                       err_scale_psi0=float(fit['err_scale_psi0']),
                       err_scale=[float(x) for x in fit['err_scale']], downweighted=float(fit['downweighted']),
                       leakage=[None if not np.isfinite(x) else float(x)
                                for x in leakage_fraction(self.lsum, self.ipow)])
        if fit['track']:
            summary.update(rmrate=self.rmrate, interval_weight=[float(x) for x in fit['interval_weight']],
                           contamination=[None if not np.isfinite(x) else float(x) for x in fit['contamination']],
                           fallback=bool(np.any(fit['fallback'])))
        with open(self.h5parm + '.fit.json', 'w') as f:
            json.dump(summary, f, indent=1)
        rm = fit['rm'][np.isfinite(fit['rm'])]
        print('PolAlign: psi0 = {:.2f} +- {:.2f} deg, RM {:.3f} .. {:.3f} rad/m^2 ({} of {} time blocks), '
              'written to {}'.format(summary['psi0_deg'], summary['psi0_err_deg'], np.min(rm), np.max(rm),
                                     len(rm), self.n_tblock, self.h5parm), flush=True)
        if fit['track']:
            out = np.flatnonzero(fit['valid'] & (fit['interval_weight'] == 0))
            if len(out):
                print('PolAlign: {} time block(s) left out of the fit and bridged by the RM track: {}'.format(
                    len(out), ', '.join(str(int(k)) for k in out)), flush=True)
            if np.any(fit['fallback']):
                print('PolAlign: WARNING the RM track does not follow the polarised signal that is coherent '
                      'over the observation, or all time blocks are dominated by something else: one RM for the '
                      'whole observation', flush=True)
