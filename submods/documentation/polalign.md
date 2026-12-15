# Polarisation-angle and Faraday-rotation alignment (soltype `polalign`)

Soltype `polalign` solves, per Measurement Set, for a rotation of the polarisation angle that is the
same for all antennas:

    beta(t, nu) = psi0(t) + RM(t) lambda^2

It has two uses, which can be combined:

- **Within an observation:** it removes the change of the ionospheric Faraday rotation during the
  observation, which otherwise depolarises Q and U in an image of the full observation (see
  [Within one observation](#within-one-observation)).
- **Between observations:** it puts several observations of one field in the same
  polarisation-angle frame, for joint Stokes Q and U imaging.

There is one rotation measure `RM` per solution interval and one angle offset `psi0` per
observation, or per `psi0` interval with `--polalign-psi0-solint` (see
[Angle-offset interval](#angle-offset-interval)). An observation can be split over several MSs (per
scan, or in frequency); these MSs form a group with one `psi0` (see
[Observations split over several MSs](#observations-split-over-several-mss)). The rotation
describes the ionospheric Faraday rotation, which differs between observations and changes within
one, and any angle offset left by the calibration.

`psi0` and `RM(t)` are measured relative to a model, a Stokes Q/U image of the field made by
facetselfcal, and the absolute frame then fixes their mean (see [Absolute frame](#absolute-frame)).
`polalign` therefore removes differences of the Faraday rotation in time and between observations,
not the absolute ionospheric RM. The soltypes `rotation` and `faradayrotation` solve for a rotation
per antenna against an unpolarised (Stokes I) model: they measure the differential Faraday rotation
between antennas, and cannot see a rotation that is the same for all antennas, because it does not
change unpolarised visibilities. `polalign` measures that common part.

The solutions are merged into the h5parm of the cycle and applied to `CORRECTED_DATA`, like those of
the other soltypes.

## Usage

`polalign` is the last entry of `--soltype-list`. It starts after the Stokes I calibration has
converged, for example:

```bash
facetselfcal.py --soltype-list "['scalarphase','scalarcomplexgain','polalign']" \
    --solint-list "['1min','20min','10min']" --nchan-list "[1,1,1]" \
    --soltypecycles-list "[0,2,3]" --smoothnessconstraint-list "[10.0,50.0,0.0]" \
    --stop 5 obs1.ms obs2.ms obs3.ms
```

Here `polalign` is solved in cycles 3 and 4 (`--stop 5` runs cycles 0 to 4).

The Q/U model is imaged from the data column of the Stokes I imaging, which holds the corrections
of the previous cycles. If `polalign` starts in cycle 0, the Q/U model is made from data without any
self-calibration.

With several observations, the first `polalign` cycle aligns all MSs with each other, using a model
made from one observation (see [Processing](#processing)). The next cycle images all MSs together,
with more S/N, and refines the alignment, so run at least two cycles with `polalign`. With one
observation, the model of the first cycle is made from data that are not yet corrected, and the next
cycle improves it in the same way. The json file and the report show the solutions per cycle: they
converge when the next cycle no longer changes them beyond their errors.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `--polalign-reference` | `mean` | Absolute frame: `mean` or the name of one MS (its group is the reference). See [Absolute frame](#absolute-frame). |
| `--polalign-groups` | `auto` | Which MSs belong to one observation and share `psi0`: `auto`, `ms` (every MS separately) or one label per MS, e.g. `"[0,0,0,1,1]"`. See [Observations split over several MSs](#observations-split-over-several-mss). |
| `--polalign-psi0-solint` | None | Solution interval of `psi0`, in minutes or with a unit (`60min`, `1h`); None gives one `psi0` per group. See [Angle-offset interval](#angle-offset-interval). |
| `--polalign-radius-hpbw` | 0.3 | Radius around the phase centre within which the Q/U model is kept, in units of the half-power beam width (HPBW) of the primary beam. See [Model radius and region](#model-radius-and-region). |
| `--polalign-radius` | None | The same radius in degrees. Cannot be combined with `--polalign-radius-hpbw`. |
| `--polalign-region` | None | DS9 region file; only the Q/U model inside it is kept. |
| `--polalign-rmmax` | 10 | Search range (rad/m²) of the RM difference between data and model. See [Fit](#fit). |
| `--polalign-rmrate` | 0.3 | Standard deviation (rad/m² per hour) of the change of the RM between consecutive solution intervals; 0 fits every interval on its own. See [RM track](#rm-track). |
| `--polalign-phimax` | 100 | Largest \|Faraday depth\| (rad/m²) of the polarised sources the Q/U model represents; sets the number of model channels. See [Model channels](#model-channels). |
| `--polalign-channelsout` | None | Number of output channels of the Q/U model, instead of the number set by `--polalign-phimax`. See [Number of model channels per band](#number-of-model-channels-per-band). |
| `--polalign-imsize` | None | Size in pixels of the Q/U model image; None sets it from the model radius. See [Model image size](#model-image-size). |
| `--auto-polalign` | None | With `--auto` (MeerKAT): add `polalign` automatically, or with `--no-auto-polalign` never. See [In --auto (MeerKAT)](#in---auto-meerkat). |

Entries of the per-soltype lists for `polalign`:

| Option | Use for `polalign` |
| --- | --- |
| `--solint-list` | Time interval of the RM solutions. See [Solution interval](#solution-interval). |
| `--nchan-list` | Number of channels combined per cell of the fit. The frequency dependence is always `psi0 + RM lambda^2`. |
| `--uvmin`, `--uvmax` | uv cut of the solve, as for the other solves (a single value or a per-solve list entry; the telescope default when not set). |
| `--soltypecycles-list` | First cycle of the `polalign` solve. |
| `--smoothnessconstraint-list` | Not used. |

The Q/U model imaging uses `--pixelscale`, `--robust`, `--niter`, `--uvminim` and `--uvmaxim` of
the Stokes I imaging; its size follows from the model radius (see
[Model image size](#model-image-size)). It uses multiscale CLEAN in the cycles in which the Stokes I
imaging does (`--multiscale`, `--multiscale-start`), with `--multiscalescalebias` and at most 4
scales (`--multiscalemaxscales` when smaller): the large scales of a polarised model are poorly
constrained. It also takes `--paralleldeconvolution` and `--parallelgridding` from the Stokes I
imaging.

## Solution interval

The `--solint-list` entry of `polalign` sets the time interval of the RM solutions. The Q/U model
is one image of the full time range (see [Processing](#processing)); the intervals are not imaged
separately. The solve fits the rotation per interval in the visibilities, against that model, with
`psi0` shared by all intervals of a group (or of a `psi0` interval). The S/N of one interval is that
of Q/U images made from the data of that interval alone. The interval therefore needs enough
polarised flux within the model radius for a well-determined rotation, and it should be short
compared with the time over which the ionospheric RM changes. The shortest usable interval depends on
the polarised flux within the model radius, the noise, and the λ² span of the band (a wider span
determines the RM better):

- A field with several bright polarised sources within the radius supports short intervals, which
  follow the changes of the ionospheric RM during the observation.
- With a single, weak polarised source (for example the alignment source of a LOFAR long-baseline
  field) the interval may have to be the full observation. That gives one `psi0` and one RM per
  observation: the observations are aligned, but changes within an observation are not corrected.

The RM errors in the json file and the report show whether an interval is long enough: when they are
comparable to the RM changes between intervals, lengthen the interval.

## Within one observation

`polalign` also works with a single observation (one MS, or one group). The Q/U model is then the
image of all its data, the solve measures the rotation of every solution interval relative to that
time average, and the absolute frame (see [Absolute frame](#absolute-frame)) sets the angle offset
and the time-averaged RM of the observation to zero. What is applied is the change of the RM during
the observation, `RM(t)` minus its time average, and with `--polalign-psi0-solint` the drift of the
angle offset around its mean. With several observations the same correction is made within each of
them, in addition to their alignment.

A changing ionospheric RM rotates the polarisation angle during the observation, so Q and U from
different times partly cancel in an image of the full observation. This depolarisation grows with
λ² and with the RM change. After the correction all solution intervals are in the frame of the time
average, which restores the polarised flux. The time-averaged ionospheric RM and the mean angle
offset stay in the data: the absolute angle needs a correction of the ionospheric RM or a
polarisation calibrator. Changes faster than the solution interval stay as well.

The model of the first `polalign` cycle comes from data that are not yet corrected, so it is
somewhat depolarised itself. That lowers the S/N of the solve but does not bias it; the model of the
next cycle comes from corrected data. A solution interval shorter than the observation is needed:
with one interval for the whole observation there is nothing to correct, and the run stops at the
start (see [Requirements](#requirements)).

## Observations split over several MSs

The MSs of one observation share its calibration, so they share `psi0`; the MSs of one group are
fitted together. `--polalign-groups auto` puts MSs in one group when the first row of their
`OBSERVATION` table has the same telescope, project, observer and schedule (and, for LOFAR, the same
observation ID) and their data are at most 6 hours apart. With `ms` every MS is its own group; a list
with one label per MS (in the order of the MSs on the command line) sets the groups directly. The log
lists the groups at the start of every `polalign` solve.

The RM is solved per solution interval of each MS: intervals never span the gap between two MSs, so
an MS shorter than the solution interval gets one RM of its own. MSs of a group that cover the same
time (an observation split in frequency) share the RM of each interval, because they see the same
ionosphere at the same time; their intervals are matched by time. Solved separately, the `psi0` and
RM of a narrow-band or short MS would be poorly separated; solved together, the full λ² range of all
bands constrains the RM.

Fitting a group gives the same solutions as fitting one MS that holds all of its data, provided the
solution intervals coincide.

## Angle-offset interval

`psi0` is constant per group by default. An angle offset that changes during the observation (for
example from a calibration error that depends on the parallactic angle) is then partly absorbed in
the RM: a change of `psi0` by d becomes an RM change of about d divided by the mean λ² of the band,
with an error that grows towards the band edges. With `--polalign-psi0-solint` each group is split
into intervals of about this length, with equal amounts of data, each with its own `psi0`; the RM
intervals stay as set by `--solint-list`.

Within one RM interval `psi0` and RM are strongly correlated (`psi0` is the angle extrapolated to
λ² = 0), so the `psi0` interval should contain several RM intervals. A free `psi0` also absorbs any
frequency-independent rotation of the data relative to the model in that interval; with little
polarised flux, keep one `psi0` per group. The `psi0` panel of the solution plot and the `psi0`
range in the report show the drift.

## In --auto (MeerKAT)

With `--auto`, direction-independent MeerKAT selfcal (not `--bandpass`) adds `polalign` as the last
solve when the data are `--meerkatcal` outputs with a calibrated polarisation angle. `--no-auto-polalign`
switches this off.

**Conditions.** For every MS:

- the keyword `MEERKATCAL_APPLIED` lists the cross-hand phase table of the angle stage
  (`meerkatcal_polcal_xfsolve.h5`, from a polarisation calibrator, the noise diode or null-V). It is
  absent for the standard and leakage levels and when the angle stage found no usable solution;
- `MEERKATCAL_FRAME` is `sky`, and the MS has all four correlations;

and for the run:

- polalign would change the data (see [Requirements](#requirements));
- S-band: more than one observation (see below);
- the data do not contain a polalign correction yet (keyword `POLALIGN_APPLIED`, see below), and no
  `--preapplyH5-list` file contains polalign solutions;
- the Stokes I image (`--imsize` times `--pixelscale`) covers the model radius (0.3 HPBW). A smaller
  field (a small `--imsize`, or an extracted field) is usually a compact target for which the
  polarised model would be cut off.

Giving `--auto-polalign` skips the last two checks. The log says why `polalign` was not added.

**Settings.** The other `polalign` options keep their defaults (radius 0.3 HPBW, one `psi0` per
observation, `--polalign-rmmax` 10, `--polalign-phimax` 100):

| Band | `--solint-list` entry | Model channels |
| --- | --- | --- |
| UHF (below 1 GHz) | 10min | 35 |
| L (1–1.7 GHz) | 20min | 16 |
| S (1.7 GHz and above) | longer than the longest MS: one RM per MS | 2 |

At S-band the change of the ionospheric RM during an observation rotates the angle by less than
about a degree (λ² ≈ 0.01 m²), so `polalign` only aligns observations with each other: one `psi0`
and one RM per MS. With one observation that changes nothing, and `polalign` is not added.

**Cycles.** `polalign` is solved in the last two cycles: the first images the model from one
observation, the second from all (see [Usage](#usage)). With the default `--stop` of 3 these are
cycles 1 and 2. `--stop` can change during the run: high dynamic range MeerKAT data raise it to 6, and
a `misc/stop` request can set it. Before every solve, until `polalign` has been solved once, its
first cycle is set again to `--stop` minus 2 (at least cycle 1); with high dynamic range data
`polalign` is therefore solved in cycles 4 and 5.

**Once per data.** A run on data that already contain a polalign correction does not add it again,
for example `--auto` on the MS extracted after a `--DDE` run, whose field is also much smaller. The
main-table keyword `POLALIGN_APPLIED` marks such MSs:

- `--remove-outside-center` writes it on the extracted MS when the extracted data contain polalign
  solutions: from `CORRECTED_DATA` (direction-independent run), from the applied direction-dependent
  solutions, or from `DATA` of an MS that has the keyword;
- `--preapplyH5-list` writes it when the pre-applied h5parm contains polalign solutions. The merged
  h5parms of facetselfcal carry the root attribute `polalign` when they do (solved in that cycle, or
  pre-applied);
- DP3 copies main-table keywords, so averaged and copied MSs keep it.

The input MS of a run is not marked: `polalign` goes into `CORRECTED_DATA`, not into `DATA`. An MS
made by hand from `CORRECTED_DATA` (with DP3, for example) has no mark; use `--no-auto-polalign` for
such data.

## Requirements

Checked at the start of the run:

- `polalign` occurs once in `--soltype-list`, as the last entry;
- direction-independent calibration: no `--DDE`;
- no `--stack`, `--docircular` or `--dolinear`;
- all four correlations in every MS, linear (XX, XY, YX, YY) or circular (RR, RL, LR, LL);
- data in the sky frame (leakage and cross-hand phase calibrated, parallactic angle corrected). For
  MSs with the keyword `MEERKATCAL_FRAME` (made by `--meerkatcal`) its value must be `sky`.
- more than one group, or more than one RM solution interval: with one group that gives a single
  RM (one interval per MS, and MSs that cover the same time) the absolute frame sets the angle offset
  and the RM to zero, so the solutions would not change the data.

## Processing

Each cycle in which `polalign` is solved processes all MSs together:

1. **Q/U model.** WSClean images Stokes Q and U (`-pol QU -join-polarizations -join-channels
   -squared-channel-joining`) on one channel grid for all MSs (see
   [Model channels](#model-channels)). CLEAN finds its peaks in the sum of the squared Q and U
   images of all channels. Each component has its own value in every channel; its spectrum is not
   fitted, so the model is not restricted to Faraday-thin sources.
   - The first `polalign` cycle images one group, the MSs of one observation: the group of the
     `--polalign-reference` MS, or of the first MS with `mean`. Imaging MSs of different, not yet
     aligned observations together would mix their angles and depolarise the model.
   - Later cycles image all MSs, from the data column of the Stokes I imaging. That column contains
     the alignment of the previous cycle.

   The model is not corrected for the primary beam and is predicted without it.
2. **Model selection.** Model pixels outside the radius and/or region are set to zero (see
   [Model radius and region](#model-radius-and-region)), and so are pixels without a model (an
   output channel without unflagged data).
3. **Predict.** The Q/U model, with zero Stokes I and V, is predicted into the scratch column
   `MODEL_POLALIGN` of each MS. This column is corrupted with the solutions solved earlier in the
   same cycle, as the model of the other soltypes is. When the run compresses its model columns
   with Sisco (`--modelstoragemanager`), `MODEL_POLALIGN` is stored with Sisco in its full mode
   (all four correlations; the Stokes I and diagonal modes would drop the polarised signal).
   Sisco is lossless, so the solutions do not change; the column takes several times less disk
   space, and the predict, the corruption and the solve take somewhat longer.
4. **Solve.** The PolAlign DP3 step (`submods/polalign.py`) compares `DATA` with `MODEL_POLALIGN`
   and collects, per solution cell, the sums of the least-squares fit of the rotation
   (`submods/polalign_fit.py`). The data pass through unchanged. Channels outside the frequency
   range of the imaged MSs are left out: there the predict extends the outermost model channel,
   which is wrong for sources with a large intrinsic RM. The solutions at those frequencies follow
   from the fitted `psi0 + RM lambda^2`. The scratch column is removed after the solve.
5. **Fit.** For each group, `psi0` and `RM(t)` are fitted to the sums of its MSs (see [Fit](#fit)).
   A solution interval without enough data gets an RM (and `psi0`) interpolated in time from its
   neighbours.
6. **Frame and output.** The absolute frame is fixed over all groups (see
   [Absolute frame](#absolute-frame)) and one h5parm per MS is written: a `rotation000` table for a
   linear MS, a `phase000` table with RR = +beta and LL = −beta for a circular MS.
   The solution of an interval is written at the centre of its time slots, and the intervals differ
   in length by at most one slot, so DP3 applycal (nearest in time) applies each solution to the
   slots it was solved on. The h5parm is merged with those of the other soltypes on the time grid of
   the MS, or with `--reduce-h5size` on the times of that grid where the solutions change, which
   gives every slot the same solutions; the merged rotation keeps every MS channel.

## Fit

The fit maximises the least-squares objective of all visibilities of a group over `psi0` (one per
group, or one per `psi0` interval) and `RM(t)` (one per solution interval), starting from a grid
search in RM over ±`--polalign-rmmax`. With more than one solution interval per group the intervals
are fitted together as one RM track (see [RM track](#rm-track)).

**Search range.** `--polalign-rmmax` sets the range of the starting grid (step `0.1 π / Δλ²`, with
Δλ² the λ² span of the band); the fit itself is not bounded by it. The default of 10 rad/m² covers
the differences of the ionospheric RM between observations, which are usually a few rad/m². The RM
response of the band is about `2√3 / Δλ²` wide: hundreds of rad/m² at GHz frequencies, where the
range hardly matters, and about 1 rad/m² for LOFAR HBA. A wide range contains other peaks of the RM
spectrum, for example the image of the instrumental leakage near the RM that undoes the ionospheric
rotation; the RM track keeps the intervals of an observation from jumping to them, so the range
does not have to be narrowed to exclude them. The solve cells (MS channels times the `--nchan-list` entry)
must be narrow in λ²: an RM of `π / δλ²` (δλ² the cell width) cannot be told apart from RM 0 across
regularly spaced cells, and within a cell an RM rotates the angle by `2 RM δλ²`. At low frequencies
with averaged channels (LOFAR LBA) these limits come within the search range; the run then warns at
the start.

**Robust weighting.** The frequency blocks of the solve are combined into 24 groups of equal width in
frequency. For every (interval, group) the angle residual with respect to `psi0 + RM(t) lambda^2` is
divided by its expected noise. Groups far from the fit are down-weighted with Tukey's biweight (cut-off
4.685 times the robust scatter of all standardised residuals) and the fit is repeated, up to five
times. This removes RFI that affects part of the band in some intervals, and frequency ranges whose
angle does not follow `psi0 + RM lambda^2` (for example from a different calibration of the
observations in that range). With Gaussian noise alone about 10% of the weight is removed.

**Uncertainties.** The uncertainties follow from the noise of the visibilities, raised by the
scatter of the group residuals when it exceeds that noise: per interval for `RM(t)`, over the
intervals of each `psi0` for `psi0`. The factor (the error scale) is 1 when `psi0 + RM lambda^2` describes the data
down to the noise; well above 1 means structure in frequency that the model does not describe, which
then enters the uncertainties.

### RM track

With more than one solution interval per group, `RM(t)` is fitted as one track per group: the
intervals of all MSs of the group in time order, with gaps between them where the MSs or the data
have gaps. The fit maximises the likelihood of the visibilities times a random-walk prior on the RM:
between consecutive intervals the RM changes with standard deviation `--polalign-rmrate` times the
time between their centres (in hours). This has three effects:

- **Lobes.** With `psi0` shared by the intervals, the RM spectrum of one interval has side lobes every
  `π / ⟨λ²⟩` (about 0.65 rad/m² for LOFAR HBA, ⟨λ²⟩ the mean λ²) that can be nearly as high as the
  main lobe. At low S/N a single interval can prefer a side lobe; with the prior a jump of one lobe
  costs more than such an interval gains, unless its neighbours agree with it.
- **Noise.** Intervals with little signal borrow from their neighbours; well-determined intervals are
  hardly changed. The uncertainties are those of the posterior (data and prior).
- **Other peaks.** A peak of the RM spectrum far from the track (more than 2 resolutions `π / Δλ²`
  away) is not followed. For every interval the strongest such peak is compared with the spectrum at
  the track (the *contamination index*, both with `psi0` free). An interval whose index lies
  significantly (3σ) above 1 is dominated by something other than the model, for example
  instrumental leakage at low elevation. It is not used to choose the track. After the fit it gets
  back its full weight if its own RM (the RM that fits it best near the track, with `psi0` fixed)
  agrees with the track predicted from the other intervals.

The track is started on the grid by the maximum of the joint posterior over all intervals (Viterbi),
with `psi0` from the sum of all intervals: a contamination whose phase changes in time averages out
in that sum, while the polarised sources of the model add up. The fit then refines `psi0` and all RMs
together.

**Interval weights.** Every interval is compared with the prediction of the track from all other
intervals (forward and backward), in units of its uncertainty. Intervals far from it are
down-weighted with Tukey's biweight (the same cut-off as the frequency groups, on the robust scatter
of these differences, at least 1) and the fit is repeated. An interval with zero weight is bridged by
the prior from its neighbours, also at the start or the end of an observation. This removes, for
example, an interval with RFI in the whole band.

**Fallback.** When no interval of a track is free of contamination, or the sum of all intervals
peaks at an RM more than 2 resolutions outside the range of the track, the intervals do not follow
the polarised signal that is coherent over the observation. The track then gets one RM for the
whole observation and the log shows a warning.

**`--polalign-rmrate`.** The default of 0.3 rad/m² per hour is well above the usual drift of the
ionospheric RM between solution intervals of 15 to 60 minutes, so real changes are followed. Larger
values approach independent intervals; with 0 every interval is fitted on its own (and the
contamination index and interval weights are not computed). Where the side lobes are far apart in
RM (higher frequencies, a wide λ² span) the prior only smooths the RM. With one interval per group
it is not used.

**Leakage.** The solve also measures, per interval, the Stokes I leakage into Q + iU at Faraday
depth 0 of the corrected data: `|Σ w (P I*)| / Σ w |I|²` with `P = Q + iU`, summed over the cells of
the interval. It is a diagnostic only. It is not subtracted, and is not used in the fit; leakage
that varies with time (with elevation, or in a period of poor calibration) often comes with a high
contamination index.

## Model channels

The output channels of the Q/U model are equally spaced in λ² over the frequency range of all MSs,
so MSs with different channel layouts get the same model channels. Their number is

    n = ceil(2 * phimax * (lambda^2_max - lambda^2_min))

with `phimax` from `--polalign-phimax`. Each division between model channels is moved to the
nearest boundary between MS channels (of any of the MSs), and divisions that then coincide are
dropped. Where these λ² steps are narrower than the MS channels (at low frequencies, or with a large
`phimax`) every MS channel is a model channel of its own, so the MS channels set the Faraday depths
the model represents. In a channel of the full width a source
at Faraday depth `phimax` depolarises by 4%. The width of the model channels does not bias the
fitted rotation; it lowers the S/N of the solve for sources at larger Faraday depths. The number of
channels is proportional to the λ² span, so it grows quickly towards low frequencies; at low
frequencies it is usually set by the number of MS channels.

WSClean refuses an output channel without data, in imaging and in a predict. A model channel needs
data of one MS only:
- The imaging uses the model channels that hold channels of the imaged MSs, with the divisions
  between them. In the first `polalign` cycle these are the channels of one observation.
- The predict into each MS uses the model channels that hold its own channels, renumbered from 0,
  with `-channels-out` and the division frequencies of that MS. An MS with a smaller band (for
  example 100 of the 125 channels of another observation) is predicted with fewer output channels,
  each with the model of its own frequencies. A model channel that was not imaged (outside the band
  of the imaged MSs) takes the nearest imaged channel; the solve leaves those frequencies out.

### Number of model channels per band

The number of channels follows from the frequency range of the MSs alone. For common bands with the
default `--polalign-phimax 100` (n for `--polalign-phimax 20` in brackets), before the divisions are
moved to the MS channel boundaries (which can lower n to the number of MS channels):

| Telescope and band | Frequency range (MHz) | λ² span (m²) | n, `phimax` 100 (20) |
|---|---|---|---|
| MeerKAT UHF | 544–1088 | 0.228 | 46 (10) |
| MeerKAT L | 856–1712 | 0.092 | 19 (4) |
| MeerKAT S, one 875 MHz sub-band | 1750–2625 (S0) to 2625–3500 (S4) | 0.016–0.006 | 4–2 (1) |
| VLA P | 224–480 | 1.40 | 281 (57) |
| VLA L | 1000–2000 | 0.067 | 14 (3) |
| VLA S | 2000–4000 | 0.017 | 4 (1) |
| VLA C and higher | 4000–8000 | 0.004 | 1 (1) |
| ATCA 16 cm | 1100–3100 | 0.065 | 13 (3) |
| uGMRT band 2 | 120–250 | 4.80 | 961 (193) |
| uGMRT band 3 | 250–500 | 1.08 | 216 (44) |
| uGMRT band 4 | 550–850 | 0.173 | 35 (7) |
| uGMRT band 5 | 1050–1450 | 0.039 | 8 (2) |
| LOFAR HBA | 120–168 | 3.06 | 612 (123) |
| LOFAR HBA | 110–190 | 4.94 | 988 (198) |
| LOFAR LBA | 42–66 | 30.3 | 6064 (1213) |

A narrower band in the MSs gives proportionally fewer channels (the λ² span of the band sets n).

- **Up to about 20 channels** (MeerKAT L and S, VLA L and higher, ATCA 16 cm, uGMRT band 5). With
  one channel the model is a single Q/U image without a spectrum: the polarisation angle of a
  source at `phimax` changes by at most 0.5 rad over the band.
- **Tens of channels** (MeerKAT UHF, uGMRT band 4).
- **Hundreds of channels** (LOFAR HBA, VLA P, uGMRT bands 2 and 3) at the default `phimax`, often
  more than the MS has after averaging, so the number of MS channels sets it.
- **Thousands of channels** (LOFAR LBA) at the default `phimax`; the number of MS channels sets it.

WSClean keeps Q and U images for every output channel, so memory use and deconvolution time grow
with n × the number of image pixels. When that is too much, use a lower `--polalign-phimax` or
set the number directly with `--polalign-channelsout`. `phimax` only has to exceed the |RM| of the
polarised sources that carry the solve; for a field with one polarised source (LOFAR long
baselines, for example), that is the |RM| of that source: for a source at
|RM| = 20 rad/m², `--polalign-phimax 30` gives 184 channels over 120–168 MHz. A source above
`phimax` stays in the model, but depolarises within the model channels and adds little to the
solve.

## Model radius and region

Away from the pointing centre the primary beam adds instrumental polarisation that depends on the
parallactic angle, so it differs between observations. A rotation common to all antennas cannot
correct it, and sources with much of it pull the solution. Such sources are left out of the model.
They stay in the data, where they add noise to the solve but no bias.

The model is kept:

| Options given | Model kept |
| --- | --- |
| none | within 0.3 HPBW |
| `--polalign-radius-hpbw` or `--polalign-radius` | within that radius |
| `--polalign-region` only | inside the region |
| `--polalign-region` and a radius option | inside the region and within the radius |

The instrumental polarisation grows with the distance from the centre in units of the HPBW, so a
radius in HPBW suits every band and telescope. The HPBW is the approximate primary-beam width that
facetselfcal uses for MeerKAT, the VLA, the GMRT and ASKAP, at the central frequency of each MS;
with several MSs the smallest is used. Other telescopes, LOFAR and ATCA among them, get an HPBW of
1 degree, so their default radius is 0.3 degree whatever their primary beam. For a LOFAR
long-baseline field, where the polarised sources used are usually close to the phase centre, that
can be enough. It is much less than 0.3 HPBW for a LOFAR field imaged with the Dutch stations, and
more than 0.3 HPBW for ATCA, whose HPBW is below 1 degree: give `--polalign-radius` in degrees for
these. A larger radius gives more polarised flux (more S/N) and more instrumental polarisation in
the model.

## Model image size

The model outside the radius is set to zero, so the Q/U image only has to cover the model circle.
Its size is the model diameter plus a 25% margin, at the pixel scale of the Stokes I image
(`--pixelscale`), at most `--imsize`; with `--polalign-region` and no radius option it is `--imsize`.
`--polalign-imsize` sets it directly; a size that does not cover the radius cuts off the model (the
log then warns). WSClean keeps Q and U images for every model channel, so the image size sets most of
the memory use and the deconvolution time of the model imaging. `--paralleldeconvolution` is used only
when it is at most half the Q/U image size.

Polarised sources outside the Q/U image stay in the data; their sidelobes add noise to the model
image, as the sources outside the radius add noise to the solve.

Examples with the MeerKAT `--auto` pixel scales and bands (radius 0.3 HPBW at the central frequency):

| Band | Pixel scale | Model radius | Q/U image |
| --- | --- | --- | --- |
| UHF, 595–1049 MHz | 1.8″ | 0.52° | 2624 px |
| L, 906–1655 MHz | 1.0″ | 0.34° | 3032 px |
| S1, 2046–2773 MHz | 0.5″ | 0.18° | 3222 px |

## Absolute frame

The solve measures the rotation of each MS relative to the model. A rotation
`psi_c + RM_c lambda^2` of all MSs and the model together leaves the fit unchanged, so the data do
not determine it. `--polalign-reference` sets it:

- `mean`: the error-weighted mean of the angle offsets, and of the time-averaged RMs, of all groups
  is zero.
- the name of one MS: the angle offset and the time-averaged RM of its group are zero.

With `psi0` intervals, the angle offset of a group is the error-weighted mean over its intervals.
Every MS is solved, the reference included, so the RM variations within each observation are
removed. The time-averaged ionospheric RM of the reference (or the mean over all groups) stays in the
data: polalign aligns the observations with each other, not with the absolute sky frame. When the
absolute polarisation angle of one observation is known to be right (for example from its
polarisation calibrator), that observation is the natural reference.

## Output

| File | Content |
| --- | --- |
| `polalign/polalign_model_selfcalcycleNNN-*` | Q/U model images (Stokes I and V zero). |
| `polalign/polalign_selfcalcycleNNN.json` | Solutions, errors and fit statistics (see below). |
| `solution_plots_<ms>/polalign<N>_selfcalcycleNNN_nolosoto.png` | RM(t), `psi0`(t) and the rotation at the band edges. |
| `solution_plots_<ms>/polalign<N>_selfcalcycleNNN_lambda2_nolosoto.png` | Measured rotation against λ² per interval and frequency group, with the fit; down-weighted groups open. |
| `solution_plots_<ms>/polalign<N>_selfcalcycleNNN_weights_nolosoto.png` | Robust weights per interval and frequency group, and the mean angle residual per group. |
| `solution_plots_<ms>/polalign<N>_selfcalcycleNNN_quality_nolosoto.png` | With an RM track: the leakage at Faraday depth 0, the contamination index and the interval weight per interval. |

The json file contains:

- the frame offsets and the `psi0` interval (`psi0_solint_s`);
- per MS:
  - its `group`;
  - `psi0` and its error (the mean over its `psi0` intervals);
  - `psi0` per solution interval (`psi0_t_deg`, `psi0_err_t_deg`) and the number of `psi0`
    intervals of its group (`n_psi0`);
  - the time-averaged RM and its error, and the RM and its error per interval;
  - the error scales (`err_scale_psi0`, and `err_scale` per interval);
  - the fraction of the weight removed by the robust fit (`downweighted`);
  - the χ² of the fit relative to a free angle per cell;
  - the leakage at Faraday depth 0 per interval (`leakage`, a fraction);
  - with an RM track: `rmrate`, and per interval the weight (`interval_weight`), the contamination
    index (`contamination`) and whether it is significantly above 1 (`contaminated`), the RM of the
    interval on its own (`rm_own`), its difference from the track predicted by the other intervals
    in units of its uncertainty (`innovation`), and whether the track fell back to one RM
    (`fallback`);
- per group (`groups`): its MSs, `psi0` per `psi0` interval and their mean, and the time-averaged
  RM.

The log shows the groups, `psi0` and the mean RM; per MS the median and highest leakage, the time
ranges of contaminated intervals and of intervals left out of the fit, and a warning when a track
fell back to one RM. In the RM(t) plot, intervals left out of the fit are open symbols, with a red
cross at their own RM.

To check the alignment independently, compare RM synthesis of the corrected data of the observations
on the frequency range they all cover. For a source that is not Faraday-thin (several components or
a gradient within the region), the Faraday depth and angle of the peak depend on the λ² coverage,
so observations with different bands show different values even when they are aligned. The solve
compares data and model channel by channel and is not affected.

The HTML report shows these numbers per cycle and the plots of the latest cycle in the section
*Polarisation-angle alignment* of the calibration page. Its settings table has an *RM track* row
with `--polalign-rmrate`, the number of intervals left out of the fit, and the MSs whose track fell
back to one RM.

## Limitations

- The rotation is the same for all antennas and directions. Differential Faraday rotation between
  stations and direction-dependent instrumental polarisation are not modelled.
- Stokes I leakage into Q and U that is left after calibration is not in the model. Where polarised
  sources are also bright in Stokes I, it adds a small bias. The solve reports it (see
  [RM track](#rm-track)) but does not correct it.
- The RM track assumes that the RM changes smoothly between intervals. A change much faster than
  `--polalign-rmrate` per hour is smoothed; raise `--polalign-rmrate` or use 0 for such data.
- The solve needs enough polarised flux within the model radius (see
  [Solution interval](#solution-interval)).
- `psi0` is constant per group, or per `psi0` interval: faster changes of the angle offset are
  absorbed in the RM (see [Angle-offset interval](#angle-offset-interval)).
- Changes of the ionospheric RM faster than the solution interval are not corrected (see
  [Within one observation](#within-one-observation)).
- Sources with |Faraday depth| above `--polalign-phimax` depolarise within a model channel and add
  little to the solve. For fields with such sources, raise `--polalign-phimax`.
