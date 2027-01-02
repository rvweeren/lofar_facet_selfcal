# uGMRT data: `--gmrtcal` and self-calibration with `--auto`

Two commands take a uGMRT observation from the imported Measurement Set (MS) to a
direction-independent (DI) self-calibrated image:

```bash
# 1. bandpass and flux scale from the calibrators: one calibrated MS per target
mkdir cal_run; cd cal_run
facetselfcal.py --gmrtcal /path/to/observation.ms

# 2. DI self-calibration of a target, in a new directory
mkdir ../DI_TARGET; cd ../DI_TARGET
facetselfcal.py --auto -i TARGET ../cal_run/targets/TARGET_20250131_band3.ms
```

Run both in the [FLoCs](https://tikk3r.github.io/flocs/) container. Each step needs its own run
directory: facetselfcal refuses to use one directory for two run modes.

Contents:
[what `--gmrtcal` does](#what---gmrtcal-does) |
[input](#input) |
[options](#options) |
[field roles](#field-roles) |
[flux calibrators](#flux-calibrators-and-their-models) |
[stages](#stages-and-products) |
[checking the result](#checking-the-result) |
[restarting](#restarting) |
[weights](#weights) |
[phase calibrator](#phase-calibrator) |
[self-calibration](#next-step-di-self-calibration) |
[troubleshooting](#troubleshooting)

## What `--gmrtcal` does

- It finds the band and the role of each field (flux calibrator, phase calibrator, target).
- It selects the usable part of the band, and finds antennas without signal and interference.
- It derives the bandpass and the flux scale from all scans of the flux calibrators.
- It applies these to the targets, flags interference, and writes one MS per target.

What it does not do:

- **No polarisation calibration.** Only the parallel hands are calibrated (RR and LL, or XX and YY). If
  the data have cross-hands, they get the parallel-hand gains and nothing else. Do not use them for
  polarisation. If the data have only two correlations, the cross-hands in the output are filled with
  noise, because other steps need four correlations.
- **No data from before the upgrade.** The data must come from the upgraded GMRT (uGMRT), from the wide-band
  backend (GWB) or the narrow-band backend (GSB, 33 MHz bandwidth). Older data were not tested. Data with less than
  30 MHz bandwidth are refused.
- **The input MS is never modified.** All work is done on copies.

## Input

The input is **one** MS with all fields of the observation, calibrators and targets, as made by the
CASA task `importgmrt`. It must have one spectral window. Do not split it by source and do not run
`fixuGMRT_revised.py` on it: `--gmrtcal` splits the scans and repairs their metadata itself (channel
order, antenna positions, missing correlations).

To make this MS from a UVFITS file, use `importgmrt` in CASA, or from Python in the container:

```python
from facetselfcal.main import *
gmrt_uvfits2ms('observation.UVFITS', 'observation.ms')
```

If you have LTA files, convert them to UVFITS first. See the
[wiki page](https://github.com/rvweeren/lofar_facet_selfcal/wiki/uGMRT-processing).

**Disk space:** the scans in `cal/` are not compressed. The MSs in `targets/` are Dysco compressed after the
flagging (`--dysco=False` keeps them uncompressed, `--dysco-databitrate` sets the number of bits). Flagged
visibilities are not kept in a compressed MS, and it has one weight for all correlations. All MSs have four
correlations. While a target is processed there are temporary, uncompressed copies of its scans, so keep
room for at least twice the uncompressed size of the largest target.

## Options

All options are optional. Lists need quotes on the command line.

| Option | Default | Description |
| --- | --- | --- |
| `--gmrtcal-fluxcal` | from the positions | Flux calibrator field(s), for example `"['3C48','3C147']"`. They are also the bandpass calibrators. |
| `--gmrtcal-phasecal` | from the positions | Phase calibrator field(s). |
| `--gmrtcal-targets` | all other fields | Target field(s). |
| `--gmrtcal-freqrange` | a standard range (bands 3 and 4), or from the data | Lowest and highest frequency to use, in MHz, for example `"[310,480]"`. |
| `--gmrtcal-flag-antennas` | none | Antennas to flag in all fields, for example `"['E04','W03']"`. |
| `--gmrtcal-quack` | 10 | Seconds to flag at the start of every scan, rounded up to whole time slots. 0 flags nothing. |
| `--gmrtcal-chanwidth` | 98 (bands 2 and 3), 196 (bands 4 and 5) | Maximum channel width (kHz) of the target MSs. See [Averaging in frequency](#averaging-in-frequency). 0 keeps the channels of the input MS. |
| `--gmrtcal-transfer` | `none` | Phase calibrator gains to apply to the targets: `none`, `amplitude` or `full`. See [Phase calibrator](#phase-calibrator). |
| `--gmrtcal-stopafter` | none | Stop after the stage `discover`, `prepare`, `fluxcal` or `phasecal`. |
| `--refant` | from the data | Reference antenna for all solves. By default facetselfcal chooses one with little flagged data. |

`--gmrtcal` cannot be combined with `--DDE`, `--bandpass`, `--meerkatcal` or `--vlacal`.

## Field roles

uGMRT data have no usable calibrator codes, so the roles are found from the field positions
(within 0.02 degrees):

| Role | Rule |
| --- | --- |
| Flux calibrator | The field is at the position of 3C48, 3C138, 3C147, 3C196, 3C286 or 3C380. |
| Phase calibrator | The field is at the position of another source in the VLA calibrator list, and the median length of the visits is at most 17 minutes. |
| Target | All other fields. |
| Not used | 3C295 (there is no model for it), and 3C138 if the data go below 200 MHz (its flux density model is not valid there). |

A visit is the uninterrupted time on a field. A source in the VLA calibrator list with longer visits
is treated as a target, with a warning.

The roles are printed at the start of the run. A made-up example:

```
uGMRT band 3: 300.0-500.0 MHz, 2048 channels, correlations RR,LL
  3C48           fluxcal     0.25 h, 1 scan(s), visits of 15 min, elevation 62-62 deg
  PCAL           phasecal    1.00 h, 12 scan(s), visits of 5 min, elevation 31-74 deg, calibrator 1234+567
  TARGET         targets     5.50 h, 11 scan(s), visits of 30 min, elevation 30-75 deg, phase calibrator PCAL
```

**Check this table before you use the results.** You can look at it without starting the calibration:

```bash
facetselfcal.py --gmrtcal --gmrtcal-stopafter discover observation.ms
```

If a role is wrong, set it with `--gmrtcal-fluxcal`, `--gmrtcal-phasecal` or `--gmrtcal-targets`. An
option replaces the automatic choice for that role only: the fields that you name get the role, and
other fields that would have had it are not used. A field given with `--gmrtcal-fluxcal` must still be
one of the sources with a model.

There is also a warning for a target with less than 20% of the observing time of the longest target.
It may be a calibrator that was not recognised.

## Flux calibrators and their models

The flux density scale is that of Perley & Butler (2017). For 3C48, 3C138 and 3C147, which vary slowly,
the coefficients nearest in time to the observation are used. The models include the structure of the
source.

All flux calibrator scans are used and combined into one bandpass. Two models have limits:

- **3C196:** the source structure is that at 150 MHz.
- **3C380:** the source structure is that at 150 and 650 MHz.

These two models are less accurate at other frequencies, on baselines that resolve the source. Prefer
the other calibrators if there is a choice, for example
`--gmrtcal-fluxcal "['3C286']"` for an observation with 3C286 and 3C380.

## Stages and products

| Stage | What it does | Main products |
| --- | --- | --- |
| `discover` | Finds the band, the correlations and the field roles. | `misc/gmrtcal_discovery.json` |
| `prepare` | Splits the flux calibrator scans, selects the channels and flags. | `cal/<field>.scanNNN.ms`, `plots/gmrtcal_flags_<field>.scanNNN.png` |
| `fluxcal` | Solves for the bandpass and the flux scale. | `h5_solutions/gmrtcal_bandpass.h5`, `plots/gmrtcal_bandpass.png`, and plots per scan |
| `phasecal` | Solves for the gains of the phase calibrators. Only with `--gmrtcal-transfer amplitude` or `full`, or `--gmrtcal-stopafter phasecal`. | `h5_solutions/gmrtcal_transfer_<amplitude,phase>_<field>.h5`, plots with the same names |
| `targets` | Applies the solutions, flags, and joins the scans. | `targets/<target>_<date>_band<N>.ms`, `plots/gmrtcal_flags_<target>_<date>_band<N>.png` |

In file names, characters other than letters, digits, `+`, `-` and `_` are replaced by `_`. `<date>` is the date of
the first scan of the observation (for example 20250131), and `<N>` the uGMRT band.

### `prepare`

- **Frequency range.** Band 3 uses 307.4-482.4 MHz and band 4 uses 558.0-723.6 MHz. Observations on
  different days then have the same range, and separate images of them the same output channels
  (`-channels-out` in WSClean). `--gmrtcal` checks this range with the smoothed amplitude of the flux
  calibrators, which must be at least 0.3 times its median over the band. If it is lower at an edge of the
  range, only the channels with a good amplitude are used and there is a warning. This is also done, without
  a warning, for the other bands and for data that do not cover the standard range; the outer 3% on each side
  is then left out. The number of channels is a multiple of 32, so that the data can be averaged later. The
  same channels are used for the targets.
- **Antennas without signal.** For each scan, an antenna is flagged if its signal is not coherent from
  one time slot to the next, or if its amplitude is below 0.2 times that of a typical antenna. If one
  hand is bad, both are flagged. An antenna that is bad in one scan can still get a bandpass from
  another scan.
- **Interference.** Frequency ranges with strong interference are found in the data, per scan and per
  baseline. There is no fixed list of bad frequencies. If more than 40% of the baselines are
  affected, the range is flagged for all baselines. AOFlagger runs after this.
- The start of the scan, exact zeros and shadowed antennas are flagged too.

### `fluxcal`

Each scan is calibrated in three cycles. A cycle solves for a phase per time slot, and then for one
complex gain per channel over the scan. After the first and the second cycle, outliers in the data minus
the model are flagged.

The scans are then combined. The phase offset and the delay between scans are taken out first, because
they change during an observation. In the combined bandpass:

- solutions in isolated channels, with hardly any solutions around them, are flagged;
- gaps up to 12 MHz are filled by interpolation, per antenna and polarisation. A gap is only filled if
  there are enough solutions on both sides. Structure in the bandpass that is narrower than the gap is
  not recovered.

### `targets`

The bandpass is applied to all scans of a target. Antennas and channels without a solution are flagged.
Then the interference is flagged, first the strong interference per scan and baseline, and then with
AOFlagger (strategy `targetsGMRT_RRLL.lua`). This strategy does not flag channels because their noise is
higher than that of the other channels, since the noise of calibrated data increases towards the edges of
the band. A scan that is flagged completely is left out, with a warning.

The gains of the phase calibrator are applied too, if you ask for it (`--gmrtcal-transfer`). The time-variable gains
of the target itself are not calibrated here: that is what the self-calibration is for.
The output MS has the keyword `GMRTCAL_APPLIED`, with the names of the solution files that were
applied.

#### Averaging in frequency

The width of the channels depends on the correlator settings of the observation. After the flagging, the targets are
averaged by the largest integer factor that does not give wider channels than `--gmrtcal-chanwidth`. The default is 98 kHz
in bands 2 and 3, and 196 kHz in bands 4 and 5:

| Channels in the input MS | Channel width | Averaged by in bands 2 and 3 | Averaged by in bands 4 and 5 |
| --- | --- | --- | --- |
| 2048 over 400 MHz | 195 kHz | not averaged | not averaged |
| 2048 over 200 MHz | 98 kHz | not averaged | 2 |
| 4096 over 200 MHz | 49 kHz | 2 | 4 |
| 8192 over 200 MHz | 24 kHz | 4 | 8 |

The interference is flagged before the averaging, and the calibrators and the bandpass keep the channels of the input MS.
There is no averaging in time.

Wide channels smear sources far from the pointing centre. The effect is proportional to the channel width divided by the
frequency, so the default is smaller in the lowest bands. A larger value makes the self-calibration faster. Use
`--gmrtcal-chanwidth=0` if you need the original channels, for example for spectral lines.

## Checking the result

Look at the terminal output, the files in `plots/`, and the HTML report (`html_overview/index.html`). Most
warnings are also in `logs/selfcal.log`.

| What | Where | What to look for |
| --- | --- | --- |
| Field roles | Terminal, start of the run | Every field has the right role. |
| Usable band | Terminal: `Usable band: ...` | It covers the part of the band where the receiver is sensitive. If not, use `--gmrtcal-freqrange`. |
| Flagged antennas | Terminal: `antenna ... has no usable signal` | A few antennas are normal. Compare with the observing log. |
| Flags | `plots/gmrtcal_flags_*.png` | The top panel shows the flagged fraction against frequency for short, intermediate and long baselines, the bottom panel against antenna and frequency. Interference is normally worst on short baselines. |
| Residual level | Terminal: `cycle 2: residual ...% of the model` | It should not go up from cycle to cycle, and should be similar for scans of the same calibrator. |
| Phases | `plots/gmrtcal_phaseonly_c2_<scan>.png` | Smooth changes with time. Random phases mean that there is not enough signal. |
| Bandpass per scan | `plots/gmrtcal_complexgain_c2_<scan>.png` | Smooth curves. An antenna far away from the others is suspect. |
| Amplitude ratios | Terminal: `median amplitude ratio to the first scan` | Close to 1. |
| Combined bandpass | `plots/gmrtcal_bandpass.png` | Smooth curves, without jumps at the edges of flagged ranges. |

Notes:

- **The residual level** is the median amplitude of the calibrated data minus the model, divided by that
  of the model. It contains the noise, the other sources in the field, errors in the source model and
  calibration errors. So its normal value depends on the flux density of the calibrator, the band, and
  the time and channel resolution. It is higher for a weaker calibrator.
- **The amplitude ratios** compare scans that can be hours apart, and of different calibrators. They show
  how stable the gains and how consistent the models are. A warning names the antennas whose ratio
  differs more than 15% from the median: their flux scale is uncertain. The values per antenna are in
  `misc/gmrtcal_fluxcal.done`.
- **The flagged fractions** include antennas without data. They depend on the band, the time of the
  observation and the number of missing antennas.

The values are also kept in text files (JSON format): `misc/gmrtcal_prepare.done` (channels, flagged
antennas with the reason, flagged ranges), `misc/gmrtcal_fluxcal.done` (residuals, delays, amplitude
ratios, isolated channels, interpolated gaps), `misc/gmrtcal_phasecal.done` (gains of the phase calibrators) and
`misc/gmrtcal_targets.done` (flagged fractions).

If you find a bad antenna, add it to `--gmrtcal-flag-antennas` and give the command again in the same
directory. The stages that depend on it are repeated.

## Restarting

Give the same command again in the same directory. Finished stages are skipped, and in the `targets`
stage finished targets are skipped too. A stage that was interrupted starts from its beginning.

If you change an option, the stages that depend on it are repeated:

| Change | Repeated |
| --- | --- |
| Input MS, flux calibrators, `--gmrtcal-freqrange`, `--gmrtcal-flag-antennas`, `--gmrtcal-quack` | `prepare` and everything after it |
| `--refant` (another antenna than the one that was used) | `fluxcal` and everything after it |
| `--gmrtcal-phasecal` | `phasecal` and `targets`, if the phase calibrators are used |
| `--gmrtcal-transfer` | `targets`, and `phasecal` if it was not done before |
| `--gmrtcal-chanwidth`, `--dysco`, `--dysco-databitrate` | `targets` |
| `--gmrtcal-targets` | Only targets that were not made before |

Nothing is repeated when only the contents of the input MS, or the version of facetselfcal, are
different. Start in a new directory in that case.

To repeat a stage by hand, delete these files, and give the command again:

| Repeat from | Delete |
| --- | --- |
| `discover` | `misc/gmrtcal_discover.done`. The later stages are only repeated if the flux calibrators change. |
| `prepare` | `misc/gmrtcal_prepare.done` |
| `fluxcal` | `misc/gmrtcal_fluxcal.done` |
| `phasecal` | `misc/gmrtcal_phasecal.done` |
| `targets`, all | `misc/gmrtcal_targets.json` |
| `targets`, one target | The directory `targets/<target>_<date>_band<N>.ms` |

When `prepare`, `fluxcal` or `phasecal` is repeated, the stages after it are repeated too. Deleting
`misc/gmrtcal_targets.done` alone does not repeat anything.

The MSs in `cal/` are only needed to repeat `fluxcal`. You can delete them when you are satisfied with the
solutions. To repeat `fluxcal` after that, start from `prepare`.

## Weights

`--gmrtcal` does not change the weights: the solutions are applied to the data only. uGMRT data normally
come with the same weight for all visibilities, which says nothing about their noise.

The weights are set at the end of the DI self-calibration, with `--compute-weightspectrum`. It
measures the scatter of the residual data (data minus model) per baseline, in blocks of time and
frequency, and gives noisy data a lower weight. This needs a good model of the field, so it cannot be done
earlier. `--auto` switches it on.

## Phase calibrator

The phase calibrator fields are listed in the table of roles, and each target is paired with the nearest
one on the sky. By default no gains of the phase calibrator are used: the self-calibration of the target
starts from a sky model and solves for the gains of the target itself. With `--gmrtcal-transfer` the gains of the
phase calibrator are applied to the targets as well:

| `--gmrtcal-transfer` | Applied to the targets |
| --- | --- |
| `none` (default) | Only the bandpass and the flux scale. |
| `amplitude` | Also the change of the gain amplitude since the flux calibrator scans, one value per scan, antenna and polarisation. |
| `full` | Also the phases, as a smooth curve over the band per scan, antenna and polarisation. |

What to choose:

- **`full`** corrects the slow changes of the phases before the self-calibration. The first image of the target can then
  be made without a sky model, and `--auto` does so: it starts from that image. The positions then come from the phase
  calibrator, and not from a survey. Differences between the ionosphere towards the target and towards the phase
  calibrator remain, so the positions can still be off, more so at low frequencies and for a distant phase calibrator.
- **`amplitude`** is useful if the gains of antennas changed after the flux calibrator scans, and the flux scale of the
  target matters. The self-calibration can also correct for changes of single antennas, but not reliably for a change
  that all antennas have in common.
- **`none`** is sufficient if a good sky model is available, as for most fields.

To look at the gains first, without applying anything:

```bash
facetselfcal.py --gmrtcal --gmrtcal-stopafter phasecal observation.ms
```

How the gains are found:

- The scans are prepared like those of the flux calibrators, with the same channels, and the bandpass is applied.
- The model is a point source in the middle of the field. Baselines shorter than 1000 wavelengths are not used,
  because they see the other sources in the field. There is no self-calibration of the phase calibrator, so a
  calibrator that is resolved by the uGMRT gives wrong gains.
- As in `fluxcal` there are three cycles, with flagging of outliers in between. The phases are solved per time slot and
  the amplitudes per scan. In the first two cycles the phases are independent in frequency, so that bad data stand out. In
  the last cycle they have a smoothness constraint, so that the correction has no steps in frequency: the self-calibration,
  which also uses a smoothness constraint, could not follow these.
- The flux density of the phase calibrator follows from the flux calibrators. It is printed, with the
  spectral index.
- The gains are interpolated linearly in time between the scans. Before the first scan and after the last one, the gains
  of that scan are used, with a warning if this is for more than one hour.

An antenna without solutions in some scans gets the interpolation of the other scans. An antenna without any solution gets no
correction, with a warning. Check:

- the flux density in the terminal, against the VLA calibrator list or a survey. Many phase calibrators vary, so
  a difference is not always an error;
- the warning `the gain amplitudes of ... differ from those of the flux calibrators`: these antennas changed by more
  than 15%, or their bandpass is wrong;
- `plots/gmrtcal_transfer_*.png`: the changes from scan to scan should be small enough to interpolate. If the
  phases turn by a large part of a cycle between two scans, `full` is not reliable.

The values per scan and antenna are in `misc/gmrtcal_phasecal.done`.

## Next step: DI self-calibration

### With `--auto`

```bash
facetselfcal.py --auto -i TARGET /path/to/targets/TARGET_20250131_band3.ms
```

Run it in a new directory. `-i` sets the name of the images. facetselfcal works on a copy, so the MS in
`targets/` stays as it is.

Observations of the same target on different days can be used in one run: give all their MSs. Each MS gets its own
solutions, and they are imaged together. The names of the MSs must differ, also if they are in different directories.

facetselfcal recognises the output of `--gmrtcal` by the keyword in the MS, and leaves out what was done
already: the fixed list of bad frequency ranges and the first AOFlagger pass. If you give `--aoflagger`,
that pass is run. With several MSs, for example several observations of one target, the first AOFlagger pass
is only left out if all of them are outputs of `--gmrtcal`.

The automatic settings for the uGMRT are:

| Setting | Value |
| --- | --- |
| Image size | 9600 pixels (`--imsize`). The pixel size depends on the band. |
| Starting model | A sky model from the LoTSS DR3 and RACS-low DR1 catalogues (`--startfromsurveys`, see below). If the phases of a phase calibrator were applied to all input MSs (`--gmrtcal-transfer full`), the first image of the data itself. A starting model that you give is always used. |
| Solves | `scalarphase` from cycle 0 and `complexgain` from cycle 2, first with independent solutions in frequency and in the last cycles with a smoothness constraint (see below). |
| Imaging | Multiscale CLEAN. |
| Flagging of solutions | Amplitudes outside 0.5 to 2, amplitude outliers (cycles 2 to 5), and noisy solutions (`--flag-noisy-solutions`, cycles 2 to 5). |
| AOFlagger | Not used during the self-calibration, because it can flag a large part of the good data on short baselines. With `--aoflagger-correcteddata` it runs on the corrected data in cycle 3, and with `--aoflagger-residualdata` on the residual data in cycle 4. |
| Constant interference | Flagged in cycles 3 and 5 and at the end (`--flag-constant-interference`, see [below](#flagging-of-constant-interference)). |
| Antennas | Antennas that are mostly flagged are removed (`--removemostlyflaggedstations`). |
| Number of cycles | 8 (cycles 0 to 7). |
| At the end | An extra image with the final solutions, then the weights (`--compute-weightspectrum`) and a last search for constant interference. |

The starting model sets the positions in all later images: the self-calibration keeps the astrometry of the model
that it starts from. `--startfromsurveys` downloads the source components for the field:

- LoTSS DR3 (144 MHz) gives the positions and the shapes. Components with a counterpart in RACS-low DR1 (888 MHz)
  get the spectral index between the two surveys, the others a standard value of -0.75.
- RACS is available up to a declination of about +30 degrees. Further north the model has LoTSS only.
- Where LoTSS has no coverage, the model has RACS only. The positions of RACS can be off by one to two arcseconds.
- The two surveys together must cover the whole field of view. If more than 3% is missing, weighted with the primary
  beam, for example because the edge of LoTSS crosses the field and RACS has no data there, or because a server cannot
  be reached, neither is used and the run starts from the low-resolution GSM model (see `--startfromgsm`).

The flux densities are multiplied by the primary beam, so that they are the ones that the telescope measures. Sources
where the beam is below 5% are left out.

The run has two parts:

1. **Cycles 0 to 5: find the bad data.** The solutions are independent in frequency, so bad solutions stand out.
   From cycle 2, the first cycle with amplitudes, they are flagged, and the data with them. Antennas without signal
   are flagged from cycle 0.
2. **Cycles 6 and 7: the final calibration.** The solves have a smoothness constraint in frequency, on the
   cleaned data.

In a run with fewer cycles (`--stop`) the second part is the last two cycles, but it does not start before cycle 3.

| Band | Time intervals (`scalarphase`, `complexgain`) | Frequency intervals, part 1 | Smoothness, part 2 |
| --- | --- | --- | --- |
| 2 | 16 s, 1 min | 1.2, 3.5 MHz | 15 MHz |
| 3 | 16 s, 1 min | 2.3, 7.0 MHz | 30 MHz |
| 4 | 16 s, 1 min | 3.8, 11.6 MHz | 50 MHz |
| 5 | 32 s, 2 min | 5.8, 17.4 MHz | 75 MHz |

For narrow-band data there would be too few solutions along frequency to recognise the bad ones. The frequency intervals
are then made smaller, to about 20 `scalarphase` and 7 `complexgain` solutions over the band, and the time intervals
longer by the same factor, so that the signal in each solution stays the same. This factor is at most 2, because longer
time intervals cannot follow the ionosphere.

These intervals are a balance: long enough for sufficient signal in each solution, and short enough to follow the
changes. The best values depend on the flux density in the field and on the ionosphere. If the phase solutions of a
cycle in part 1 are noisy (typically more than about 13 degrees), the intervals are doubled for the next cycle: in
frequency as long as at least 20 solutions are left over the band, and then in time. This is printed in the terminal.

### Flagging of noisy solutions

`--flag-noisy-solutions` does what one would do by eye on plots of the solutions. It looks at how much the phases
change between neighbouring solutions. With enough signal the changes are smooth, without signal they are random.
It flags:

- **Antennas and time ranges.** A time slot of an antenna is flagged at all frequencies if its phases are noise, or
  if more than 30% of its solutions are flagged already. One time slot before and after is flagged too, and good
  ranges shorter than 1.5 minutes between bad ones. An antenna that is bad for more than 80% of the time is flagged
  completely.
- **Frequency ranges.** A frequency is flagged for all antennas if its solutions are much noisier than in the rest of
  the band.
- **Isolated solutions.** A solution is flagged if less than 30% of the solutions around it (3 of the longest solution
  intervals on each side, in time and in frequency) are good. An antenna with less than 20% of good solutions left is
  flagged completely. A few solutions between flagged ones are often wrong too, and can make the self-calibration unstable.

This is done per part of the observation: a scan, but at most one hour, and short scans together. facetselfcal divides
a target into several Measurement Sets if the gaps in time are large. Small gaps are filled with flagged data, and
these do not count as bad solutions. The result is the same in both cases.

The limits scale with the typical noise of the solutions, so a field with little signal is not flagged as a whole. If
more than half of the solutions in a part would be lost, nothing is flagged there and there is a warning. The result is printed per
Measurement Set, and `solution_plots_<MS>/noisy_solutions_*.png` shows the noise and the flags per antenna and time.

In the cycles before that (0 and 1) the model is still poor, so there is only a strict test for antennas without signal,
for example because they failed after the calibrator scan. An antenna is flagged for the time in which its phases
are noise, if that lasts several minutes, and completely if that is more than 80% of the time. Nothing is flagged if the
solutions of the other antennas are too noisy to judge this, or if more than 25% of the data would be lost.

The flags are applied to the data and stay there. To switch it off, use `--no-flag-noisy-solutions`. To start at
another cycle, use `--flag-noisy-solutions-start`. You can also use the option in a manual run. It then needs a
phase solve with at least 10 solutions in frequency (`--nchan-list`) and without a smoothness constraint.

### Flagging of constant interference

Interference from the ground that is constant in time normally averages out, because the fringes of the target field
move. On baselines with u close to 0 (nearly north-south) they hardly move, and the interference gives horizontal
stripes in the image. It is often weaker than the noise of a single visibility, so that AOFlagger does not see it.

`--flag-constant-interference` looks for it in the residuals (corrected data minus model):

- The residuals are averaged per baseline over blocks of 5 minutes and 0.2 MHz (or one channel, if that is wider).
  In such a block the interference stays and the noise becomes smaller. Wider blocks would hide interference that
  covers only one or a few channels.
- The power of the blocks near u=0 is compared with that of blocks at larger u, with a similar baseline length and
  frequency. These have the same noise, calibration errors and missing emission in the model, but no constant
  interference. How close to 0 u has to be depends on the declination, because that sets how fast the fringes move.
- Blocks near u=0 are flagged from the lowest threshold (at least 5 times the typical power) at which strong blocks are
  at least 3 times as common near u=0 as at larger u. If there is no such threshold, nothing is flagged.
- If interference is found, blocks near u=0 with less than 10% of their data left are flagged as well. That is too little
  for the comparison, and what is left on a mostly flagged baseline is often interference too.
- Baselines shorter than 500 wavelengths are left alone, because they can have extended emission that is missing in the
  model.
- At most half of the data near u=0 is flagged in one cycle: if more is found, the threshold goes up and only the
  strongest blocks are flagged. Nothing is flagged if there are too few data for the comparison, for example in a very
  short observation.

Only a small part of all data is near u=0, so the loss is small. The result is printed per Measurement Set and is in
the HTML report. `solution_plots_<MS>/interference_*.png` shows the blocks and what was flagged. To switch it off, use
`--no-flag-constant-interference`. Other cycles can be set with `--flag-constant-interference-selfcalcycle-list`; the
model has to be good by then. It works for direction-independent calibration, also in a manual run.

The imaging page of the HTML report shows per cycle how strong the horizontal stripes in the residual image are, for
three ranges of the baseline length. A value of 1 means no excess; there is a warning if the last image is clearly
worse than an earlier one. The last image is made before the final weights and the last search. The page with the
Measurement Sets compares the flagged data and the weights at the start and at the end of the run.

If stripes remain, `submods/ripple_baseline_finder.py` and `submods/residual_bad_data_finder.py` help to find the cause.

Options that you give on the command line win over the automatic settings. The settings that are used are printed at
the start and written to `full_config.txt`. Examples:

```bash
# a better starting model and more cycles
facetselfcal.py --auto -i TARGET --skymodel=model.skymodel --stop=8 TARGET.ms

# other solution intervals: one value for scalarphase, one for complexgain
facetselfcal.py --auto -i TARGET --solint-list="['32s','4min']" TARGET.ms
```

If you give `--nchan-list` or `--smoothnessconstraint-list`, all cycles have the same solves, and noisy solutions are not
flagged unless you ask for it.
If you give `--soltype-list`, none of the settings of the solves are automatic. Then also give
`--solint-list`, `--soltypecycles-list`, `--smoothnessconstraint-list` and `--nchan-list`.

Do not add `--forwidefield`: it switches off the flagging of solutions.

The survey model has a low resolution and comes from other frequencies. In bands 4 and 5 it can pay off to
use a better model: `--skymodel` for a model in DP3 format, or `--startfromimage` with
`--skymodel=<image.fits>`.

### Without `--auto`

Without `--auto` nothing is adapted to the output of `--gmrtcal`: the run follows your options. So do not
repeat what was done already. Leave out:

| Option | Why |
| --- | --- |
| `--preapplybandpassH5-list` | The bandpass is applied already. It would be applied twice. |
| `--aoflagger-afterbandpassapply` | It belongs to `--preapplybandpassH5-list`. |
| `--msinstartchan`, `--msinnchan` | The channels are selected already, so the channel numbers differ from those of the original MS. |
| `--flag-antenna-list` | The bad antennas are flagged already. Use it only for other antennas. |
| `--aoflagger` | The data are flagged already. |

In a manual run the fixed list of bad frequency ranges for bands 2 and 3 is always flagged, also for
outputs of `--gmrtcal`.

AOFlagger can also run during the self-calibration (`--aoflagger-correcteddata`,
`--aoflagger-residualdata`): weak interference is easier to find when the calibration has improved. Check the
flagged fraction on the short baselines afterwards, because good data can be flagged as well. Add
`--compute-weightspectrum` to set the weights at the end.

### `--auto` for other uGMRT data

You can also use `--auto` for uGMRT data that were not made with `--gmrtcal`. The data then need a bandpass
and flux scale calibration first, for example with `--preapplybandpassH5-list`. Without it there is a
warning, and the run continues with the data as they are.

```bash
facetselfcal.py --auto -i TARGET --msinstartchan=<n> --msinnchan=<n> \
    --preapplybandpassH5-list="['/path/to/bandpass.h5']" TARGET.ms
```

The settings are the same as above. In addition, the bad frequency ranges are flagged, AOFlagger runs on
the input data, and it runs again after the bandpass is applied. The bandpass does not change
the weights.

### Direction-dependent calibration

There are no automatic settings for direction-dependent (DD) calibration of uGMRT data. Do not rely on
`--auto` with `--DDE`: give the settings yourself. See the
[wiki page](https://github.com/rvweeren/lofar_facet_selfcal/wiki/uGMRT-processing) for an example.

## Troubleshooting

Messages that stop the run:

| Message | What to do |
| --- | --- |
| `expects one MS with all fields` | Give the MS from `importgmrt`, not the MSs of separate sources. |
| `is for uGMRT data, the MS is from ...` | The telescope name in the MS is not GMRT. |
| `expects one spectral window` | `--gmrtcal` does not support data with several spectral windows. |
| `the bandwidth is ... MHz, and at least 30 MHz is needed` | There are too few channels to recognise bad solutions. Use the manual route on the wiki page. |
| `the central frequency ... is not in a uGMRT band` | The middle of the frequency range has to be in 120-250, 250-500, 550-950 or 1000-1460 MHz. |
| `two observed fields are both named ...` | Give the fields different names in the FIELD table of a copy of the MS. |
| `no usable flux density calibrator` | The MS has no scans at the position of a source with a model. The message lists the fields, and why a calibrator was not used. Use the manual route with your own model. |
| `no flux density model for ...` | The field given with `--gmrtcal-fluxcal` is not at the position of a source with a model, or the model is not valid at these frequencies. |
| `there is no phase calibrator in the MS` | Set `--gmrtcal-phasecal`, or use `--gmrtcal-transfer none`. |
| `no usable scans of phase calibrator ...` | Check the flag plots of its scans, or use `--gmrtcal-transfer none`. |
| `no phases relative to the reference antenna ...` | Choose another antenna with `--refant`. |
| `no target fields` | All fields were recognised as calibrators. Set `--gmrtcal-targets`. |
| `field ... has no data in the MS` | A field name in one of the options is wrong. The message lists the names. |
| `no usable channels found from the flux calibrator amplitudes` | Set `--gmrtcal-freqrange`. |
| `all data of target ... are flagged` | Check the flag plots of the calibrators, the bandpass, and the original data. |

Warnings, and other problems:

- **An antenna is flagged for all calibrator scans.** It has no bandpass, so it is flagged in the targets
  too.
- **More than a third of the antennas are flagged in a scan.** There is a warning. Check the scan, for
  example for a problem during the observation. You cannot leave out one scan, only a whole field, with
  `--gmrtcal-fluxcal`.
- **`the signal is too weak to find antennas without signal`.** The antennas are not judged for this scan.
  Look at the bandpass plot of the scan, and give the bad antennas with `--gmrtcal-flag-antennas`.
- **An antenna works on the calibrators but fails on the target.** `--gmrtcal` does not look for this. The
  self-calibration with `--auto` finds it from the solutions (see
  [Flagging of noisy solutions](#flagging-of-noisy-solutions)). In a manual run use `--flag-noisy-solutions`, or
  `--flag-antenna-list`.
- **`the outlier flagging flagged ...% of the unflagged data`.** The flags of this pass are undone, because
  such a large fraction normally means that the calibration of the scan or the source model is wrong. Check
  the solution plots of this scan.
- **`the gain amplitudes of ... changed relative to the other antennas`.** See the amplitude ratios in
  [Checking the result](#checking-the-result).
- **`This directory is already associated with the ... mode`.** Use a new directory for the
  self-calibration.
