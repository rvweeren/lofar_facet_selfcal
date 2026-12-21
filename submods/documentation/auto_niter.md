# Deconvolution depth and `--auto-niter`

WSClean stops CLEAN at the first of three limits:
- the final threshold (`-auto-threshold` × the noise WSClean estimates);
- the number of iterations (`-niter`, facetselfcal `--niter`);
- the number of major cycles (`-nmiter`, `--nmiter`).

A good niter is hard to know before the run. When niter is too low, the model misses flux and the
next calibration starts from an incomplete model. facetselfcal therefore checks after every imaging
cycle why CLEAN stopped. With `--auto-niter` it also raises niter for the next image when niter was
the limit.

## The check (always on)

The WSClean output of each selfcal image is saved to `misc/wsclean_logs/<image>.log` and read
after the imaging. The result goes to three places:
- **Log:** one line per cycle in `logs/selfcal.log`, for example
  `niter check: cycle 3, used 15000, iterations 15000, reason niter, ratio 4.80, suggested 56000, next 56000`;
- **State file:** the details per image in `misc/auto_niter.json`;
- **HTML report:** see below.

Without `--auto-niter`, a WARNING says when niter or nmiter stopped CLEAN short of the final
threshold, and which `--niter` would have been needed.

The stop reason is one of:

| Reason | Meaning |
| --- | --- |
| `threshold` | CLEAN reached the final threshold: niter was large enough. |
| `niter` | niter stopped CLEAN. The ratio is the residual peak at the stop over the final threshold. |
| `nmiter` | The major-cycle limit stopped CLEAN. A higher niter does not help; consider a larger `--nmiter`. |
| `auto-mask-nmiter` | WSClean stopped CLEAN after a fixed number of major cycles below the auto-mask threshold (`-auto-mask-nmiter`, WSClean default 2; facetselfcal does not set it). The ratio shows how far the residual peak was above the final threshold. A higher niter does not help; niter is not changed. |
| `unknown`, `no log` | The output could not be read. niter is not changed. |

With parallel deconvolution, each sub-image has its own iteration count and niter limits each of
them. The largest count is compared with niter.

## How the needed niter is estimated

The number of iterations grows as a power law of the threshold reached, n ∝ T<sup>−β</sup>. Each
major cycle gives one point: the deepest threshold of the cycle and the iterations done so far. The
estimate has two stages:
- above the auto-mask threshold (`-auto-mask` × noise), CLEAN works on the whole image (slope β_u);
- below it, CLEAN works only inside the mask, where the iterations grow more slowly (slope β_m).

```
n_needed  = iterations × (T_last / T_am)^β_u × (T_am / T_end)^β_m    (stop above the auto-mask threshold)
n_needed  = iterations × (T_last / T_end)^β_m                        (stop below it)
suggested = 1.25 × n_needed, rounded up to 1000, at least 1.5× and at most 8× the niter used
```

T_last is the residual peak at the stop, T_am the auto-mask threshold and T_end the final threshold.
Each β is fitted over the last three major cycles of its stage and clipped to 0.5–1.5. With fewer
cycles, β_u = 1.0 and β_m = 0.7.

On completed runs, the estimate made from the early major cycles was between about 0.6 and 2
times the number of iterations actually needed. A suggestion that is too low is corrected by the
next cycle; one that is too high costs nothing, because CLEAN stops at the threshold.

No suggestion is made in these cases:
- the residual peak is within 1.15× the final threshold (close enough);
- there is no threshold (`--automask-threshold` 0.5 or lower: niter is then the intended stopping
  criterion);
- `--localrmswindow` is used (the threshold is relative to a local rms map);
- the fitted β is below 0.3 (more iterations did not lower the peak, often a sign of a bad mask).

## `--auto-niter`

With `--auto-niter`, the next image uses the suggested niter. `--niter`, or the value facetselfcal
computes from the image size, is the starting value.

- One cycle can make several images (several MS groups or `--stack`); the largest suggestion is used.
- niter is never lowered. It is only a cap: a high niter costs time only when CLEAN uses the
  iterations.
- niter is not raised when the noise WSClean estimated rose by more than 5% since the previous cycle
  (calibration or CLEAN diverging).
- niter is not raised beyond `--auto-niter-max`, by default 10× the starting niter. At that limit a
  WARNING suggests a larger `--auto-niter-max`.
- The log gives the expected extra deconvolution time, from the WSClean timings.

`--auto` switches `--auto-niter` on unless `--no-auto-niter` is given. Without `--auto` it is off
unless `--auto-niter` is given.

facetselfcal's own automatic changes during a run keep the current niter: multiscale switched on,
`--auto-tapertukey`, `--auto-wrnnls`, `--auto-ddpsfgrid` and the automatic number of output
channels. The next cycle's check corrects niter if needed.

More iterations often need more major cycles. After a raise, the next limit is often nmiter; the
nmiter WARNING and the report show this. nmiter is not changed automatically.

### Restarts

On a restart with `--start N`, the niter that the earlier run had decided for cycle N is used
again, but only when nothing that changes the number of iterations has changed:
- **The starting niter:** with a different `--niter`, the new value is the starting value. No
  `--niter` counts as unchanged.
- **The CLEAN settings of the first image of cycle N:** image size, pixel scale, weighting, uv range,
  tapers, multiscale and its scales, parallel deconvolution, output channels, spectral fitting,
  gains, auto-mask and thresholds, local rms, facets, and WR-NNLS. They are compared with the
  earlier run's image of the same cycle, or with that of cycle N − 1. Changes that facetselfcal's
  own automatic upgrades explain do not count.

When the settings changed, niter is reset to its starting value and a WARNING lists the changes.

Without `misc/auto_niter.json` from the earlier run, niter starts at its starting value.

## In the HTML report

- **Overview page, Self-Calibration Progression:** the Niter column shows the iterations used and
  niter for each cycle. When niter or nmiter was the limit, it adds the reason, with the next niter
  (`niter → 56k`), `kept` when it was not raised, or the suggested value without `--auto-niter`.
  `reset` marks a reset at a restart.
- **Imaging page, Deconvolution depth (niter):**
  - a chart of the cumulative iterations against the major-cycle threshold, with the extrapolation
    to the final threshold;
  - a table with, per image, the stop reason, noise, thresholds, residual peak, fitted slopes,
    needed niter, the next niter and what decided it, and the WSClean timings.
- **Run details page:** links to the WSClean logs and `misc/auto_niter.json`.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--niter` | from the image size | Iterations; the starting value with `--auto-niter`. |
| `--auto-niter` / `--no-auto-niter` | on with `--auto`, otherwise off | Raise niter after each cycle as described above. |
| `--auto-niter-max` | 10 × the starting niter | Upper limit for niter with `--auto-niter`. |
| `--nmiter` | 12 | Major-cycle limit; not changed automatically. |

## Notes for maintainers

This section records how the method was built and tested, as a starting point for later changes.
The tests were done with WSClean 3.8 in November 2026.

### Code

- [auto_niter.py](../auto_niter.py) has the log parser (`parse_wsclean_log`), the estimate
  (`diagnose`, `_fit_beta`, `suggest_niter`), the update rule (`decide_next`), the restart handling
  (`restart_niter`, `restart_settings_check`, `clean_settings`, `settings_changes`) and the two
  entry points `niter_check` and `update_niter`. All tuning constants are at the top of the module.
- `run(..., logfile=...)` in [runtime_utils.py](../runtime_utils.py) passes the WSClean output on to
  the terminal unchanged and keeps a copy per image in `misc/wsclean_logs/`. Progress bars written
  with `\r` are split into lines.
- In `facetselfcal/main.py`:
  - `niter_check` runs after the imaging of each cycle, and after the extra image of
    `--remove-outside-center`/`--createresidualdatacolumn`.
  - `update_niter` applies the result at the end of the cycle, next to `update_ddpsfgrid`.
  - On a restart, `restart_niter` takes the next value of cycle N − 1 provisionally.
    `restart_settings_check` in `makeimage` confirms or resets that value just before `-niter` is
    added to the command. By then the automatic upgrades (taper, DD PSF grid, WR-NNLS, multiscale,
    channels) have been re-applied, so they do not look like changes made by the user. Only the
    first image after a restart is compared.
  - Entries in `misc/auto_niter.json` for cycles after the restart cycle, from the earlier run, are
    dropped and rewritten.
- The `niter check:` line in selfcal.log must match `NITER_CHECK_MARKER` and the regex in
  `facetselfcal/report.py`.
- Unit tests are in `.github/scripts/test_auto_niter.py` and run in CI. They cover the parser, on
  saved log excerpts, the update rule and the restart comparison. The CI run `--auto --testing`
  runs with `--auto-niter` on.

### Starting niter and the other images

- Without `--niter`, niter is 15000 × imsize/1024 (at least 15000). With parallel deconvolution it
  is 40 × the sub-image size (`niter_from_imsize` in `imaging_params.py`). `--auto --bandpass` sets
  10000. The starting niter is the value after these choices (`args['niter_start']`).
- Only the CLEAN runs of the selfcal images are checked. The WR-NNLS dirty and PSF runs and the
  predicts use `-niter 0`. The low-resolution image and the full-polarisation image use the same
  niter, so they follow a raised value but do not drive it.
- `--auto-tapertukey` used to double niter when the taper switched on. That was removed because it
  only hid a niter that was too low.

### Reading the WSClean log

- **One point per major cycle.** `== Deconvolving (k) ==` starts a major cycle. Its point is the
  deepest `major iteration threshold=` printed in the cycle, with the cumulative iteration count
  at the end of the cycle. Within one major cycle, parallel deconvolution runs several rounds with
  lower thresholds, and a run without parallel deconvolution goes on cleaning inside the mask.
- **Iteration count.** This is the last `Iteration N` line. Högbom without `-join-channels` prints
  no such lines, only `Performed N iterations in total`. With parallel deconvolution, each
  sub-image has its own count, carried over between major cycles, and WSClean prints the counts
  only for the sub-image whose output is shown. The largest count is compared with niter: at
  ≥ 0.98 × niter, the stop reason is `niter`.
- **Trap with parallel deconvolution.** WSClean prints `Cleaning finished because maximum number
  of iterations was reached.` for every sub-image, including those already below the threshold, so
  this message alone does not show a niter stop. The message `N / M sub-images finished, but nr.
  of iterations reached at least once` does.
- **The auto-mask stage.** `Cleaning finished because the final threshold was reached.` also ends
  the auto-mask stage, followed by `Auto-masking threshold reached; continuing …`. Only the last
  stop message counts.
- **T_last** is the largest of these, in the last major cycle:
  - the `Start peak=` of the (sub-)images that stopped at niter without iterating. After a niter
    stop, multi-scale CLEAN can start one more major cycle that stops at once;
  - the peak where CLEAN stopped. Högbom prints
    `Stopped on peak X, because maximum number of iterations was reached.`; otherwise this is the
    last `Iteration` peak, which WSClean prints only now and then.

  For a run that reached the threshold no ratio is given, because the last printed peak lies above
  the final residual peak.
- **Högbom output.** In WSClean 3.8, Högbom prints `Initial peak:` and `Next major iteration at:`
  instead of `Start peak=…, major iteration threshold=…`.
- **Local rms.** With `-local-rms-window`, the peaks are in units of the local rms
  (`Lowest RMS in image`), so no suggestion is made.
- **Timings.** These come from the WSClean timing table (wall time), or from the
  `Inversion: …, prediction: …, deconvolution: …` line.
- **Unknown output.** Output that cannot be read gives the reason `unknown`, a WARNING, and no
  change to niter. The parser never stops the run. After a WSClean upgrade, check the parser on new
  logs and add them to the unit tests.

### Choice of fit points (tested, kept)

On one end-to-end run, the fitted slope varied from 0.5 to 2.3 between cycles. Each major cycle
cleans twice there: the second time inside the auto-mask, to about a quarter of the first
threshold. After the predict, the residual peak comes back several times above that threshold.
The current fit point is the deepest threshold of the cycle, with the count at the end of the
cycle. It was compared with four alternatives. The test sets were:
- 12 completed images: predict the final iteration count;
- 36 internal images, 17 of them from end-to-end runs: predict the count of the last fit point from
  the earlier points.

| Fit point | Predicted / actual |
| --- | --- |
| Current choice | 0.62–1.71 (completed images); 0.80–1.71 (other internal images); 0.40–1.79, median 0.82 (end-to-end logs) |
| Threshold of the busiest sub-image | the same points on every image: the logs allow nothing else |
| Largest threshold of the cycle | 1.6–3.1 too high on all 12 completed images |
| Residual peak at the start of the next cycle | no point for the last cycle (the one that stops at niter); 29 on one completed image |
| Current, keeping only thresholds below all earlier ones | no change outside the end-to-end logs, slightly worse on them |

An earlier version took the median threshold per major cycle. In a run without parallel
deconvolution, this paired the auto-mask threshold with an iteration count that already included
the cleaning inside the mask, which biased β low.

### Tests of the estimate

These were run on 13 completed images: MeerKAT L-band with parallel deconvolution, and MeerKAT UHF.
The final iteration count was predicted from the major cycles above 4 × the final threshold. All of
those cycles lie above the auto-mask threshold, so the masked stage was extrapolated over a factor
of 5 in threshold.

| Model | Predicted / actual |
| --- | --- |
| One power law (β fitted above T_am, 1.1–1.5) | 1.7–5.0 |
| Two stages, β_m = 0.5 | 0.45–1.24 |
| Two stages, β_m = 0.7 (default) | about 0.6–1.5 |

- The measured slope was β_m = 0.41–0.63 in the masked stage and β_u = 1.1–1.5 above T_am.
  β_m = 0.7 is set slightly high on purpose: with the 1.25 margin, the suggestion is mostly 1–2
  times what is needed, sometimes a little short, and the next cycle corrects that.
- Fitting from 8 × the final threshold left too few cycles. This is why a fit needs at least 3
  points and why the defaults exist.

### End-to-end tests

- **Small HBA set, `--niter 500`, with the earlier ×4 maximum step:** 500 → 2000 → 5000, which is
  the 10× limit, with one WARNING. The estimate from 500 iterations was 63k; with plenty of niter,
  the run needed 39k.
- **Same set, `--niter 100000`:** niter was not changed. Cycle 0 reached the threshold with 39k
  iterations. Cycles 1–2 stopped at nmiter 12 after about 9k iterations, with the residual peak at
  4–5 × the final threshold. niter was kept and the nmiter WARNING was given.
- **MeerKAT, parallel deconvolution and multiscale, `--niter 20000`:**
  - with the ×4 step: 20000 → 80000 → 200000, and the threshold was reached in cycle 2 with 123k
    iterations. The estimates were 1.6 and 2.0 times the need.
  - with ×8: 20000 → 160000, and the threshold was reached in cycle 1.
- **Restarts:**
  - with the same settings, niter was kept;
  - with a different `--robust`, niter was reset, and the WARNING listed `-weight`;
  - a new `--niter` became the new starting value;
  - a smaller `-parallel-deconvolution` was kept with `--auto-ddpsfgrid` and reset without it.
- **Cases that keep niter:** no threshold, `--localrmswindow`, and `--auto-wrnnls` switching on.
  After WR-NNLS switched on, CLEAN needed about 400 iterations instead of 8000.
- **Maximum step:** the maximum growth per cycle was raised from ×4 to ×8. In both runs that
  started far too low, ×4 was the limit that decided the step, and the estimates were 1.6–2 times
  too high, never too low.

### Not implemented, open

- **nmiter** is not changed automatically. After a raise, nmiter is often the next limit: the
  MeerKAT runs used 10–12 of 12 major cycles.
- **DDFacet** has no check, because there is no WSClean log. A possible fallback: T_end =
  auto-threshold × the clipped rms of the MFS residual, T_last = the peak |residual| inside the
  mask, β = 1.
