#!/usr/bin/env python3
"""
DP3_Python_treeMF: a Python stand-in for DP3 DDECal in mode tec+phase+delay, solved with treeMF
(a mean-field start-up plus coherent per-station fits, with per-station priors on TEC and delay).
It takes DP3's command line and writes an h5parm in DP3's tec+phase+delay layout, so that
facetselfcal can run it in place of DP3 for one solve:

  DP3_Python_treeMF.py [parset] msin=x.ms msin.datacolumn=DATA msin.weightcolumn=WEIGHT_SPECTRUM \\
      steps=[ddecal] ddecal.type=ddecal ddecal.mode=tec+phase+delay ddecal.modeldatacolumns=[MODEL_DATA] \\
      ddecal.solint=4 ddecal.solutions_per_direction=[4] ddecal.nchan=1 ddecal.uvlambdamin=40000 \\
      ddecal.antenna_averaging_factors=[[ST001]:4,[RS*]:2] ddecal.h5parm=out.h5 \\
      ddecal.treemf.tecprior=geometric numthreads=32

Supported DP3 keys: msin (one MS), msin.datacolumn, msin.weightcolumn, msin.startchan, msin.nchan,
msin.starttimeslot, msin.ntimes, numthreads, and for the ddecal step: mode (tec+phase+delay),
modeldatacolumns (one column per direction), h5parm, solint, solutions_per_direction, nchan,
antenna_averaging_factors, antennaconstraint, uvlambdamin, uvlambdamax, uvmmin, uvmmax.
Other DP3 solver keys (maxiter, tolerance, stepsize, solveralgorithm, propagatesolutions, ...) are
accepted and ignored.

treeMF keys (<step>.treemf.*):
  model                 the phase model: tec+phase+delay (default), tec+phase, tec+delay, tec,
                        delay+phase or delay; the parameters not in the model are fixed at 0 (and
                        written as 0, so the h5parm always has tec000, phase000 and delay000)
  delaymax              hard bound on |delay| relative to the reference (ns, default 70)
  delaysigma            Gaussian delay prior width (ns, default none)
  tecmax                hard bound on |TEC| relative to the reference: the TEC search range
                        (TECU, default 4)
  tecprior              'geometric' (per-station width from the pierce-point distance) or 'none'
  tecsig100             geometric prior width at 100 km (TECU, default 0.25)
  tecsigmin             minimum prior width (TECU, default 0.02)
  priorcal              calibrator-transferred phases: the width saturates beyond this pierce-point
                        separation (km, default none)
  height                ionospheric layer height (km, default 300)
  propagate             use each interval's solution as the prior mean of the next (default False)
  propagate_tecsigma    TEC prior width around the propagated solution (TECU, default 0.1)
  propagate_delaysigma  delay prior width around the propagated solution (ns, default 5)
  nchunk                with propagate: contiguous chunks solved in parallel (default numthreads);
                        the first interval of each chunk is solved cold
  timetrack             after the solve, track every station along the time axis (default
                        False; submods/treemf/timeaxis.py). The solve treats every interval on
                        its own, with one interval length; the tracker uses that the TEC of a
                        station is continuous in time and that the other terms are slow. Per
                        station it sums the data over its baselines per time slot (with the
                        current solutions of the other stations), fits TEC, TEC rate and offset
                        coherently in overlapping time windows, and connects the windows by the
                        path through their best peaks that is continuous in phase; the offset
                        can then be fitted on a slow time scale (timetrack_slow). The window
                        length is chosen per station by cross-validation over the channels, so
                        a weak station gets the long windows it needs and a strong one windows
                        down to one time slot. The h5parm then has one solution per time slot;
                        a station that the tracker does not detect keeps the solution of the
                        solve (timetrack_undetected). For the models tec+phase+delay and
                        tec+phase, one direction, fr none or tied. The delay is a slow version
                        of that of the solve (timetrack_delaywin); with fr=tied the tracker fits
                        the slow rotation measure (timetrack_rmfit)
  timetrack_iter        tracker iterations: each uses the tracks of the one before as the
                        solutions of the other stations (default 3)
  timetrack_maxiter     the tracker goes on after timetrack_iter iterations while the tracks
                        are not settled and their change from one iteration to the next still
                        falls (by 15% or more), up to this many iterations in all (default 6;
                        at low S/N the stations need more rounds to help each other). With
                        stations that start jointly (timetrack_joint) up to four more
  timetrack_tol         the tracks count as settled when the median over the tracked stations
                        of the rms change of the phase at the band centre in an iteration is
                        below this (rad, default 0.1)
  timetrack_slow        time scale of the offset (s, default 300), used for a station when its
                        cross-validation prefers it to an offset per window; 0: an offset per
                        window for all stations
  timetrack_maxwindow   longest window (s, default 1800)
  timetrack_window      window length in time slots for all stations (default 0: per station
                        by cross-validation)
  timetrack_look        window search: a window length is taken when it scores higher than the
                        lengths within this many steps on the ladder of lengths (1, 2, 3, 4,
                        6, 8, 12, ... time slots; default 2: the score of a weak station is noisy
                        from one length to the next)
  timetrack_tecrange    search range of the TEC around a smooth version of the solve's TEC
                        (TECU, default 2)
  timetrack_ratemax     largest TEC rate of a window (TECU/s, default 0.003; and at most 0.5 TECU
                        of change over a window)
  timetrack_delaywin    the delay that the tracker keeps fixed: the median of the solve's delays
                        over this time (min, default 10), linearly interpolated (a solution
                        of the solve per interval has a noisy delay, which its TEC and offset
                        compensate); 0: the delay of each solution of the solve
  timetrack_delaymodel  the delay that the tracker keeps fixed: 'median' (the medians over
                        timetrack_delaywin), 'clock' (per station a clock model fitted to the
                        delays of the solve over the whole MS, see the clock_ keys, combined
                        with the medians per station: clock + w (median - clock), w = v / (v +
                        s^2), s the error of a median and v the variance of the medians about
                        the clock model beyond that error (w = 0 while the medians scatter
                        about the model by less than 1.4 times their error). At low S/N the
                        clock model counts, and where the medians differ from it by clearly
                        more than their error (high S/N, or a delay that is not a clock) the
                        medians; a station whose model is too uncertain keeps
                        the medians) or 'auto' (default: 'clock' with delaycentre=clock, else
                        'median')
  timetrack_nchan       channel blocks of the solve per channel block of the tracker (default
                        'auto': as many as keep the phase of 1 TECU within 2 rad over a block
                        at the lowest frequency, with at least 24 blocks)
  timetrack_partnerweight  how the tracker treats a station whose solutions of the solve are
                        not continuous in time, which means that they are fitted to noise
                        (default True). Such a station starts from the median of its
                        solutions over an hour instead of from the single solutions, and until
                        the tracker detects it, it counts in the sums of the other stations
                        only by how reliable it is (timetrack_joint; without that: first the
                        continuity of its solutions of the solve, then the cross-validated
                        amplitude of its track). Its gain would otherwise print the noise of
                        the shared baselines into the spectra of the other stations, and the
                        tracker can then follow that noise. Stations with continuous solutions
                        are not affected. False: every station starts from the solve with full
                        weight
  timetrack_joint       how the stations whose solve failed (timetrack_partnerweight) are
                        partners of the other stations (default True): with the expected gain of
                        a soft track. The path search keeps one candidate peak per window; the
                        sum over all paths gives every candidate a probability, and the gain
                        that follows has a modulus below 1 where the track is uncertain, so an
                        uncertain station adds little signal and little noise to the sums of
                        the others. The gain that multiplies a channel comes from the track
                        that was made without the cross-validation fold of that channel: it
                        does not hold the noise of that channel, so the stations cannot follow
                        each other's noise and the cross-validation stays a detection. Nothing
                        is taken as known of these stations at the start; the tracker then
                        goes on while it finds more stations or the tracks still settle.
                        False: the weights of timetrack_partnerweight
  timetrack_flagtime    detection per time range (min, default 0: off). A time range of this
                        length in which the cross-validated sum of a detected station is below
                        3 times its noise, and 3 below what the station gives on average, gets
                        no solution (weight 0), and the station is no partner of the others
                        there: its track is lost in that range
  timetrack_undetected  what a station gets that the tracker does not detect: 'solve' (default)
                        the solutions and weights of the solve, 'flag' weight 0
  timetrack_rmfit       fr=tied: the tracker fits the slow rotation measure of every station
                        (default True) in place of that of the solve. It starts from the blocks
                        of the solve, where a block that is far from the median of the blocks
                        of its station (more than 0.05 rad/m^2 and 4 times their scatter) starts
                        from that median, and every iteration takes the rotation measure that
                        is left from the product of the two polarisations, summed over the
                        windows within fr_slowblock: TEC and offset cancel in that product, so
                        a track that is off does not disturb it
  timetrack_rmfitmax    largest change of the slow rotation measure in an iteration (rad/m^2,
                        default 0.5)
  timetrack_ncand       candidate peaks that a window keeps for the path when its expected S/N
                        is low (default 64; at least the 16 of a strong window; fewer for the
                        many windows of a short window length). The true peak of a weak window
                        is often not among the highest
  maxmem                memory cap in GB for the worker processes (default None). The processes
                        run at the same time (at most numthreads) are limited to what fits in 80%
                        of the memory available on the node (MemAvailable, the job's cgroup or
                        SLURM limit, ulimit -v, maxmem). Jobs of 1 GB or more each run in their
                        own process and are started as the memory on the node allows, re-read
                        before every start, with the peak of the finished jobs as the measure.
                        A job's memory is its own memory: the memory of the main process, which
                        the workers share after the fork (e.g. the block sums of the delay track,
                        which grow with the length of the observation), counts once
  readahead             'auto' (default), True or False: read the MS columns of the intervals in
                        time order with one reader process per column, a few intervals ahead of
                        the solve, and hand them to the worker processes through shared memory,
                        instead of every worker process reading its own interval. 'auto': when a
                        model column is in a storage manager without random access (Sisco, which
                        decodes a column from its first row up to the rows asked for: a read by
                        each worker then costs many times the solve). The solutions do not depend
                        on it. Not for jobs of more intervals than the read-ahead holds (propagate
                        with long chunks) and not for the rm and polalign models (no model
                        column): there each process keeps the MS open and reads its intervals in
                        order
  tiecore               solve the core stations (CS*) as one station (default True): they share the
                        clock and see the same ionosphere, and at long-baseline uv cuts each of
                        them alone sees only a few partners; core stations already in an
                        antennaconstraint group are left there
  ref                   reference antenna: 'core' (ST001 or the most sensitive core station, which
                        is the tied core with tiecore; without core stations the most sensitive
                        within 100 km of the array centre) or 'sens' (the most sensitive)
  nsweep, T0            mean-field sweeps (30), start temperature (3)
  search                a search for a better start after the solve of an interval (search.py):
                        'none' (default), 'auto' or 'always'. The mean-field start-up can lock into
                        a wrong solution when no single baseline is strong enough to start from,
                        although the array as a whole has the S/N. 'auto' searches the intervals
                        where that can happen: the strongest baseline has a band-integrated S/N below
                        search_blsnr and the median station one above search_stsnr (from the model
                        and the noise), and the solution of the interval does not fit the data
                        better than most right ones do (search_excess). The solution found replaces that
                        of the interval when its posterior is higher. A searched interval takes
                        several times longer. With solutions of different lengths in an interval
                        (solutions_per_direction and antenna averaging factors) every solution is a
                        node of the search, and the TEC prior also links the solutions of a station
                        in time. With fr=tied the search runs in the first tied pass (in every pass
                        without fr_warmstart). For one direction and the models tec+phase+delay and
                        tec+phase, with the geometric TEC prior; not with fr=free, tec3=auto or
                        propagate; needs numba. Intervals with fewer than four stations to solve
                        cannot be searched; the log gives their number
  search_npart          configurations per population of the search (512); more find the right
                        solution more often at low S/N, in proportionally more time
  search_blsnr          strongest-baseline S/N below which 'auto' searches (7.5)
  search_stsnr          median station S/N above which 'auto' searches (3); below it a single
                        interval does not determine the solution
  search_excess         'auto' searches an interval when (L - E) / sqrt(E) of its solution is below
                        this (3.5): L the log likelihood of the solution and E its expected value
                        for the true gains, sum |model|^2 / sigma^2 over the baselines. About
                        2 +- 1 for a right solution of 25 stations, lower for a wrong one; the
                        threshold grows as the square root of the number of solutions in an
                        interval above 25
  tecstep               TEC grid step (TECU; default 0.01, or finer where a grid cell would move
                        the phase by more than 0.5 rad across the band: 0.5 / (K_TEC (1/nu_min -
                        1/nu_max)) TECU, which matters below about 100 MHz; fr=tied and polalign
                        start from 0.005)
  nfft                  FFT length that sets the delay grid of the search: the delay bins are
                        1 / (nfft x channel-block width) apart. Default 1024 where that is at
                        least 6 bins per delay resolution element 1 / bandwidth (up to 170 channel
                        blocks across the band), else 2048; fr=tied and polalign use 2048. At
                        least twice the number of channel blocks across the band is always used.
                        The search cost is proportional to the number of (TEC, delay) grid cells.
                        Models without a free phase offset set their own finer grid
  bandpass              'none' (default), 'measure' or a file: an amplitude template g per station
                        and channel is multiplied into the model (V = g_p g_q M). 'measure': the
                        template is measured from the data against the model in a pass over all
                        intervals before the solve. A file: the .npz of an earlier measurement
                        (e.g. on a calibrator or a longer stretch of data; stations matched by
                        name, the frequencies interpolated, a station not in it gets the median),
                        or a text file with the columns frequency (Hz) and amplitude, one curve
                        for all stations, the international stations times bandpass_intl.
                        The fit weights a channel by w |V| |M|, so a model column without the
                        stations' bandpass and sensitivity (international stations have more
                        collecting area) gives channels and stations with a low response too
                        much weight; the template gives the optimal weights w |V|^2 and a model
                        with the amplitude scale of the data. The measurement has no
                        significance cut, so weak stations are not biased (submods.treemf.bandpass).
                        The template used is written to <h5parm>.bandpass.npz. Not for the
                        phase-difference models (rm, polalign), whose amplitude comes from the data
  bandpass_intl         bandpass with a text file: factor of the international stations' amplitude
                        (default 1; their collecting area relative to a Dutch station, about 2 in
                        LBA when the Dutch stations use 48 of their 96 antennas)
  delaycentre           centre of each station's delay window (the bound delaymax applies around it):
                        'zero' (default), 'track' (from the data: a delay track per station over
                        the whole MS, see below), 'clock' (a clock model per station with a
                        Gaussian delay prior around it, see the clock_ keys) or an h5parm with
                        delay000 (e.g. a previous solve, or a simulation truth; nearest solution
                        time, relative to the reference)
  delaytrack_search     track: half-width of the delay search (ns, default 500)
  delaytrack_tecstep    track: TEC grid step of the delay-TEC maps (TECU, default 0.02)
  delaytrack_tecwander  track: how far an interval's TEC may wander around its block's (TECU, the
                        width of the smoothing of the maps along TEC; default 0.1)
  delaytrack_block      track and delayadapt: block length (minutes, default 30)
  delaytrack_maxstep    track: largest change of the track between blocks (ns, default 15)
  delaytrack_nodetime   track: shortest node of the delay-TEC maps (s, default 16; within the
                        interval): sub-solutions shorter than that are joined for the track
  delaytrack_shortblock track: short-block length (minutes, default 15; 0: off). A station whose
                        short blocks set its delay (delaytrack_margin) gets the track through its
                        short blocks, so that it can follow a fast drift of its delay
  delaytrack_margin     track: log-likelihood margin of a decisive short block, its peak over the
                        best delay more than 30 ns away (default 30); a station needs decisive
                        short blocks in at least 60% of its short blocks with data
  delaytrack_nperm      track: shuffles of the permutation test (default 20; a station's track is
                        used only if it beats them all, else its centre stays 0)
  delaytrack_fallback   track: rounds of the bound check (see delayadapt) for the stations whose
                        track was rejected (default 2; 0: off), with at least 5 solutions at the
                        window edge: at low S/N their delay can lie beyond the bound of a window
                        centred at 0
  delayadapt            rounds of the bound check (default 0): where a station's solutions pile up at
                        one edge of its delay window within a block (at least delayadapt_frac of
                        them, default 0.1), the window there is moved by delaymax / 2 towards the
                        pile-up (never back to a centre it had) and the intervals of that block are
                        solved again
                        The delay centres and the track are written to <h5parm>.delaycentre.npz.

Terms of the phase (clocksplit; submods/treemf/clocksplit.py). For a bright calibrator: what the
clock, the TEC, the third-order ionospheric term, the phase offset and the Faraday rotation each
contribute. The TEC, offset and delay of a tec+phase+delay solve give the right phase together,
but at low frequencies they are not these terms one by one: the ionospheric phase is a little
steeper than 1 / nu, and delay and offset take that part up, so the delay follows the TEC and the
TEC is too large. After the solve the phases are described by a dispersive part 1 / nu +
C3 / nu^3 with a free TEC per solution and one C3(t) for the array, a constant offset per station
and a clock per station that is continuous and piecewise linear in time. The solutions
themselves do not change. All terms go to <h5parm>.split.h5: clock000 (s), tec000 (TECU), phase000
(the offset, rad), tec3rd000 (phase -1e21 tec3rd / nu^3) and with fr rotationmeasure000 (rad/m^2,
that of the solve), axes time,ant; and with C3(t), the errors and the rms phase per solution
between the solve and the sum of the terms to <h5parm>.split.npz. The log gives per station the
error of the clock that comes from C3(t) (from the C3(t) of the other half of the stations) and
marks stations whose slow clock drift the data do not tell from an ionospheric one. It needs a
good S/N and hours of data with a changing TEC. One direction, model tec+phase+delay, any fr and
tec3. Leave timetrack off when the clock is wanted: its running median of the delay
removes the changes with the TEC that C3(t) is found from. Keys:
  clocksplit            True: write the terms (default False)
  clocksplit_knot       time between the knots of the clocks (minutes, default 30)
  clocksplit_c3knot     time between the knots of C3(t) (minutes, default 60)
  clocksplit_ratesig    width of the prior on a change of the clock rate from one knot interval
                        to the next (ns per hour, default 10)

Clock model (delaycentre=clock; submods/treemf/clockmodel.py). The delay of a station against the
reference is mostly its clock once the large offsets are taken out. The station clocks (rubidium,
steered by GPS) drift linearly and change their rate now and then, so the delay is modelled as
continuous and piecewise linear in time over the whole MS: knots clock_minseg apart, a rate of at
most clock_ratemax between two knots, and a penalty for every knot at which the rate changes. The
solve runs twice:
1. The delay-TEC maps of the intervals (as for the track: baselines to the reference only) are
   summed over blocks of clock_block minutes, the TEC marginalised per block, and the clock model
   fitted to the block profiles. It is used for a station when its score beats the same fit on
   all delaytrack_nperm sets of profiles with every block shifted along the delay axis by a
   random amount. The delay windows of the first solve are centred on it (no prior yet). A
   station whose decisive blocks (delaytrack_margin) lie off the model does not behave as a
   clock; its windows follow the path through those blocks.
2. The clock model is fitted again per station to the delays of the first solve, which use all
   baselines of a station: a robust fit in which the solutions are a core around the model plus
   a part spread over the delay window (solutions fitted to noise). This model also exists for
   stations without baselines to the reference (a uv cut). All intervals are solved again with a
   Gaussian delay prior around it; its width is clock_sigma and the error estimate of the model
   (from the models of the even and of the odd solutions) added in quadrature. A station whose
   width would exceed half of delaymax gets no prior and keeps its windows.
The model assumes that the fitted delay is the clock. A term of the ionospheric phase that is
steeper than 1 / nu and is not in the model (tec3) is taken up by the delay, which then moves
with the TEC: at low frequencies with a large and variable TEC the clock model does not apply to
such a delay. Not with several directions. Keys:
  clock_ratemax         largest rate of the clock model (ns per hour, default 60: the 20 ns per
                        20 min quoted for the station clocks; the drifts seen in practice are
                        several times slower)
  clock_minseg          time between the knots of the model (minutes, default 30)
  clock_block           block length of the delay profiles of pass 1 and of the solved delays of
                        pass 2 (minutes, default 5)
  clock_sigma           width of the delay prior around the clock model in pass 2 (ns, default
                        5; 0: no second pass, the windows of pass 1 only). The delay also has
                        parts that the model does not follow (changes within clock_minseg), for
                        which the width has to leave room
  clock_kinkpenalty     penalty per rate change (log likelihood, default 20): a rate change is
                        taken when it gains more than this
                        delaytrack_search is the half-width of the delay search of pass 1 (500 ns
                        suits data with their clock offsets in; data from which one delay per
                        station has been taken out need about 100 ns, which leaves the noise less
                        room for a false peak). The models are written to
                        <h5parm>.delaycentre.npz (clock_*: pass 1 with the block profiles;
                        clock2_*: pass 2 with the prior widths).

Third-order ionospheric term (decameter data): the TEC phase -K_TEC TEC / nu gets a nu^-3 part
tied to it, -K_TEC TEC C3 / nu^3, with one coefficient C3 for all stations (from the plasma and
gyro frequencies; a few MHz^2 at night to tens of MHz^2 by day, and more at solar maximum). The
term adds no parameter per station. It matters at decameter wavelengths on long baselines, where
TEC, offset and delay cannot absorb it. With C3 not 0 the h5parm has the evaluated per-channel
phase in DP3's scalarphase layout (phase000, time,freq,ant,dir), since DP3's tec+phase+delay
layout has no nu^-3 term; TEC, offset, delay and C3 per solution are written to
<h5parm>.tec3.npz. Keys:
  tec3                  C3 in MHz^2 (default 0: no term, the tec+phase+delay layout), or 'auto':
                        C3 fitted from the data, one value for the array per block of tec3_block
                        minutes. For each solution interval the whole-array log likelihood is
                        profiled over the C3 grid (one solve at tec3_start, then the hard sweeps
                        at each grid value; the fits keep their priors, but the profile leaves
                        the prior penalties out, since the TEC prior favours the C3 with the
                        smallest TEC), the profiles are summed over the intervals of a block
                        (with the optional foF2 prior added once per block), and a track through
                        the blocks that changes by at most tec3_maxstep per block is taken
                        (Viterbi), interpolated linearly to the intervals, which are then solved
                        at their C3.
  tec3_max, tec3_step   auto: the C3 grid, 0 to tec3_max in steps of tec3_step (MHz^2, default 40
                        and 2.5)
  tec3_block            auto: block length (minutes, default 15)
  tec3_maxstep          auto: largest change of the track between blocks (MHz^2, default 10)
  tec3_start            auto: C3 of the solve the profile starts from, and of the delay track
                        (MHz^2, default 10)
  tec3_fof2file         auto: optional prior from an ionosonde: a text file with lines
                        '<time> <foF2 in MHz>', time as ISO 8601 UTC (2024-03-01T12:00:00) or MJD
                        (days); '#' starts a comment. Prior mean
                        tec3_fof2factor (0.16 foF2^2 + 1.6) MHz^2, Gaussian width tec3_fof2width
                        times the mean; foF2 interpolated to the block centres
  tec3_fof2factor       auto: factor on the ionosonde C3 (default 1.5: the fitted C3 is an
                        effective value, 1 to 2 times the local one)
  tec3_fof2width        auto: relative prior width (default 0.5)

Several directions (more than one model column, e.g. facet-predicted MODEL_DATA_DD* columns):
each direction is solved as a one-direction problem against the residual of the others,
D - sum over the other directions of g_p conj(g_q) M, in passes over the directions in order of
model power (brightest first). solutions_per_direction has one entry per direction (or one for
all), each dividing solint; the h5parm then has a dir axis on the finest solution-time grid, the
coarser directions repeated (as DP3: one solution per time slot when the largest entry is not a
multiple of all the others, e.g. [3,2]). The models tec+phase+delay, tec+phase, tec+delay, tec,
delay+phase and delay are supported; delaycentre and delayadapt are not. With tec3 one C3 per
interval applies to all directions: a fixed value, or with 'auto' the C3 track (as above) from
per-interval profiles of the solution at tec3_start; the intervals are then solved again at their
C3. The h5parm then has per-channel phases (phase000, time,freq,ant,dir) and <h5parm>.tec3.npz
TEC, offset and delay with a dir axis. Keys:
  dirs                  direction coordinates [[ra,dec],...] in rad, one per model column: the
                        h5parm source table and each direction's pierce points for the
                        geometric TEC prior (default: the phase centre for all, with a warning)
  delayshare            one delay per station for all directions (default True; the delay is
                        instrumental), with TEC and offset per direction; for models with a
                        delay. After a first pass with the full model per direction, the
                        delay of each station is estimated from all directions together (their
                        coherent objectives over the delay bins, summed), every direction is
                        solved again from a cold start with the delay fixed there, and later
                        passes alternate the joint update and the per-direction fits
  offsetshare           one phase offset per station for all directions (default False: an offset
                        per direction); for models with an offset. Estimated jointly from all
                        directions like the shared delay (the phase of the summed coherent sums
                        with each direction's TEC and delay removed); with delayshare too, the
                        per-direction fits are a search over TEC only
  ddpasses              most passes over the directions (default 4; at least 3 with a shared
                        delay or offset)
  ddtol                 stop when the mean change of the gains in a pass is below this (rad,
                        default 1e-3)
  profile_fits          tec3=auto and fr_kappa=auto, one direction: the fits at each grid value
                        of the C3 and kappa-factor profiles. 'local' (default): each station
                        solution is refined from its solution at the neighbouring grid value,
                        without the grid search over TEC, delay (and RM), except in the first
                        sweep at a new C3, which has the search; 'global': the full search in
                        every sweep, which costs about one solve per grid value
                        and interval (on a wide band with many channel blocks and a fine TEC
                        grid, many times the rest of the run). The profile starts from a full
                        solve either way
  tec3_ddprofile        tec3=auto: the C3 profile of an interval from 'bright' (default): the
                        brightest direction against the residual of the others, its TEC, offset
                        and delay free per station, or 'all': all directions together, one pass
                        over them at each C3 grid value. 'all' uses the signal of every
                        direction but is slow: its passes at every grid value cost about as
                        much as the rest of the solve, so the run takes about twice as long
                        as with 'bright'
Per-interval diagnostics (direction order, gain change per pass, noise variance per pass,
shared delays) are written to <h5parm>.dd.npz.

Differential Faraday rotation (model rm or rm+phase; facetselfcal soltype treemfphasediff, in
place of scalarphasediff): the data are the phase difference RR conj(LL) of the data column
(circular, or linear converted), in which the source structure, TEC and delay cancel, and the
model per station is 2 RM lambda^2 (rm) plus a constant (rm+phase). ddecal.mode may then be
phaseonly (the scalarphasediff command); the model column is not read. The h5parm has the
scalarphasediff layout (phase000, time,freq,ant,dir,pol; XX = 2 RM lambda^2 + offset, YY = 0);
RM and offset per solution are also written to <h5parm>.rm.npz. Keys:
  rmmax                 hard bound on |RM| relative to the reference: the RM search range
                        (rad/m^2, default 5)
  rmstep                RM grid step (rad/m^2, default: from the band, 0.25 rad across it)
  rmprior               'none' (default), 'geometric' (width rmsig100 (d / 100 km)^(5/6), at least
                        rmsigmin) or 'rmextract' (mean from RMextract, width rmsigma; only for data
                        without the RMextract correction applied)
  rmsig100, rmsigmin    geometric RM prior width at 100 km and its minimum (rad/m^2, 0.1, 0.005)
  rmsigma               width around the RMextract mean (rad/m^2, default 0.1)
  rmextract_sign        sign applied to the RMextract differential RM (default 1: DP3's rotation
                        convention, in which LINC applies RMextract as rotationmeasure000; not
                        verified on data)
  rmextract_ionexpath, rmextract_server, rmextract_prefix   passed to RMextract getRM (default
                        ./IONEXdata/, http://chapman.upc.es and uqrg: UPC's rapid maps; the CODE
                        ftp server, RMextract's default, was not reachable from the cluster)
  offsetsigma           rm+phase: zero-mean Gaussian prior width on the offset (rad, default none)
  pdiffamp              weight of the phase-difference phasors: 'snr' (default; 'unit' with
                        pdiffsource column): unit-modulus phasors, each weighted by its expected
                        phase concentration, from its own amplitudes and the S/N of the two hands
                        measured from the data per baseline and 5 min (the spectral shape per 16
                        channels), so the weights follow the S/N of the source both in calibrated
                        data and where the weight column follows an uncalibrated bandpass; 'unit'
                        (unit-modulus phasors with the weight column, as the
                        DATA_CIRCULAR_PHASEDIFF column) or 'product' (RR conj(LL) with its
                        amplitude as weight)
  pdifflag              form the phase difference from adjacent time slots of a baseline,
                        p_t conj(q_t+1) and p_t+1 conj(q_t) (default False): their noise is
                        independent, so a correlation between the noise of the two hands (a
                        station's X and Y noise can be correlated) does not bias weak baselines
                        towards phase 0 (RM 0, offset 0). Needs solint >= 2 and pdiffsource rrll
  pdiffsource           'rrll' (default: RR conj(LL) from the 4 correlations of the data column)
                        or 'column' (the data column is already facetselfcal's
                        DATA_CIRCULAR_PHASEDIFF; unit amplitude only)
  pdiffmodel            take the phase difference of the model column (RR conj(LL), or XX conj(YY)
                        for polalign) as the reference instead of 1 (default False). With a model
                        predicted with the full beam this removes the beam's R/L (X/Y) phase
                        difference in the source direction from the fit; the source structure
                        still cancels for an unpolarised model
  propagate_rmsigma     RM prior width around the propagated solution (rad/m^2, default 0.05)
  polalignref           polalign models: reference of the written X - Y phases. 'station' (default:
                        the fit's reference station, written as 0) or 'coremean' (the mean over the
                        detected core stations CS*, per solution: mean delay and circular mean
                        offset). Polalign is fixed only up to a phase common to all stations, so
                        both corrections align X and Y equally well. With 'coremean' the core
                        stations' X - Y phases average to 0, so their residual is no longer that
                        of a single station: a phased-up core station (a sum of the corrected
                        core stations) then carries the core mean, and solutions of different
                        runs or chunks share one reference
  minsnr                detection threshold: a station solution whose fitted model is not
                        significant (coherent signal-to-noise below minsnr) is set to RM 0, offset 0
                        (no correction) and the others are re-solved with it fixed. 'auto' (default):
                        a 1% false-alarm probability over the independent RM cells of the search
                        range; 0 disables it

Polarisation alignment (model polalign or polalign+phase; for raw LOFAR calibrator data): the
station calibration tables leave a time-constant delay between the X and Y data streams of each
station. The data are XX conj(YY) of the data column (linear, or circular converted back to
linear). For an unpolarised source the source structure, TEC and clock cancel in it, and Faraday
rotation changes only its amplitude, so the fit needs no Faraday rotation correction and, without
pdiffmodel, no model column. The model per station is 2 pi tau nu (polalign) plus a constant
(polalign+phase), for the X - Y gain phase. Polalign must be corrected before a conversion to
circular: a Faraday rotation measured on RR conj(LL) with polalign left in the data is scaled by a
frequency-dependent factor. Fit it on data without the beam applied (the beam comes before
polalign in the signal path). The beam's own X/Y phase difference toward the calibrator is taken
out with pdiffmodel and a model column predicted with the full beam, as LiLF does for its polalign
solve. Use one solution for the whole observation (solint 0), and fit polalign+phase first to
check that the offsets are close to 0. The core stations are not tied by default (each station has
its own calibration table), the delay bound defaults to 10 ns, and pdiffamp defaults to 'product'
(the |XX conj(YY)| amplitude weights the data, which are noise near the Faraday rotation nulls).
ddecal.mode may be phaseonly, scalarphase or diagonalphase. The h5parm has the LoSoTo polalign
layout (phase000, time,freq,ant,dir,pol; XX = 0, YY = -(2 pi tau nu + offset)), and the delay (s)
and offset (rad) per solution are written to <h5parm>.polalign.npz. The keys pdiffamp,
pdiffmodel, offsetsigma, delaysigma and minsnr (independent delay cells across the search range)
apply as for the rm models. Before a phase-up of the core stations (stationadder), use
polalignref=coremean: with a single reference station, the phased-up station takes on the
polalign estimation error of that reference station, and the reference the fit picks can differ
between runs.

Joint TEC and Faraday rotation fit (key fr, TEC models; in place of a separate phase-difference
solve): RR and LL of the data column (circular, or linear converted; linear data need all four
correlations) are fitted together against the model column, with the model per station
phi -/+ RM lambda^2 (RR carries +RM lambda^2), phi the TEC, offset and delay phase of the model.
The Stokes I model is enough (RR = I + V and LL = I - V; linear polarisation of the source does not
enter). The RM is per station, relative to the reference. Keys:
  fr                    'none' (default), 'free' (one RM per station and solution, fitted with the
                        other parameters) or 'tied' (the RM tied to the fitted TEC:
                        RM = kappa TEC + slow RM + term 2 - applied RM, so the fast part of the
                        Faraday rotation needs no parameters of its own)
  fr_rmmax              RM search range of the free fit (rad/m^2, default 0.5)
  fr_rmstep             RM grid step (rad/m^2, default: 0.002 or finer for a wide lambda^2 span)
  fr_output             h5parm layout: 'auto' (default: rotationmeasure for linear data,
                        diagonalphase for circular data), 'rotationmeasure' (per-channel scalar
                        phase000 as DP3's scalarphase solve, plus rotationmeasure000 as DP3's
                        faradayrotation solve, which DP3 applies as a rotation of the linear basis)
                        or 'diagonalphase'
                        (per-channel phase000 with a pol axis: XX = phi + RM lambda^2 and
                        YY = phi - RM lambda^2, that is RR and LL of circular data). All values per
                        solution are also written to <h5parm>.fr.npz. A tied solve also writes the
                        terms of the phase as separate soltabs to <h5parm>.terms.h5 (see below)
  fr_kappa              tied: kappa, the RM per slant TECU (rad/m^2 per TECU), per station and time:
                        'spinifex' (default: -2.62e-6 B_parallel[nT] at each station's pierce point,
                        from spinifex with an IONEX map and the IGRF field), a number (one value for
                        all stations), or an .npz file with times (MJD s), ant, kappa (time, ant)
                        and optionally stec (slant TEC, TECU, for term 2). With several directions
                        spinifex gives kappa per direction. 'auto': spinifex times a factor f
                        fitted per block of fr_slowblock, one value for the array (and for all
                        directions): between the tied passes the log likelihood of each interval
                        is profiled over the factor grid at the current solution (with several
                        directions from all directions together, one pass over them per grid
                        value), summed over the block, with a Gaussian prior around 1. In the
                        profile the RM centre moves with f so that the RM at the block-mean TEC
                        stays the same (the slow RM absorbs that part), so f is set by how the RM
                        follows the TEC within the block. Needs fr_npass >= 2 (with tec3=auto
                        the factor moves by at most 0.2 per update: fr_npass >= 3)
  fr_kappafactor        factor on kappa (default 1; with auto, on the spinifex kappa the fitted
                        factor multiplies)
  fr_kappamin, fr_kappamax, fr_kappastep   auto: the factor grid (default 0.6 to 1.4 in steps of
                        0.05; the factor is refined between the grid values)
  fr_kappasigma         auto: width of the Gaussian prior on the factor around 1 (default 0.1;
                        'none': flat)
  fr_term2              tied: 'spinifex' (default) adds the part of the RM that the interferometric
                        TEC cannot carry, (kappa_station - kappa_ref) times the slant TEC of the
                        reference (from spinifex or the fr_kappa file), as the centre of the slow
                        RM; 'none' leaves it to the slow RM
  fr_slowblock          tied: block length of the slow RM (minutes, default 30): one RM per station
                        and block, from the residuals of all solutions in the block. The slow RM
                        absorbs what the tie and term 2 do not describe (map errors, a slowly
                        changing field)
  fr_npass              tied: the most passes over all solutions with the tie (default 3); the
                        first starts from a pass with a free RM, the slow RM is updated between the
                        passes
  fr_tol                tied: stop the passes when the slow-RM update moves the RR-LL phase by less
                        than this (rad, the largest change over stations and blocks, at the lowest
                        frequency; default 0.05; 0: always fr_npass passes). With fr_kappa=auto or
                        tec3=auto the kappa factor and C3 must also be unchanged by the update
  fr_slowsigma          tied: width (rad/m^2) of a Gaussian prior on the slow RM of each station
                        relative to the reference, centred on term 2: a number, 'none' (flat) or
                        'auto' (default: 0.02 with fr_term2=spinifex, none with fr_term2=none,
                        where the slow RM also carries the part term 2 describes). It
                        shrinks the first estimate (the median over the block of the free-pass RM
                        minus the tie, by its uncertainty from the scatter) and enters each
                        slow-RM update, where it also chooses between likelihood peaks: a
                        station that the data do not constrain stays near term 2 instead of
                        taking a noise peak
  fr_warmstart          tied, one direction: each tied pass starts every interval from the previous
                        pass's solution (hard sweeps only, without the mean-field start-up; default
                        True)
  fr_applied            tied: an RM correction already in the data (for example from the
                        pipeline, or an earlier facetselfcal phase-difference solve) removes part of
                        the RM that the tie describes, so it must be added back: 'none' (default:
                        the data carry the full Faraday rotation), a list of h5parms with
                        rotationmeasure soltabs (summed), or 'spinifex' (recomputed as a proxy).
                        The applied RM is taken as that of the phase centre for all directions.
                        On data with an RM correction and without fr_applied, use fr=free
  fr_appliedsolve       tied: the corrections of an earlier direction-independent tied solve
                        (TEC and Faraday rotation towards its direction) are in the data, and this
                        solve fits what is left, for example per facet direction. The tie of the
                        residual, kappa_d TEC, then misses (kappa_d - kappa_0) TEC_0 + term 2_d -
                        term 2_0, which is added from the earlier solve: an h5parm with a tec000
                        soltab and one direction (the <h5parm>.terms.h5 of the earlier solve, or
                        the <h5parm>.split.h5 of a solve with clocksplit; kappa_0 and the slant TEC
                        of term 2_0 are recomputed with spinifex towards that direction, kappa_0
                        times the earlier solve's factor from the file's table sol000/treemf_kappa;
                        this assumes the earlier solve took kappa from spinifex, fr_kappa=spinifex
                        or auto), or the <h5parm>.fr.npz of the earlier solve (its own TEC, kappa
                        times the kappa factor, and slant TEC; needed when the earlier solve used a
                        number or a file for fr_kappa).
                        Needs fr_applied=none and fr_term2=none: the applied RM and term 2 are
                        part of the earlier correction. The slow RM then fits only what differs
                        from the earlier solve's, so a narrow fr_slowsigma suits it.
                        Default 'none'
  fr_ionexdir, fr_ionexprefix, fr_ionexserver, fr_height   spinifex options: IONEX directory
                        (default ./IONEXdata/), prefix (default uqr), server and single-layer
                        height (km; default: spinifex's)

The terms of a tied solve, <h5parm>.terms.h5: the solved values themselves, one soltab per term
with axes time,ant,dir and the weights of the solve: tec000 (TECU; phase -K TEC / nu),
phase000 (the frequency-independent offset, rad), delay000 (s; phase 2 pi nu delay),
rotationmeasure000 (rad/m^2) and, when a third-order term was used, tec3rd000 (LoSoTo's
definition, phase -1e21 tec3rd / nu^3, tec3rd = K TEC C3 / 1e21). Per channel the sum of
tec000, tec3rd000, phase000 and delay000 is the phase000 of the h5parm (modulo 2 pi), and
rotationmeasure000 its rotationmeasure000 (fr_output=rotationmeasure); with diagonalphase
the RR and LL phases are that sum plus and minus RM lambda^2. DP3 applies the soltabs one by one
with applycal; on circular data apply the h5parm itself instead (DP3 applies a rotationmeasure
soltab as a rotation of the linear basis). The file can be given as fr_appliedsolve of a later
solve (one direction). It also holds the table sol000/treemf_kappa (a dataset next to antenna and
source, not a soltab, so applycal and the mergers do not see it): per solution interval the time
(interval centre, MJD s) and the factor on the spinifex kappa (fitted factor of fr_kappa=auto times
fr_kappafactor), with the attributes kappa_source (fr_kappa) and kappa_auto. <h5parm>.split.h5
of a tied solve holds the same table.
  fr_spinifex_step      time step of the spinifex evaluation, interpolated to the solutions
                        (s, default 300)
  fr_ddfree             several directions with fr=free: 'shared' (default: the brightest
                        one RM per station for all directions, a direction-independent Faraday
                        rotation, started from the brightest direction and then estimated from
                        the residuals of all directions between the passes) or 'direction' (a
                        free RM per direction).
                        With fr=tied every direction has its own RM through its own TEC and kappa,
                        with one slow RM per station for all directions
The tie holds while the geomagnetic field is quiet: during geomagnetic storms B_parallel, and
so kappa, can change faster than the IGRF field and the slow RM follow; use fr=free there.
With delaycentre=track the delay track combines RR and LL into one coherent sum per station and
interval, after taking out the RM (and an R - L phase) estimated from the model-free RR conj(LL).
The track ties the core stations also with tiecore=False: each station's track uses its baselines
to the whole core, which weak stations need.
With tec3=auto the C3 track comes from profiles with a free RM before the first pass, and is
updated between the tied passes; with fr_kappa=auto as well, C3 and the kappa factor are profiled
together: with one direction a 2-D profile per interval (C3 x factor) on a window around the
current solution (C3 within tec3_maxstep, the factor within 0.2), from which the C3 track and the
factors per block are taken alternately until neither changes; the window moves with every
update. With several directions the factor comes from all directions, then the C3 profile
(tec3_ddprofile) at the new factors. The 2-D profile costs about (C3 values x factor values in
the window) warm-started runs per interval and update.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from submods.treemf import bandpass as bpmod  # noqa: E402
from submods.treemf import clockmodel as clk  # noqa: E402
from submods.treemf import clocksplit as csp  # noqa: E402
from submods.treemf import parset as ps  # noqa: E402
from submods.treemf import timeaxis as ta  # noqa: E402
from submods.treemf.delaytrack import (BlockStack, check_bound, interval_maps, peak_margin,  # noqa: E402
                                       to_intervals, viterbi)
from submods.treemf.directions import (DDSolve, c3_profile_all, c3_profile_bright,  # noqa: E402
                                       model_powers)
from submods.treemf.faraday import FrFitter, applied_solve_rm, joint_rm_step, slow_rm_blocks  # noqa: E402
from submods.treemf.feed import CAP_FRACTION, CAP_MAX, SlotFeed, interval_bytes  # noqa: E402
from submods.treemf.fitter import C_LIGHT, K_TEC, FftFitter, refine_compiled  # noqa: E402
from submods.treemf.h5out import (add_rotationmeasure, diagonal_pols, solution_times,  # noqa: E402
                                  write_h5parm, write_h5parm_phase, write_h5parm_phasediff,
                                  write_h5parm_terms)
from submods.treemf.msio import (SEQUENTIAL_STMANS, MsInfo, SnrTable, close_ms,  # noqa: E402
                                 raw_reduced, read_slots)
try:
    from submods.runtime_utils import allocated_cpu_count  # noqa: E402
except ImportError:  # e.g. facetselfcal not importable inside the DP3 Python step
    def allocated_cpu_count():
        """Cores in the CPU affinity of this process (fallback: all cores)."""
        try:
            return len(os.sched_getaffinity(0)) or 1
        except (AttributeError, OSError):
            return os.cpu_count() or 1
from submods.treemf.pipeline import JobList, PassPipeline  # noqa: E402
from submods.treemf import search as srch  # noqa: E402
from submods.treemf.prior import Prior, geometric_tec_sigma, geometry  # noqa: E402
from submods.treemf.solver import (_empty_gains, _gains, _z, array_objective, bulk_kernels,  # noqa: E402
                                   build_nodes, converge, isolate, node_snr, noise_var, noise_var_scaled,
                                   phasediff_amplitude, treemf)

IGNORED = {"type", "solveralgorithm", "maxiter", "tolerance", "stepsize", "propagatesolutions",
           "propagateconvergedonly", "max_tec_delay_wraps", "datause", "detectstalling",
           "approximatetec", "maxapproxiter", "approxtolerance", "flagunconverged",
           "flagdivergedonly", "phasereference", "smoothnessconstraint",
           "smoothnessreffrequency", "smoothnessrefdistance", "smoothnessspectralexponent",
           "antenna_smoothness_factors", "minvisratio", "usebeammodel", "keepmodel"}
MODELS = {"tec+phase+delay": (True, True, True), "tec+phase": (True, True, False),
          "tec+delay": (True, False, True), "tec": (True, False, False),
          "delay+phase": (False, True, True), "delay": (False, False, True),
          "rm": (True, False, False), "rm+phase": (True, True, False),
          "polalign": (False, False, True), "polalign+phase": (False, True, True)}
POLALIGN_DELAYMAX = 10.0  # ns: default delay bound of the polalign models
TREEMF_DEFAULTS = dict(model="tec+phase+delay", maxmem=None, readahead="auto", delaymax=70.0, delaysigma=None, tecmax=4.0, tecprior="geometric",
                       tecsig100=0.25, tecsigmin=0.02, priorcal=None, height=300.0,
                       propagate=False, propagate_tecsigma=0.1, propagate_delaysigma=5.0,
                       nchunk=None, tiecore=True, ref="core", nsweep=30, T0=3.0, tecstep=None,
                       search="none", search_npart=512, search_blsnr=7.5, search_stsnr=3.0, search_excess=3.5,
                       timetrack=False, timetrack_iter=3, timetrack_slow=300.0,
                       timetrack_maxwindow=1800.0, timetrack_window=0, timetrack_tecrange=2.0,
                       timetrack_ratemax=3e-3, timetrack_delaywin=10.0, timetrack_delaymodel="auto", timetrack_nchan="auto",
                       timetrack_look=2, timetrack_partnerweight=True, timetrack_ncand=64, timetrack_maxiter=6, timetrack_tol=0.1,
                       timetrack_joint=True, timetrack_flagtime=0.0, timetrack_undetected="solve",
                       timetrack_rmfit=True, timetrack_rmfitmax=0.5,
                       nfft=None, bandpass="none", bandpass_intl=1.0,
                       geometry_time="interval", rmmax=5.0, rmstep=None, rmprior="none",
                       rmsig100=0.1, rmsigmin=0.005, rmsigma=0.1, rmextract_sign=1.0,
                       rmextract_ionexpath="./IONEXdata/", rmextract_server="http://chapman.upc.es",
                       rmextract_prefix="uqrg", offsetsigma=None, pdiffamp="auto", pdiffsource="rrll",
                       pdiffmodel=False, pdifflag=False, polalignref="station", propagate_rmsigma=0.05, minsnr="auto",
                       delaycentre="zero",
                       delaytrack_search=500.0, delaytrack_tecstep=0.02,
                       delaytrack_tecwander=0.1, delaytrack_block=30.0,
                       delaytrack_maxstep=15.0, delaytrack_shortblock=15.0, delaytrack_margin=30.0,
                       delaytrack_nodetime=16.0,
                       delaytrack_nperm=20, delaytrack_fallback=2, delayadapt=0, delayadapt_frac=0.1,
                       clock_ratemax=60.0, clock_minseg=30.0, clock_block=5.0, clock_sigma=5.0,
                       clock_kinkpenalty=20.0,
                       clocksplit=False, clocksplit_knot=30.0, clocksplit_c3knot=60.0, clocksplit_ratesig=10.0,
                       tec3=0.0, tec3_max=40.0, tec3_step=2.5, tec3_block=15.0, tec3_maxstep=10.0,
                       tec3_start=10.0, tec3_fof2file=None, tec3_fof2factor=1.5,
                       tec3_fof2width=0.5, dirs=None, delayshare=True, offsetshare=False,
                       ddpasses=4, ddtol=1e-3, tec3_ddprofile="bright", profile_fits="local",
                       fr="none", fr_rmmax=0.5, fr_rmstep=None, fr_output="auto",
                       fr_kappa="spinifex", fr_kappafactor=1.0, fr_slowblock=30.0, fr_npass=3,
                       fr_tol=0.05, fr_warmstart=True, fr_slowsigma="auto",
                       fr_term2="spinifex", fr_applied="none", fr_appliedsolve="none", fr_ionexdir="./IONEXdata/",
                       fr_ionexprefix="uqr", fr_ionexserver=None, fr_height=None,
                       fr_spinifex_step=300.0, fr_ddfree="shared", fr_kappamin=0.6,
                       fr_kappamax=1.4, fr_kappastep=0.05, fr_kappasigma=0.1)
FR_MODES = ("none", "free", "tied")
FR_SLOWSIGMA_AUTO = 0.02  # rad/m^2: fr_slowsigma=auto with fr_term2=spinifex

# shared with the worker processes (set before forking)
G = {}

# Memory of a worker process, for the number of processes run at the same time. Measured peak
# resident memory of one solution interval (HBA, 62 antennas, 240 channels, 4 correlations, 1 and
# 13 directions, intervals of 4 and 16 slots, Sisco model columns): per direction about 13.5 MB
# per antenna, the decoder of a Sisco model column that a process reads itself (none with the
# read-ahead, where the reader processes hold them), plus about 140 bytes per visibility (row x
# channel) of the interval. Used until a worker has reported its measured peak. The memory of the
# main process is not part of it: a forked worker shares those pages (until one of the two writes to
# them), so they are in memory once, however many workers run.
MEM_BYTES_PER_ANT = 15e6
MEM_BYTES_PER_VIS = 160
# The same for several directions (directions.DDSolve), bytes per visibility: per hand (1, or 2 with
# the RR/LL axis) MEM_BYTES_PER_VIS once (data, residual, sums of one direction, temporary arrays)
# and MEM_DIR_FR or MEM_DIR per direction for the converted model (joint Faraday rotation fit: the
# columns converted one at a time; other fits: all at once); MEM_DIR_READ per direction for the raw
# columns where the process reads them itself. The shared terms (delay, offset) hold the sums of
# all directions at the same time: at most MEM_SUMS_PER_VIS per hand and direction, less where a
# solution covers several slots.
MEM_DIR_FR, MEM_DIR, MEM_DIR_READ, MEM_SUMS_PER_VIS = 10, 40, 72, 32
# fraction of the memory available on the node that the worker processes may use together
MEM_FRACTION = 0.8
# from this expected memory per process on, every job runs in a new worker process: a process
# that solves several intervals keeps part of the memory of the earlier ones (13 directions:
# 14 GB for one interval, 18 GB for two)
MEM_FRESH_BYTES = 1e9
# threads of the main process that add the interval maps of the delay track and the clock model
# to the block sums (BlockStack.add; more gave no gain in a test with 26 stations)
STACK_THREADS = 8


def _available_memory(maxmem_gb):
    """(bytes available to this process and its workers or None, limiting source)."""
    try:
        from submods.wsclean_memory import available_memory
        avail, _, limiting = available_memory(maxmem_gb)
        return avail, limiting
    except ImportError:
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) * 1024
                        if maxmem_gb is not None:
                            return min(avail, int(maxmem_gb * 1e9)), "treemf.maxmem"
                        return avail, "node MemAvailable"
        except (OSError, ValueError):
            pass
    return (None if maxmem_gb is None else int(maxmem_gb * 1e9)), "treemf.maxmem"


def _own_rss(field="VmRSS"):
    """Resident memory of this process in bytes (0 if unknown); field RssAnon: only its anonymous
    private memory."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def _fork_base():
    """
    Resident memory a worker forked now starts with (bytes): the anonymous private memory of this
    process, whose pages the worker maps after the fork. Not this process's shared memory (the
    block sums of the delay track, delaytrack.shared_zeros) nor its file pages: the worker maps
    those only when it touches them.
    """
    return _own_rss("RssAnon") or _own_rss()


def worker_memory(label):
    """
    Expected peak of the own memory of one worker process of the pool `label` (what it does not
    share with the main process, _job_peak): 1.1 x the largest peak measured in an earlier pool
    with that label, else the estimate from the largest interval (visibilities x directions x
    polarisations). (bytes, 'measured' or 'estimated').
    """
    measured = G.get("worker_peak", {}).get(label.split(" (")[0])
    if measured is not None:
        return int(1.1 * measured), "measured"
    return estimated_memory(), "estimated"


def estimated_memory():
    """worker_memory's estimate from the largest interval (bytes)."""
    c, S = G["c"], G["S"]
    tm = c["treemf"]
    fr = tm.get("fr", "none") != "none"
    npol = 2 if fr else 1
    ndir = max(1, c.get("ndir", 1))
    per_ant = 0.0 if G.get("feed_active") else MEM_BYTES_PER_ANT
    vis = npol * MEM_BYTES_PER_VIS
    if ndir > 1:
        vis += npol * ndir * (MEM_DIR_FR if fr else MEM_DIR)
        if not G.get("feed_active"):
            vis += ndir * MEM_DIR_READ
        if tm.get("delayshare_used") or tm.get("offsetshare_used"):
            vis += npol * MEM_SUMS_PER_VIS * sum(min(1.0, n / S["solint"]) for n in c["nsubs"])
    est = npol * ndir * per_ant * S.get("nant", 1) + vis * S.get("interval_vis", 0)
    return int(est)


def physical_cores():
    """Physical cores this process may use (CPU affinity; hyperthreads of a core counted once), at
    most the CPU quota of its cgroups."""
    try:
        cpus = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        cpus = range(os.cpu_count() or 1)
    cores = set()
    for k in cpus:
        try:
            with open(f"/sys/devices/system/cpu/cpu{k}/topology/thread_siblings_list") as f:
                cores.add(f.read().strip())
        except OSError:
            cores.add(k)
    n = len(cores)
    try:
        from submods.wsclean_memory import _cgroup_dirs
        dirs = [d for d, version in _cgroup_dirs() if version == 2]
    except ImportError:
        dirs = []
    for d in dirs:
        try:
            with open(os.path.join(d, "cpu.max")) as f:
                quota, period = f.read().split()[:2]
            if quota != "max":
                n = min(n, int(np.ceil(int(quota) / int(period))))
        except (OSError, ValueError):
            pass
    return max(1, n)


def max_processes():
    """The most worker processes at a time: numthreads, and for several directions at most the
    physical cores. Those workers go through GBs of visibilities all the time, and the memory
    bandwidth of a node is used up before its cores are: a second process per core adds nothing."""
    c = G["c"]
    if c.get("ndir", 1) <= 1:
        return c["nproc"]
    if "cores" not in G:
        G["cores"] = physical_cores()
    return max(1, min(c["nproc"], G["cores"]))


def pool_size(njobs, label):
    """
    Number of worker processes for njobs jobs: max_processes, at most njobs, and at most as many
    as fit in MEM_FRACTION of the memory available on the node (MemAvailable, the job's cgroup
    or SLURM limit, treemf.maxmem) at worker_memory(label) each; at least 1. Returns (number of
    processes, expected bytes per process).
    """
    c = G["c"]
    want = max(1, min(max_processes(), njobs))
    per, how = worker_memory(label)
    if want == 1:
        return 1, per
    avail, limiting = _available_memory(c["treemf"]["maxmem"])
    if avail is None:
        return want, per
    n = max(1, min(want, int(MEM_FRACTION * avail // max(per, 1))))
    key = label.split(" (")[0]
    if G.get("mem_reported", {}).get(key) != n:
        G.setdefault("mem_reported", {})[key] = n
        print(f"memory ({label}): {avail / 1e9:.1f} GB available ({limiting}), {how} {per / 1e9:.2f} GB "
              f"per process: {n} processes" + (f" (numthreads {c['nproc']})" if n < want else ""),
              flush=True)
        if per > MEM_FRACTION * avail:
            print(f"WARNING: one process ({per / 1e9:.1f} GB) may not fit in the available memory; "
                  f"use a shorter solint, fewer directions or a node with more memory", flush=True)
    return n, per


def _job_peak(base):
    """
    Peak own memory (bytes) of this worker process: its peak resident memory minus `base`, its
    resident memory at the start (the pages of the main process it maps after the fork, which are
    in memory once however many workers map them). The peak resident memory itself counts the
    private memory of the main process again in every worker. Not in it: the pages of the main
    process a worker keeps after the main process wrote to them or freed them (copy on write); the
    memory available on the node, re-read before every start, covers those. (The block sums of the
    delay track, which the main process writes throughout the pass, are shared memory: not copied,
    and not mapped by the workers.) Nor is the shared memory this process maps itself: the ring of
    the read-ahead is counted once, with the read-ahead (SlotFeed.memory; _ring_done).
    """
    return max(0, max(G.get("ring_peak", 0), _peak_without_shared()) - base)


def _peak_without_shared():
    """Peak resident memory of this process (since _ring_done, if that was called) minus the
    shared memory it maps now (bytes)."""
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 - _own_rss("RssShmem")


def _ring_done(feed, i):
    """
    Worker: interval i of the read-ahead is converted. Its ring pages count in the peak resident
    memory of this process, and may be unmapped before the job ends (SlotFeed.free, once the whole
    pass is converted): then nothing tells at the end how much of the peak they were. So the peak
    up to here is noted without them (G['ring_peak']), this process drops them (SlotFeed.done), and
    the kernel's peak counter starts again. Where it cannot be reset the peak of the job includes
    the ring: too large, which is safe.
    """
    G["ring_peak"] = max(G.get("ring_peak", 0), _peak_without_shared())
    feed.done(i)
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


# resident memory of a pool worker before its first job (the pages of the main process it maps)
_WORKER_BASE = None


def _tracked_call(job):
    """Worker: G['pool_fun'](job) and the peak own memory of this process so far (bytes,
    _job_peak)."""
    global _WORKER_BASE
    if _WORKER_BASE is None:
        _WORKER_BASE = _own_rss()
    res = G["pool_fun"](job)
    return res, _job_peak(_WORKER_BASE)


def _run_job(fun, idx, job, q):
    """Child process of _scheduled_map: put (idx, ok, result or traceback, peak own memory) on q."""
    import traceback
    base = _own_rss()
    try:
        res = fun(job)
        q.put((idx, True, res, _job_peak(base)))
    except BaseException:
        q.put((idx, False, traceback.format_exc(), 0))


def _proc_own(pid, base):
    """Own memory of the running worker pid (bytes): its resident memory above base, what it
    mapped of the main process when it was forked (_fork_base), without the shared memory (the ring
    of the read-ahead; as _job_peak); 0 if it has ended.
    From /proc/<pid>/status, which is cheap to read (the private memory in
    /proc/<pid>/smaps_rollup takes about 0.1 s for a process of several GB, too slow for every
    running process before every start)."""
    return max(0, _proc_rss(pid) - base - _proc_rss(pid, "RssShmem"))


def _proc_rss(pid, field="VmRSS"):
    """Resident memory (or another field of /proc/<pid>/status) of process pid in bytes (0 if it
    has ended)."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def readahead_wanted():
    """Whether the passes over the intervals use the read-ahead (treemf.readahead; feed.SlotFeed)."""
    c, S = G["c"], G["S"]
    tm, info = c["treemf"], S["info"]
    if tm["readahead"] is False or tm["kind"] != "tec" or not info.sorted:
        return False
    if tm["readahead"] is True:
        return True
    cols = c["modelcolumns"] if c["ndir"] > 1 else [c["modelcolumn"]]
    return any(info.stman.get(col) in SEQUENTIAL_STMANS for col in cols)


def make_feed(needs, label):
    """
    The read-ahead (feed.SlotFeed, not started) for jobs that read the solution intervals
    `needs` (a list per job, in job order), or None: not wanted (readahead_wanted), or a job
    reads more intervals than the read-ahead holds (CAP_MAX, and CAP_FRACTION of the memory
    available).
    """
    if not readahead_wanted():
        return None
    c, S = G["c"], G["S"]
    tm, info = c["treemf"], S["info"]
    order = [i for iv in needs for i in iv]
    if len(order) < 2 or len(set(order)) != len(order):
        return None
    cols = c["modelcolumns"] if c["ndir"] > 1 else [c["modelcolumn"]]
    reduce = raw_reduced(None, tm["fr"] != "none")
    per = interval_bytes(info, S["solint"], len(cols), reduce)
    avail, _ = _available_memory(tm["maxmem"])
    cap = CAP_MAX if avail is None else int(CAP_FRACTION * avail // max(per, 1))
    cap = min(max(cap, 2), CAP_MAX, len(order))
    if max(len(iv) for iv in needs) > cap:
        return None
    key = label.split(" (")[0]
    if key not in G.setdefault("feed_reported", set()):
        G["feed_reported"].add(key)
        print(f"read-ahead ({label}): {len(cols) + 1} reader processes (one per column), {cap} intervals "
              f"of {per / 1e6:.0f} MB ahead of the solve", flush=True)
    return SlotFeed(info, S["solint"], order, c["datacolumn"], cols, c["weightcolumn"], reduce, cap)


def read_interval(i, modelcolumn, **kw):
    """
    msio.read_slots of solution interval i with the run's data and weight columns and uv cuts
    (kw: its other arguments), on the columns from the read-ahead when it holds the interval.
    """
    c, S = G["c"], G["S"]
    info, solint = S["info"], S["solint"]
    s0 = i * solint
    feed, raw = G.get("feed"), None
    if feed is not None:
        cols = list(modelcolumn) if isinstance(modelcolumn, (list, tuple)) else [modelcolumn]
        raw = feed.take(i, c["datacolumn"], cols, c["weightcolumn"],
                        raw_reduced(kw.get("pdiff"), kw.get("fr", False)))
    try:
        return read_slots(info, s0, min(s0 + solint, info.nslot), c["datacolumn"], modelcolumn,
                          c["weightcolumn"], c["uvlmin"], c["uvlmax"], c["uvmmin"], c["uvmmax"], raw=raw,
                          **kw)
    finally:
        if raw is not None:
            _ring_done(feed, i)


def _scheduled_map(fun, jobs, label, nmax, expected, ordered):
    """
    parallel_map for jobs (pipeline.JobList) of MEM_FRESH_BYTES or more: every job in its own forked process, at
    most nmax at a time. The memory of a job is its own memory (_proc_own while it runs, _job_peak
    when it has finished), not the pages of this process that it shares after the fork; the growth
    of this process during the pool (e.g. the block sums of the delay track) counts once. A job is started only when (1) the
    running jobs (each its expected peak or its current memory, whichever is larger), the growth of
    this process and the new job fit in MEM_FRACTION of the memory available at the start (node,
    cgroup, SLURM, ulimit, treemf.maxmem), and (2) the memory
    available on the node at that moment (re-read before every start) covers the expected peak of
    the new job, the growth still expected of the running ones and a reserve of 1 - MEM_FRACTION.
    The expected peak is the estimate until a job has finished, then 1.1 x the largest measured
    peak. When the available memory still drops below half the reserve, or the running jobs and
    the growth of this process use more than was available at the start, the job started last is
    stopped and run again later,
    with fewer jobs at a time. A job killed by the system (out of memory) is run again once, with
    fewer jobs at a time; a second kill is an error.
    With a read-ahead a job is started when its intervals have been read; the memory of the readers
    and of the read-ahead counts as that of the running jobs. `jobs` decides which job can start
    (several passes in one pool: pipeline.PassPipeline, whose results are yielded as they finish).
    """
    import queue
    c = G["c"]
    maxmem = c["treemf"]["maxmem"]
    key = label.split(" (")[0]
    peaks = G.setdefault("worker_peak", {})
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    avail0, _ = _available_memory(maxmem)
    budget = None if avail0 is None else MEM_FRACTION * avail0  # for all running jobs together
    reserve = None if avail0 is None else (1 - MEM_FRACTION) * avail0
    running, order, done, killed, base = {}, [], {}, {}, {}
    own0 = _own_rss()
    nout, most, limit, npassed = 0, 0, nmax, 0

    def fits(extra):
        """Whether `extra` bytes fit next to the running jobs."""
        rss = [_proc_own(p.pid, base[i]) for i, p in running.items()]
        # the budget covers fixed limits (--max-memory-GB, SLURM), which do not see the
        # memory of the running jobs; the memory available now covers other programs
        if sum(max(expected, r) for r in rss) + extra + max(0, _own_rss() - own0) + jobs.feed_memory() > budget:
            return False
        avail, _ = _available_memory(maxmem)
        growth = sum(max(0, expected - r) for r in rss)
        return avail is None or avail - growth - extra >= reserve

    try:
        jobs.start(q, ctx)
        while jobs.left() or running:
            jobs.open_feeds(lambda extra: budget is None or fits(extra))
            while len(running) < limit:
                idx = jobs.next()
                if idx is None or (running and budget is not None and not fits(expected)):
                    break
                job = jobs.take(idx)
                p = ctx.Process(target=_run_job, args=(fun, idx, job, q))
                base[idx] = _fork_base()
                p.start()
                running[idx] = p
                order.append(idx)
                most = max(most, len(running))
            if G.get("feed_active") and jobs.dead():
                # the worker processes read the MS themselves from here on: their memory is that
                # of a run without the read-ahead
                G["feed_active"] = False
                expected = max(expected, estimated_memory())
            try:
                msg = q.get(timeout=1.0)
            except queue.Empty:
                jobs.check()
                if not running and jobs.stuck():
                    raise RuntimeError(f"treeMF ({label}): jobs left that wait for a block that is not released")
                for idx, p in list(running.items()):
                    if p.exitcode is None or p.exitcode == 0:
                        continue  # running, or finished with its result still on the way
                    running.pop(idx)
                    order.remove(idx)
                    if p.exitcode == -9 and not killed.get(idx):
                        killed[idx] = True
                        jobs.again(idx)
                        limit = max(1, len(running))
                        print(f"WARNING: memory ({label}): a process was killed by the system (out of "
                              f"memory); its job runs again later, at most {limit} at a time", flush=True)
                    else:
                        raise RuntimeError(f"treeMF worker ({label}, job {idx}) ended with exit code "
                                           f"{p.exitcode}" + (" (killed twice, probably out of memory: use "
                                                              "a node with more memory or "
                                                              "--max-memory-GB)" if p.exitcode == -9 else ""))
                if reserve is not None and len(running) > 1:
                    avail, _ = _available_memory(maxmem)
                    used = sum(_proc_own(p.pid, base[i]) for i, p in running.items()) + max(0, _own_rss() - own0)
                    if (avail is not None and avail < 0.5 * reserve) or used > avail0:
                        idx = order.pop()
                        p = running.pop(idx)
                        p.terminate()
                        p.join()
                        jobs.again(idx)
                        limit = max(1, len(running))
                        print(f"WARNING: memory ({label}): {avail / 1e9:.1f} GB left; stopped a job to run it "
                              f"again later, at most {limit} at a time", flush=True)
                continue
            if isinstance(msg[0], str):  # from the read-ahead
                jobs.feed_message(msg)
                continue
            idx, ok, res, rss = msg
            jobs.finished(idx)
            p = running.pop(idx)
            order.remove(idx)
            p.join()
            if not ok:
                raise RuntimeError(f"treeMF worker ({label}, job {idx}) failed:\n{res}")
            peaks[key] = max(peaks.get(key, 0), rss)
            expected = int(1.1 * peaks[key])
            if jobs.passes_done > npassed:  # a fewer-at-a-time limit holds for one pass
                npassed, limit = jobs.passes_done, nmax
            if ordered:
                done[idx] = res
                while nout in done:
                    yield done.pop(nout)
                    nout += 1
            else:
                yield res
    finally:
        for p in running.values():
            p.terminate()
            p.join()
        jobs.close()
        q.close()
    grown = _own_rss() - own0
    print(f"memory ({label}): peak {peaks.get(key, 0) / 1e9:.2f} GB per process (its own memory), at most "
          f"{most} at a time" + (f"; main process +{grown / 1e9:.1f} GB" if grown >= 0.5e9 else ""),
          flush=True)


def parallel_map(fun, jobs, label, ordered=False, chunksize=1, intervals=None):
    """
    fun(job) for every job, in worker processes (forked, so fun and the data in G are shared),
    as many as pool_size allows: yields the results (in job order with ordered, else as they
    finish). With MEM_FRESH_BYTES or more per process each job runs in its own process (also
    with one process), so the memory of a job is returned before the next starts, and jobs are
    started as the memory on the node allows (_scheduled_map). Records the largest peak memory
    per process under label.
    intervals: job -> the solution intervals whose data fun(job) reads through read_interval
    (None: not known). Their columns then come from the read-ahead where that is used (make_feed),
    with every job in its own process.
    """
    jobs = list(jobs)
    chunks = [jobs[k:k + chunksize] for k in range(0, len(jobs), chunksize)]
    feed, needs = None, None
    if intervals is not None and len(jobs) > 1:
        needs = [[int(i) for j in chunk for i in intervals(j)] for chunk in chunks]
        feed = make_feed(needs, label)
    G["feed_active"] = feed is not None
    nproc, per = pool_size(len(jobs), label)
    fresh = per >= MEM_FRESH_BYTES or feed is not None
    if len(jobs) == 0 or (nproc <= 1 and (len(jobs) == 1 or not fresh)):
        for j in jobs:
            yield fun(j)
        return
    close_ms()  # the worker and reader processes open the MS themselves
    if fresh:
        nmax = max(1, min(max_processes(), len(chunks)))
        G["feed"] = feed
        try:
            for out in _scheduled_map(lambda chunk: [fun(j) for j in chunk], JobList(chunks, feed, needs),
                                      label, nmax, per, ordered):
                yield from out
        finally:
            G["feed"] = None
        return
    G["pool_fun"] = fun
    peak = G.setdefault("worker_peak", {})
    with mp.get_context("fork").Pool(nproc) as pool:
        it = (pool.imap if ordered else pool.imap_unordered)(_tracked_call, jobs, chunksize=chunksize)
        for res, rss in it:
            key = label.split(" (")[0]  # the same for every pass ("profiles (update 2)")
            peak[key] = max(peak.get(key, 0), rss)
            yield res


def pipeline_map(fun, npass, intervals, block_of, label):
    """
    npass passes over the solution intervals in one pool, pipelined per block
    (pipeline.PassPipeline; every job in its own process, as the memory allows: _scheduled_map).
    Returns (pipe, results): pipe.open_block(p, b, state) releases pass p of block b, and the
    generator results yields fun((feed, p, interval, state)) as the jobs finish; the blocks whose
    last result it has just yielded can be released for the next pass before it is resumed. None
    for jobs that are small enough for a pool of processes that solve several intervals each.
    """
    needs = [[i] for i in intervals]
    pipe = PassPipeline(npass, intervals, block_of, lambda: make_feed(needs, label))
    fed = pipe.feeds[0] is not None
    G["feed_active"] = fed
    if not fed and worker_memory(label)[0] < MEM_FRESH_BYTES:
        return None
    _, per = pool_size(len(intervals), label)
    close_ms()  # the worker and reader processes open the MS themselves
    nmax = max(1, min(max_processes(), npass * len(intervals)))
    return pipe, _scheduled_map(fun, pipe, label, nmax, per, False)


def as_bool(v):
    return str(v).strip().lower() in ("1", "true", "yes", "t")


def configure(kv):
    """Check the arguments and collect the configuration."""
    pre = ps.solve_step_prefix(kv)
    msin = ps.parse_list(kv.get("msin", kv.get("msin.name", "")))
    if len(msin) != 1:
        raise ValueError(f"exactly one input MS is supported, got msin={msin}")
    mode = kv.get(pre + "mode", "").lower()
    model_key = kv.get(pre + "treemf.model", "")
    rm_model = model_key.startswith("rm")
    pa_model = model_key.startswith("polalign")
    if mode not in ("tec+phase+delay", "treemf") and not (
            rm_model and mode in ("phaseonly", "scalarphase", "treemfphasediff")) and not (
            pa_model and mode in ("phaseonly", "scalarphase", "diagonalphase")):
        raise ValueError(f"{pre}mode={mode}: only tec+phase+delay is supported (or phaseonly with "
                         f"treemf.model rm, rm+phase, polalign or polalign+phase)")
    cols = ps.parse_list(kv.get(pre + "modeldatacolumns", "[]"))
    if len(cols) < 1 and (rm_model or pa_model):
        cols = ["MODEL_DATA"]  # not read (phase-difference data); the h5parm direction name
    if len(cols) < 1:
        raise ValueError(f"at least one model data column is needed, got {cols}")
    for k in (pre + "sourcedb", pre + "directions", pre + "idg.regions", pre + "reusemodel"):
        if kv.get(k, "").strip("[] "):
            raise ValueError(f"{k} is not supported (use modeldatacolumns)")
    if pre + "h5parm" not in kv:
        raise ValueError(f"{pre}h5parm is required")
    spd = [int(v) for v in ps.parse_list(kv.get(pre + "solutions_per_direction", "[1]"))] or [1]
    if len(cols) == 1 and len(spd) != 1:
        raise ValueError("solutions_per_direction must have one entry (one direction)")
    if len(spd) == 1:
        spd = spd * len(cols)
    if len(spd) != len(cols):
        raise ValueError(f"solutions_per_direction needs one entry per direction ({len(cols)}) or one "
                         f"for all, got {spd}")
    c = dict(ms=msin[0], pre=pre, h5parm=kv[pre + "h5parm"], modelcolumn=cols[0],
             modelcolumns=cols, ndir=len(cols), nsubs=spd,
             datacolumn=kv.get("msin.datacolumn", "DATA"),
             weightcolumn=kv.get("msin.weightcolumn", "WEIGHT_SPECTRUM"),
             solint=int(kv.get(pre + "solint", 1)), nsub=spd[0],
             nchan=int(kv.get(pre + "nchan", 1)),
             uvlmin=float(kv.get(pre + "uvlambdamin", 0.0)),
             uvlmax=float(kv.get(pre + "uvlambdamax", np.inf)),
             uvmmin=float(kv.get(pre + "uvmmin", 0.0)), uvmmax=float(kv.get(pre + "uvmmax", np.inf)),
             aaf=kv.get(pre + "antenna_averaging_factors", ""),
             antcon=kv.get(pre + "antennaconstraint", ""),
             nproc=int(kv.get("numthreads", allocated_cpu_count())),
             startchan=int(kv.get("msin.startchan", 0)), msnchan=int(kv.get("msin.nchan", 0)),
             starttimeslot=int(kv.get("msin.starttimeslot", 0)), ntimes=int(kv.get("msin.ntimes", 0)))
    tm = dict(TREEMF_DEFAULTS)
    if pa_model:
        # polalign: a few ns at most, and per station (each has its own calibration table)
        # 'product' amplitude: near the nulls of the Faraday rotation (|XX conj(YY)| ~ cos^2 of the
        # differential rotation) the data are noise, which unit amplitude would weight fully
        tm.update(delaymax=POLALIGN_DELAYMAX, tiecore=False, pdiffamp="product")
    for k, v in kv.items():
        if k.startswith(pre + "treemf."):
            name = k[len(pre) + 7:]
            if name not in tm:
                raise ValueError(f"unknown treeMF key {k}")
            tm[name] = v
    for k in ("delaymax", "tecmax", "tecsig100", "tecsigmin", "height", "propagate_tecsigma",
              "propagate_delaysigma", "T0", "rmmax", "rmsig100", "rmsigmin", "rmsigma",
              "rmextract_sign", "propagate_rmsigma", "delaytrack_search", "delaytrack_tecstep",
              "delaytrack_tecwander",
              "delaytrack_block",
              "delaytrack_maxstep", "delaytrack_shortblock", "delaytrack_margin", "delaytrack_nodetime", "delayadapt_frac", "tec3_max", "tec3_step", "tec3_block",
              "tec3_maxstep", "tec3_start", "tec3_fof2factor", "tec3_fof2width",
              "clock_ratemax", "clock_minseg", "clock_block", "clock_sigma", "clock_kinkpenalty",
              "clocksplit_knot", "clocksplit_c3knot", "clocksplit_ratesig"):
        tm[k] = float(tm[k])
    tm["delaytrack_nperm"] = int(tm["delaytrack_nperm"])
    tm["delaytrack_fallback"] = int(tm["delaytrack_fallback"])
    tm["delayshare"] = as_bool(tm["delayshare"])
    tm["offsetshare"] = as_bool(tm["offsetshare"])
    tm["ddpasses"] = int(tm["ddpasses"])
    tm["ddtol"] = float(tm["ddtol"])
    tm["dirs"] = parse_dirs(tm["dirs"], len(cols))
    tm["delayadapt"] = int(tm["delayadapt"])
    for k in ("delaysigma", "priorcal", "rmstep", "offsetsigma", "tecstep", "maxmem"):
        tm[k] = None if tm[k] in (None, "", "None", "none") else float(tm[k])
    if tm["maxmem"] is not None and tm["maxmem"] <= 0:
        raise ValueError("treemf.maxmem must be > 0 (GB)")
    tm["nsweep"] = int(tm["nsweep"])
    tm["nfft"] = None if tm["nfft"] in (None, "", "None", "none", "auto") else int(tm["nfft"])
    if tm["nfft"] is not None and tm["nfft"] < 2:
        raise ValueError("treemf.nfft must be at least 2")
    tm["propagate"] = as_bool(tm["propagate"])
    tm["timetrack"] = as_bool(tm["timetrack"])
    tm["timetrack_partnerweight"] = as_bool(tm["timetrack_partnerweight"])
    tm["timetrack_joint"] = as_bool(tm["timetrack_joint"])
    tm["timetrack_rmfit"] = as_bool(tm["timetrack_rmfit"])
    tm["clocksplit"] = as_bool(tm["clocksplit"])
    if tm["clocksplit"]:
        if tm["model"] != "tec+phase+delay":
            raise ValueError(f"treemf.clocksplit needs the model tec+phase+delay, got {tm['model']}")
        if len(cols) > 1:
            raise ValueError("treemf.clocksplit is for one direction")
        if min(tm["clocksplit_knot"], tm["clocksplit_c3knot"], tm["clocksplit_ratesig"]) <= 0:
            raise ValueError("treemf.clocksplit_knot, clocksplit_c3knot and clocksplit_ratesig must be > 0")
    for k in ("timetrack_flagtime", "timetrack_rmfitmax"):
        tm[k] = float(tm[k])
    tm["timetrack_delaymodel"] = str(tm["timetrack_delaymodel"]).strip().lower()
    if tm["timetrack_delaymodel"] not in ("auto", "median", "clock"):
        raise ValueError("treemf.timetrack_delaymodel must be auto, median or clock")
    tm["timetrack_undetected"] = str(tm["timetrack_undetected"]).strip().lower()
    if tm["timetrack_undetected"] not in ("solve", "flag"):
        raise ValueError("treemf.timetrack_undetected must be solve or flag")
    if tm["timetrack_flagtime"] < 0 or tm["timetrack_rmfitmax"] <= 0:
        raise ValueError("treemf.timetrack_flagtime must be >= 0 and timetrack_rmfitmax > 0")
    for k in ("timetrack_slow", "timetrack_maxwindow", "timetrack_tecrange", "timetrack_ratemax",
              "timetrack_delaywin"):
        tm[k] = float(tm[k])
    tm["timetrack_tol"] = float(tm["timetrack_tol"])
    for k in ("timetrack_iter", "timetrack_window", "timetrack_look", "timetrack_ncand", "timetrack_maxiter"):
        tm[k] = int(tm[k])
    tm["timetrack_nchan"] = "auto" if str(tm["timetrack_nchan"]).strip().lower() == "auto" else \
        int(tm["timetrack_nchan"])
    if tm["timetrack"]:
        if tm["model"] not in ("tec+phase+delay", "tec+phase"):
            raise ValueError("treemf.timetrack needs the model tec+phase+delay or tec+phase, got "
                             f"{tm['model']}")
        if len(cols) > 1:
            raise ValueError("treemf.timetrack is for one direction")
        if str(tm["fr"]).lower() not in ("none", "tied"):
            raise ValueError("treemf.timetrack needs treemf.fr none or tied (the tracker has no "
                             "free rotation measure per solution)")
        if tm["timetrack_look"] < 1:
            raise ValueError("treemf.timetrack_look must be at least 1")
        if tm["timetrack_iter"] < 1 or tm["timetrack_window"] < 0:
            raise ValueError("treemf.timetrack_iter must be at least 1 and treemf.timetrack_window "
                             "at least 0")
        if tm["timetrack_tecrange"] <= 0 or tm["timetrack_ratemax"] <= 0 or \
                tm["timetrack_maxwindow"] <= 0 or tm["timetrack_slow"] < 0 or \
                tm["timetrack_delaywin"] < 0:
            raise ValueError("treemf.timetrack_tecrange, timetrack_ratemax and timetrack_maxwindow "
                             "must be > 0, timetrack_slow and timetrack_delaywin >= 0")
        if tm["timetrack_nchan"] != "auto" and tm["timetrack_nchan"] < 1:
            raise ValueError("treemf.timetrack_nchan must be 'auto' or at least 1")
    tm["search"] = str(tm["search"]).strip().lower()
    if tm["search"] not in ("none", "auto", "always"):
        raise ValueError(f"treemf.search must be none, auto or always, got {tm['search']}")
    tm["search_npart"] = int(tm["search_npart"])
    for k in ("search_blsnr", "search_stsnr", "search_excess"):
        tm[k] = float(tm[k])
    if tm["search"] != "none":
        if len(cols) > 1:
            raise ValueError("treemf.search is for one direction")
        if tm["model"] not in ("tec+phase+delay", "tec+phase") or tm["tecprior"] != "geometric" \
                or tm["priorcal"] is not None:
            raise ValueError("treemf.search needs the model tec+phase+delay or tec+phase and the geometric TEC "
                             "prior (tecprior=geometric, without priorcal)")
        if str(tm["fr"]).strip().lower() == "free" or str(tm["tec3"]).strip().lower() == "auto":
            raise ValueError("treemf.search does not support treemf.fr=free or treemf.tec3=auto")
        if as_bool(tm["propagate"]):
            raise ValueError("treemf.search does not support treemf.propagate")
        if tm["search_npart"] < 2:
            raise ValueError("treemf.search_npart must be at least 2")
        if srch.kernels() is None:
            raise ValueError("treemf.search needs numba")
    tm["readahead"] = "auto" if str(tm["readahead"]).strip().lower() == "auto" else as_bool(tm["readahead"])
    tm["tiecore"] = as_bool(tm["tiecore"])
    tm["pdiffmodel"] = as_bool(tm["pdiffmodel"])
    tm["pdifflag"] = as_bool(tm["pdifflag"])
    tm["nchunk"] = c["nproc"] if tm["nchunk"] in (None, "", "None") else int(tm["nchunk"])
    if tm["tecprior"] not in ("geometric", "none"):
        raise ValueError(f"treemf.tecprior must be 'geometric' or 'none', got {tm['tecprior']}")
    if tm["model"] not in MODELS:
        raise ValueError(f"treemf.model must be one of {', '.join(MODELS)}, got {tm['model']}")
    if tm["ref"] not in ("core", "sens"):
        raise ValueError(f"treemf.ref must be 'core' or 'sens', got {tm['ref']}")
    if tm["rmprior"] not in ("none", "geometric", "rmextract"):
        raise ValueError(f"treemf.rmprior must be 'none', 'geometric' or 'rmextract', got {tm['rmprior']}")
    if tm["pdiffamp"] not in ("auto", "unit", "product", "snr"):
        raise ValueError(f"treemf.pdiffamp must be 'unit', 'product' or 'snr', got {tm['pdiffamp']}")
    if tm["pdiffsource"] not in ("rrll", "column"):
        raise ValueError(f"treemf.pdiffsource must be 'rrll' or 'column', got {tm['pdiffsource']}")
    if tm["pdiffamp"] == "auto":
        tm["pdiffamp"] = "unit" if tm["pdiffsource"] == "column" else "snr"
    if tm["pdiffamp"] == "snr" and tm["pdiffsource"] == "column":
        raise ValueError("treemf.pdiffamp snr needs the correlations (pdiffsource rrll)")
    if as_bool(tm["pdifflag"]) and tm["pdiffsource"] == "column":
        raise ValueError("treemf.pdifflag needs the correlations (pdiffsource rrll)")
    for k in ("rmextract_server", "rmextract_prefix"):
        tm[k] = None if tm[k] in (None, "", "None", "none") else tm[k]
    tm["kind"] = ("rm" if tm["model"].startswith("rm") else
                  "polalign" if tm["model"].startswith("polalign") else "tec")
    if tm["pdiffmodel"]:
        if not (rm_model or pa_model):
            raise ValueError("treemf.pdiffmodel applies to the rm and polalign models")
        if tm["pdiffsource"] == "column":
            raise ValueError("treemf.pdiffmodel needs pdiffsource rrll (4-correlation data)")
        if not ps.parse_list(kv.get(pre + "modeldatacolumns", "[]")):
            raise ValueError("treemf.pdiffmodel needs a model column (modeldatacolumns)")
    tm["polalignref"] = str(tm["polalignref"]).strip().lower()
    if tm["polalignref"] not in ("station", "coremean"):
        raise ValueError(f"treemf.polalignref must be 'station' or 'coremean', got {tm['polalignref']}")
    if tm["polalignref"] != "station" and tm["kind"] != "polalign":
        raise ValueError("treemf.polalignref applies to the polalign models")
    if tm["kind"] == "polalign" and tm["pdiffsource"] != "rrll":
        raise ValueError("treemf.pdiffsource does not apply to the polalign models (they use "
                         "XX conj(YY) of the data column)")
    if tm["delaycentre"] != "zero" or tm["delayadapt"] > 0:
        if tm["kind"] == "polalign":
            raise ValueError("treemf.delaycentre and treemf.delayadapt are not supported for the "
                             "polalign models")
        if tm["kind"] == "rm" or not MODELS[tm["model"]][2]:
            raise ValueError("treemf.delaycentre and treemf.delayadapt need a model with a delay")
        if tm["delaycentre"] not in ("zero", "track", "clock") and not os.path.exists(tm["delaycentre"]):
            raise ValueError(f"treemf.delaycentre must be 'zero', 'track', 'clock' or an existing h5parm, "
                             f"got {tm['delaycentre']}")
        if tm["clock_ratemax"] <= 0 or tm["clock_minseg"] <= 0 or tm["clock_block"] <= 0 \
                or tm["clock_sigma"] < 0 or tm["clock_kinkpenalty"] < 0:
            raise ValueError("treemf.clock_ratemax, treemf.clock_minseg and treemf.clock_block must be > 0, "
                             "treemf.clock_sigma and treemf.clock_kinkpenalty >= 0")
        if tm["delaytrack_shortblock"] < 0 or tm["delaytrack_margin"] <= 0 or tm["delaytrack_nodetime"] < 0 \
                or tm["delaytrack_fallback"] < 0:
            raise ValueError("treemf.delaytrack_shortblock, treemf.delaytrack_nodetime and "
                             "treemf.delaytrack_fallback must be >= 0 and treemf.delaytrack_margin > 0")
    tm["bandpass"] = str(tm["bandpass"]).strip()
    if tm["bandpass"].lower() in ("none", "measure"):
        tm["bandpass"] = tm["bandpass"].lower()
    elif not os.path.isfile(tm["bandpass"]):
        raise ValueError(f"treemf.bandpass must be 'none', 'measure' or an existing file, got {tm['bandpass']}")
    tm["bandpass_intl"] = float(tm["bandpass_intl"])
    if tm["bandpass_intl"] <= 0:
        raise ValueError("treemf.bandpass_intl must be > 0")
    if tm["bandpass_intl"] != 1.0 and (tm["bandpass"] in ("none", "measure")
                                       or tm["bandpass"].lower().endswith(".npz")):
        raise ValueError("treemf.bandpass_intl applies only to a text file in treemf.bandpass")
    if tm["bandpass"] != "none" and tm["kind"] != "tec":
        raise ValueError("treemf.bandpass applies to fits against a model column, not to the rm and "
                         "polalign models (their amplitude comes from the data)")
    tm["minsnr"] = "auto" if str(tm["minsnr"]).lower() == "auto" else float(tm["minsnr"])
    tm["tec3"] = "auto" if str(tm["tec3"]).strip().lower() == "auto" else float(tm["tec3"])
    tm["tec3_fof2file"] = None if tm["tec3_fof2file"] in (None, "", "None", "none") else tm["tec3_fof2file"]
    if tm["tec3"] != 0:
        if tm["kind"] == "rm":
            raise ValueError("treemf.tec3 does not apply to an RM fit (the term cancels in RR - LL)")
        if not MODELS[tm["model"]][0]:
            raise ValueError("treemf.tec3 needs a model with TEC")
        if tm["tec3"] == "auto" and (tm["tec3_step"] <= 0 or tm["tec3_max"] < tm["tec3_step"]):
            raise ValueError("treemf.tec3=auto needs 0 < tec3_step <= tec3_max")
        if tm["tec3_fof2file"] is not None and not os.path.exists(tm["tec3_fof2file"]):
            raise ValueError(f"treemf.tec3_fof2file {tm['tec3_fof2file']} does not exist")
    tm["profile_fits"] = str(tm["profile_fits"]).strip().lower()
    if tm["profile_fits"] not in ("local", "global"):
        raise ValueError(f"treemf.profile_fits must be 'local' or 'global', got {tm['profile_fits']}")
    tm["tec3_ddprofile"] = str(tm["tec3_ddprofile"]).strip().lower()
    if tm["tec3_ddprofile"] not in ("bright", "all"):
        raise ValueError(f"treemf.tec3_ddprofile must be 'bright' or 'all', got {tm['tec3_ddprofile']}")
    configure_fr(tm, len(cols))
    if len(cols) > 1:
        if tm["kind"] in ("rm", "polalign"):
            raise ValueError(f"several directions are not supported for the {tm['kind']} models")
        if tm["tec3"] == "auto" and tm["tec3_ddprofile"] == "all":
            print("WARNING: treemf.tec3_ddprofile=all: the C3 profile of every interval passes over "
                  "all directions at each C3 grid value; this is slow (about twice the run time "
                  "of 'bright')")
        if tm["delaycentre"] != "zero" or tm["delayadapt"] > 0:
            raise ValueError("treemf.delaycentre and treemf.delayadapt are not supported with several "
                             "directions")
        if tm["ddpasses"] < 1:
            raise ValueError("treemf.ddpasses must be at least 1")
    c["treemf"] = tm
    other = []
    for k in kv:
        if k.startswith(pre):
            name = k[len(pre):]
            if name.split(".")[0] in IGNORED or name.startswith("initialsolutions"):
                other.append(k)
            elif not (name.startswith("treemf.") or name in (
                    "mode", "modeldatacolumns", "h5parm", "solint", "solutions_per_direction",
                    "nchan", "antenna_averaging_factors", "antennaconstraint", "uvlambdamin",
                    "uvlambdamax", "uvmmin", "uvmmax")):
                print(f"WARNING: unsupported key {k}={kv[k]} is ignored")
        elif not (k in ("msin", "msin.name", "msin.datacolumn", "msin.weightcolumn", "msin.startchan",
                        "msin.nchan", "msin.starttimeslot", "msin.ntimes", "numthreads", "steps")
                  or k.startswith("msout")):
            print(f"WARNING: unsupported key {k}={kv[k]} is ignored")
    if other:
        print("Ignored DP3 solver keys: " + " ".join(f"{k}={kv[k]}" for k in other))
    if kv.get(pre + "smoothnessconstraint", "0").strip() not in ("0", "0.0", ""):
        print("WARNING: smoothnessconstraint is ignored (the phase model is smooth by construction)")
    return c


def parse_dirs(v, ndir):
    """treemf.dirs '[[ra,dec],...]' (rad) as an (ndir, 2) array, or None."""
    if v is None or str(v).strip().lower() in ("", "none"):
        return None
    if not isinstance(v, str):
        a = np.asarray(v, float).reshape(-1, 2)
    else:
        import re
        a = np.array([float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", v)])
        if a.size % 2:
            raise ValueError(f"treemf.dirs needs (ra, dec) pairs, got {v}")
        a = a.reshape(-1, 2)
    if len(a) != ndir:
        raise ValueError(f"treemf.dirs has {len(a)} directions, the model columns {ndir}")
    return a


def configure_fr(tm, ndir):
    """Check and convert the joint Faraday rotation keys (fr*)."""
    tm["fr"] = str(tm["fr"]).strip().lower()
    if tm["fr"] not in FR_MODES:
        raise ValueError(f"treemf.fr must be one of {', '.join(FR_MODES)}, got {tm['fr']}")
    for k in ("fr_rmmax", "fr_kappafactor", "fr_slowblock", "fr_spinifex_step", "fr_kappamin",
              "fr_kappamax", "fr_kappastep", "fr_tol"):
        tm[k] = float(tm[k])
    tm["fr_warmstart"] = as_bool(tm["fr_warmstart"])
    tm["fr_kappasigma"] = None if tm["fr_kappasigma"] in (None, "", "None", "none") else float(tm["fr_kappasigma"])
    tm["fr_npass"] = int(tm["fr_npass"])
    for k in ("fr_rmstep", "fr_height"):
        tm[k] = None if tm[k] in (None, "", "None", "none") else float(tm[k])
    tm["fr_ionexserver"] = None if tm["fr_ionexserver"] in (None, "", "None", "none") else tm["fr_ionexserver"]
    tm["fr_output"] = str(tm["fr_output"]).strip().lower()
    if tm["fr_output"] not in ("auto", "rotationmeasure", "diagonalphase"):
        raise ValueError(f"treemf.fr_output must be 'auto', 'rotationmeasure' or 'diagonalphase', "
                         f"got {tm['fr_output']}")
    kap = str(tm["fr_kappa"]).strip()
    tm["fr_kappaauto"] = kap.lower() == "auto"
    if kap.lower() in ("spinifex", "auto"):
        tm["fr_kappa"] = "spinifex"
    else:
        try:
            tm["fr_kappa"] = float(kap)
        except ValueError:
            if not os.path.exists(kap):
                raise ValueError(f"treemf.fr_kappa must be 'spinifex', a number (rad/m^2 per TECU) or "
                                 f"an existing .npz file, got {kap}")
            tm["fr_kappa"] = kap
    tm["fr_ddfree"] = str(tm["fr_ddfree"]).strip().lower()
    if tm["fr_ddfree"] not in ("shared", "direction"):
        raise ValueError(f"treemf.fr_ddfree must be 'shared' or 'direction', got {tm['fr_ddfree']}")
    tm["fr_term2"] = str(tm["fr_term2"]).strip().lower()
    if tm["fr_term2"] not in ("spinifex", "none"):
        raise ValueError(f"treemf.fr_term2 must be 'spinifex' or 'none', got {tm['fr_term2']}")
    ss = str(tm["fr_slowsigma"]).strip().lower()
    if ss in ("", "none"):
        tm["fr_slowsigma"] = None
    elif ss == "auto":
        tm["fr_slowsigma"] = FR_SLOWSIGMA_AUTO if tm["fr_term2"] == "spinifex" else None
    else:
        tm["fr_slowsigma"] = float(ss)
        if tm["fr_slowsigma"] <= 0:
            raise ValueError(f"treemf.fr_slowsigma must be > 0, 'none' or 'auto', got {ss}")
    app = tm["fr_applied"]
    if isinstance(app, str) and app.strip().lower() in ("none", "spinifex", ""):
        tm["fr_applied"] = app.strip().lower() or "none"
    else:
        lst = ps.parse_list(app) if isinstance(app, str) else list(app)
        for fn in lst:
            if not os.path.exists(fn):
                raise ValueError(f"treemf.fr_applied: {fn} does not exist")
        tm["fr_applied"] = lst
    aps = str(tm["fr_appliedsolve"]).strip()
    tm["fr_appliedsolve"] = "none" if aps.lower() in ("", "none") else aps
    if tm["fr"] == "tied" and tm["fr_appliedsolve"] != "none":
        if not os.path.exists(tm["fr_appliedsolve"]):
            raise ValueError(f"treemf.fr_appliedsolve: {tm['fr_appliedsolve']} does not exist")
        if tm["fr_applied"] != "none" or tm["fr_term2"] != "none":
            raise ValueError("treemf.fr_appliedsolve needs fr_applied=none and fr_term2=none: the applied RM "
                             "and term 2 are part of the earlier solve's correction, whose difference to each "
                             "direction fr_appliedsolve adds")
    if tm["fr"] == "none":
        return
    if tm["kind"] != "tec":
        raise ValueError("treemf.fr applies to the TEC models (it replaces a separate phase-difference "
                         "solve), not to the rm or polalign models")
    if tm["fr"] == "tied" and not MODELS[tm["model"]][0]:
        raise ValueError("treemf.fr=tied needs a model with TEC (the RM is tied to it)")
    if tm["fr_kappaauto"]:
        if tm["fr"] != "tied":
            raise ValueError("treemf.fr_kappa=auto needs fr=tied")
        if not 0 < tm["fr_kappamin"] < tm["fr_kappamax"] or tm["fr_kappastep"] <= 0:
            raise ValueError("treemf.fr_kappa=auto needs 0 < fr_kappamin < fr_kappamax and fr_kappastep > 0")
        if tm["fr_npass"] < 2:
            raise ValueError("treemf.fr_kappa=auto needs fr_npass >= 2 (the factor is profiled between "
                             "the tied passes)")
        if tm["tec3"] == "auto" and tm["fr_npass"] < 3:
            print("WARNING: treemf.fr_kappa=auto with tec3=auto profiles the factor on a window of "
                  "+-0.2 around the current one; with fr_npass < 3 a factor further than 0.2 from 1 "
                  "is not reached")
    if tm["fr"] == "tied":
        if tm["fr_slowblock"] <= 0 or tm["fr_npass"] < 1:
            raise ValueError("treemf.fr=tied needs fr_slowblock > 0 and fr_npass >= 1")
        if tm["fr_term2"] == "spinifex" and isinstance(tm["fr_kappa"], float):
            raise ValueError("treemf.fr_term2=spinifex needs the slant TEC: fr_kappa spinifex or a "
                             "file with stec (or set fr_term2=none)")


def default_grid(tm, nu_blk):
    """The TEC grid step (TECU) and the FFT length of the delay grid of the search, for the keys
    treemf.tecstep and treemf.nfft that are not set.

    The search only has to give the refinement a start inside the right peak, but a peak that
    falls between grid cells is seen lower than it is, which costs correct solutions at the lowest
    S/N. A TEC cell therefore moves the phase by at most 0.5 rad across the band and is at most
    0.01 TECU, and the delay grid has 1024 bins where that is at least 6 bins per delay resolution
    element 1 / bandwidth, else 2048. The tied Faraday rotation solve, which feeds each pass with
    the fits of the one before it, and the polalign models keep the finer grid (0.005 TECU at
    most, 2048 bins)."""
    fine = tm["fr"] == "tied" or tm["kind"] == "polalign"
    tecstep = 0.005 if fine else 0.01
    nspan = 1
    if len(nu_blk) > 1:
        tecstep = min(tecstep, 0.5 / (K_TEC * (1 / nu_blk[0] - 1 / nu_blk[-1])))
        nspan = int(np.rint((nu_blk[-1] - nu_blk[0]) / np.median(np.diff(nu_blk)))) + 1
    return tecstep, 2048 if fine or 6 * nspan > 1024 else 1024


def setup(c):
    """Metadata, channel blocks, node layout and the fitter."""
    info = MsInfo(c["ms"], c["startchan"], c["msnchan"], c["starttimeslot"], c["ntimes"])
    nant = len(info.names)
    solint = info.nslot if c["solint"] <= 0 else c["solint"]
    if c["treemf"]["pdifflag"] and c["treemf"]["fr"] != "none":
        raise ValueError("treemf.pdifflag applies to the phase-difference fits, not to treemf.fr")
    if c["treemf"]["pdifflag"] and solint < 2:
        raise ValueError("treemf.pdifflag pairs adjacent time slots: it needs solint >= 2")
    nsub_max = c["nsub"] if c["ndir"] == 1 else max(c["nsubs"])
    for n in c["nsubs"]:
        if solint % n:
            raise ValueError(f"solutions_per_direction {n} must divide solint {solint}")
    # sub-solutions per interval in the h5parm: as DP3 (SolutionResampler), the largest
    # solutions_per_direction if it is a multiple of all of them, else one per time slot, so that
    # every h5parm time cell lies within one sub-solution of every direction
    nsub = nsub_max
    if c["ndir"] > 1 and any(nsub_max % n for n in c["nsubs"]):
        nsub = solint
    nch = len(info.nu)
    # as DP3: nchan 0 (or more than the channels) is one block, else floor(nch / nchan) blocks
    # with the leftover channels spread over them
    nblk = 1 if c["nchan"] <= 0 or c["nchan"] > nch else nch // c["nchan"]
    blocks = np.array([b * nch // nblk for b in range(nblk)])
    nu_blk = np.array([info.nu[b * nch // nblk:(b + 1) * nch // nblk].mean() for b in range(nblk)])
    if nblk < 3:
        raise ValueError(f"at least 3 channel blocks are needed for the fit, got {nblk}")
    factors = np.array(ps.value_per_station(c["aaf"], info.names, 1, int)) if c["aaf"] else \
        np.ones(nant, int)
    if np.any(factors > nsub_max) or np.any(factors < 1):
        raise ValueError(f"antenna averaging factors must be in 1..{nsub_max} (solutions_per_direction)")
    group_of = np.arange(nant)
    if c["antcon"].strip("[] "):
        for gi, grp in enumerate(ps.antenna_groups(c["antcon"])):
            members = set()
            for p in grp:
                members |= ps._match(p, info.names)
            idx = [i for i, n in enumerate(info.names) if n in members]
            if idx:
                if len(set(factors[idx])) > 1:
                    raise ValueError(f"antennaconstraint group {grp} has mixed averaging factors")
                group_of[idx] = nant + gi
    tm = c["treemf"]
    core = [i for i in info.used if info.names[i].startswith("CS") and group_of[i] == i]
    if tm["tiecore"] and len(core) > 1:
        if len(set(factors[core])) > 1:
            print(f"tiecore: the core stations have mixed averaging factors, using {factors[core].min()}")
            factors[core] = factors[core].min()
        group_of[core] = 2 * nant  # beyond the antennaconstraint group ids
        print(f"tiecore: {len(core)} core stations are solved as one station")
    fit_tec, fit_offset, fit_delay = MODELS[tm["model"]]
    if tm["kind"] == "rm":
        fitter = FftFitter(nu_blk, tec_range=tm["rmmax"], tec_step=tm["rmstep"], delay_max=0.0,
                           fit_tec=fit_tec, fit_offset=fit_offset, fit_delay=False, kind="rm")
    else:
        tecstep, nfft = default_grid(tm, nu_blk)
        tecstep = tecstep if tm["tecstep"] is None else tm["tecstep"]
        nfft = nfft if tm["nfft"] is None else tm["nfft"]
        tm["tecstep_used"], tm["nfft_used"] = tecstep, nfft
        if tm["fr"] != "none":
            # pass 0 of a tied solve is free; solve_interval sets the mode and the per-antenna terms
            fitter = FrFitter(nu_blk, mode="free", rmmax=tm["fr_rmmax"], rmstep=tm["fr_rmstep"],
                              tec_range=tm["tecmax"], tec_step=tecstep, nfft=nfft,
                              delay_max=tm["delaymax"] * 1e-9, fit_tec=fit_tec,
                              fit_offset=fit_offset, fit_delay=fit_delay, c3=c3_start(tm))
        else:
            fitter = FftFitter(nu_blk, tec_range=tm["tecmax"], tec_step=tecstep, nfft=nfft,
                               delay_max=tm["delaymax"] * 1e-9, fit_tec=fit_tec,
                               fit_offset=fit_offset, fit_delay=fit_delay, c3=c3_start(tm))
    minsnr = None
    if tm["kind"] == "rm":
        # independent RM cells in the search range: its width over the RM resolution
        # 2 sqrt(3) / (lambda^2 span); the threshold for a 1% false alarm over them (the modulus
        # |F| / sigma of a noise-only cell is Rayleigh: P(> t) = exp(-t^2 / 2))
        lam2 = (C_LIGHT / nu_blk) ** 2
        ncell = max(1.0, 2 * tm["rmmax"] * (lam2.max() - lam2.min()) / (2 * np.sqrt(3)))
        minsnr = float(np.sqrt(2 * np.log(ncell / 0.01)))
    elif tm["kind"] == "polalign":
        # independent delay cells in the search range: a cell moves the phase by 4 sqrt(3) rad
        # across the band, as an RM cell (above)
        ncell = max(1.0, 2 * tm["delaymax"] * 1e-9 * 2 * np.pi * (nu_blk[-1] - nu_blk[0]) / (4 * np.sqrt(3)))
        minsnr = float(np.sqrt(2 * np.log(ncell / 0.01)))
    nint = int(np.ceil(info.nslot / solint))
    wide = None
    if tm["delaycentre"] in ("track", "clock"):
        # delay bins of the track at about half the delay resolution 1 / (channel span): the FFT
        # length is the smallest power of two of at least twice the channel span (a fixed length
        # oversamples coarse channels, and the cost of the track grows with the number of bins)
        nspan = 1
        if len(nu_blk) > 1:
            nspan = int(np.rint((nu_blk[-1] - nu_blk[0]) / np.median(np.diff(nu_blk)))) + 1
        # the clock model needs the delay to a fraction of the resolution: four times finer bins
        wide = FftFitter(nu_blk, tec_range=tm["tecmax"], tec_step=tm["delaytrack_tecstep"],
                         nfft=int(2 ** np.ceil(np.log2(2 * nspan))) * (4 if tm["delaycentre"] == "clock" else 1),
                         delay_max=tm["delaytrack_search"] * 1e-9, fit_tec=fit_tec,
                         fit_offset=fit_offset, fit_delay=fit_delay, c3=c3_start(tm))
    # time blocks of the delay track and the bound check
    block_of = np.floor(np.arange(nint) * solint * info.dt / (60 * tm["delaytrack_block"])).astype(int)
    short_of = None
    if tm["delaytrack_shortblock"] > 0:
        short_of = np.floor(np.arange(nint) * solint * info.dt
                            / (60 * tm["delaytrack_shortblock"])).astype(int)
    c3_block_of = np.floor(np.arange(nint) * solint * info.dt / (60 * tm["tec3_block"])).astype(int)
    # time blocks of the clock model
    clock_of = np.floor(np.arange(nint) * solint * info.dt / (60 * tm["clock_block"])).astype(int)
    fitter_sh, dirs = None, None
    if c["ndir"] > 1:
        tm["delayshare_used"] = bool(tm["delayshare"] and fit_delay)
        tm["offsetshare_used"] = bool(tm["offsetshare"] and fit_offset)
        if tm["delayshare_used"] or tm["offsetshare_used"]:
            # the per-direction fits with the shared terms fixed per antenna (the delay as the
            # window centre, the offset as the fixed offset): the model without them
            kw = dict(tec_range=tm["tecmax"], tec_step=tm["tecstep_used"], nfft=tm["nfft_used"],
                      delay_max=0.0 if tm["delayshare_used"] else tm["delaymax"] * 1e-9,
                      fit_tec=fit_tec, fit_offset=fit_offset and not tm["offsetshare_used"],
                      fit_delay=fit_delay and not tm["delayshare_used"], c3=c3_start(tm))
            if tm["fr"] != "none":
                fitter_sh = FrFitter(nu_blk, mode="free", rmmax=tm["fr_rmmax"], rmstep=tm["fr_rmstep"],
                                     **kw)
            else:
                fitter_sh = FftFitter(nu_blk, **kw)
        dirs = tm["dirs"]
        if dirs is None:
            print("WARNING: no treemf.dirs: the phase centre is used as the coordinates of all "
                  "directions (h5parm source table and TEC prior geometry)")
            dirs = np.tile(np.asarray(info.pdir, float), (c["ndir"], 1))
    if tm["fr"] != "none":
        # tied: one kernel pair per antenna and direction (eta differs per direction)
        for f in (fitter, fitter_sh):
            if f is not None:
                f.reserve_kernels(nant * c["ndir"] + 1)
    sl = info.slot[(info.slot >= 0) & (info.slot < info.nslot)]
    interval_vis = int(np.bincount(sl // solint).max()) * len(info.nu) if len(sl) else 0
    return dict(info=info, nant=nant, solint=solint, nsub=nsub, blocks=blocks, nu_blk=nu_blk,
                factors=factors, group_of=group_of, fitter=fitter, wide=wide, block_of=block_of,
                short_of=short_of, clock_of=clock_of, nint=nint, minsnr=minsnr, c3_block_of=c3_block_of, fitter_sh=fitter_sh, dirs=dirs,
                interval_vis=interval_vis)


def c3_start(tm):
    """C3 (Hz^2) of the fitter at the start: the fixed value, or tec3_start with tec3=auto."""
    if tm["kind"] == "rm":
        return 0.0
    return 1e12 * (tm["tec3_start"] if tm["tec3"] == "auto" else tm["tec3"])


def prepare(i):
    """
    Data, nodes, reference and TEC (or RM) prior of interval i, shared by the solve and the delay
    track. ref is -1 when no station has data.
    """
    c, S = G["c"], G["S"]
    info, nant, solint, nsub, tm = S["info"], S["nant"], S["solint"], S["nsub"], c["treemf"]
    s0 = i * solint
    rm = tm["kind"] == "rm"
    pd = tm["kind"] in ("rm", "polalign")  # phase-difference data
    slots = read_interval(i, c["modelcolumn"], pdiff=tm["pdiffamp"] if pd else None,
                          pdiff_source="xxyy" if tm["kind"] == "polalign" else tm["pdiffsource"],
                          pdiff_model=tm["pdiffmodel"], fr=tm["fr"] != "none", snrtab=G.get("snrtab"),
                          pdiff_lag=tm["pdifflag"])
    slots += [None] * (solint - len(slots))
    if G.get("bp") is not None:
        bpmod.apply(slots, G["bp"])
    alpha = None
    if pd:
        # model-free: the signal amplitude of the phase difference from the data, as the model
        # amplitude
        alpha = phasediff_amplitude(slots)
        for sl in slots:
            if sl is not None:
                sl["m"] = sl["m"] * alpha
    prob = build_nodes(slots, nant, solint, nsub, S["factors"], S["group_of"], S["blocks"])
    nodes = prob["nodes"]
    # a node with data in fewer channel blocks than free parameters is not solved (weight 0)
    nfree = sum(S["fitter"].free) + int(G.get("fr_mode") == "free")
    sparse = [k for k, nd in enumerate(nodes) if 0 < nd["nblk"] < nfree]
    for k in sparse:
        nodes[k]["sens"] = 0.0
    sens_ant = np.zeros(nant)
    for nd in nodes:
        sens_ant[nd["ant"]] += nd["sens"]
    P = dict(slots=slots, prob=prob, sparse=sparse, alpha=alpha, ref=-1, isolated=[])
    if not np.any(sens_ant > 0):
        return P
    tmid = info.t0 + (s0 + (solint - 1) / 2) * info.dt if tm["geometry_time"] == "interval" else info.t0
    geo = geometry(info.names, info.pos, info.pdir, tmid, tm["height"] * 1e3)
    # a node's sensitivity is counted on its first antenna, so the tied core counts as one station
    core = np.array([n == "ST001" or n.startswith("CS") for n in info.names]) & (sens_ant > 0)
    near = (geo["dground"] < 100.0) & (sens_ant > 0)
    if tm["ref"] == "core" and np.any(core | near):
        cand = np.flatnonzero(core if np.any(core) else near)
        ref = int(cand[np.argmax(sens_ant[cand])])
    else:
        ref = int(np.argmax(sens_ant))
    P["isolated"] = isolate(prob, set(prob["node_of"][:, ref]))
    tec_mu, tec_sig = np.zeros(nant), np.full(nant, np.inf)
    if rm:  # the first parameter is the RM (rad/m^2)
        if tm["rmprior"] == "geometric":
            tec_sig = geometric_tec_sigma(geo, ref, tm["rmsig100"], tm["rmsigmin"])
        elif tm["rmprior"] == "rmextract" and G.get("rmx") is not None:
            rmx = rmextract_at(G["rmx"], tmid)
            ok = np.isfinite(rmx) & np.isfinite(rmx[ref])
            tec_mu[ok] = tm["rmextract_sign"] * (rmx[ok] - rmx[ref])
            tec_sig[ok] = tm["rmsigma"]
    elif tm["kind"] == "polalign":
        pass  # no TEC in the model
    elif tm["tecprior"] == "geometric":
        tec_sig = geometric_tec_sigma(geo, ref, tm["tecsig100"], tm["tecsigmin"], None, tm["priorcal"])
    # phase-difference fits: model amplitude alpha measured from the data, so |d|^2 - |m|^2 is the
    # noise; fits against a model column: residual after fitting the model times a complex
    # scale and slope per baseline and 8 channels (any amplitude scale of the model)
    P["x"] = geo["x"]
    P.update(ref=ref, sig2=noise_var(slots) if pd else noise_var_scaled(slots), tec_mu=tec_mu,
             tec_sig=tec_sig)
    return P


def solve_interval(i, prev):
    """
    Solve interval i. prev: the previous interval's (tec, delay, valid) per antenna, relative to
    its reference, for propagation (or None).

    Returns
    -------
    dict
        tec, phase, delay, weight: (nsub, nant); ref; the delay-window centre used (nant, relative
        to ref); the last sub-solution as `last` for the next interval; diagnostics.
    """
    c, S = G["c"], G["S"]
    nant, solint, nsub, tm = S["nant"], S["solint"], S["nsub"], c["treemf"]
    t0 = time.time()
    P = prepare(i)
    prob, alpha = P["prob"], P["alpha"]
    nodes = prob["nodes"]
    out = dict(tec=np.zeros((nsub, nant)), phase=np.zeros((nsub, nant)),
               delay=np.zeros((nsub, nant)), weight=np.zeros((nsub, nant)), ref=-1, last=None,
               nodes=len(nodes), sweeps=0, sparse=len(P["sparse"]), isolated=len(P["isolated"]),
               centre=np.zeros(nant),
               detected=np.zeros((nsub, nant), bool), rm=np.zeros((nsub, nant)), sums=None)
    if P["ref"] < 0:
        return out
    ref, sig2 = P["ref"], P["sig2"]
    fitter = S["fitter"]
    if G.get("c3") is not None:
        fitter.set_c3(G["c3"][i])
    fr = tm["fr"] != "none"
    if fr:
        keep = fr_interval_terms(i, ref)
    prior, cen = interval_prior(i, P, prev)
    ref_nodes = sorted(set(prob["node_of"][:, ref]))
    # tied passes: start from the previous pass's solution of the interval (fr_warmstart)
    p0 = G["fr_p0"][i] if G.get("fr_p0") is not None and G.get("fr_mode") == "tied" else None
    if p0 is not None and p0.shape == (len(nodes), fitter.npar):
        p0 = p0.copy()
        p0[:, 3] = 0.0  # the tied RM follows from the TEC and the RM centre
        params, nsw = converge(prob, p0, set(ref_nodes), fitter, prior)
    else:
        params, nsw = treemf(prob, ref_nodes, fitter, sig2, prior, tm["nsweep"], tm["T0"])
    # with Faraday rotation: in a tied pass, and only when it does not start from a searched one
    if tm["search"] != "none" and (not fr or (G.get("fr_mode") == "tied" and
                                              (p0 is None or G.get("fr_pass") == 1))):
        params, out["searched"] = search_start(i, P, ref_nodes, prior, params)
    ndet = 0
    if tm["kind"] in ("rm", "polalign") and tm["minsnr"] != 0:
        thr = S["minsnr"] if tm["minsnr"] == "auto" else tm["minsnr"]
        snr = node_snr(prob, params, fitter, ref_nodes)
        weak = {k for k, nd in enumerate(nodes) if nd["sens"] > 0 and k not in ref_nodes and snr[k] < thr}
        if weak:
            # not detected: no correction, and the others re-solved with these fixed at zero
            params, _ = converge(prob, params, set(ref_nodes) | weak, fitter, prior)
        ndet = len(weak)
    else:
        weak = set()
    tec, off, dl = fitter.physical(params)
    if fr:
        ants = [nd["ant"] for nd in nodes]
        rmv = fitter.rm_of(params, ants)
        out["rm"] = np.zeros((nsub, nant))
        if G.get("fr_mode") == "tied":
            out["sums"] = fr_slow_sums(prob, params, fitter, ref_nodes, keep, nant)
            out["sig2"] = sig2
    for s in range(nsub):
        k = prob["node_of"][s * solint // nsub]
        out["tec"][s], out["phase"][s], out["delay"][s] = tec[k], off[k], dl[k]
        if fr:
            out["rm"][s] = rmv[k]
        out["weight"][s] = [1.0 if nodes[kk]["sens"] > 0 or kk in ref_nodes else 0.0 for kk in k]
        out["detected"][s] = [kk not in weak for kk in k]
    out.update(ref=ref, sweeps=nsw, last=(out["tec"][-1].copy(), out["delay"][-1].copy(),
                                          out["weight"][-1] > 0))
    if fr:
        out["params"] = params
    if cen is not None:
        out["centre"] = cen
    out["seconds"] = time.time() - t0
    out["alpha"] = alpha
    out["undetected"] = ndet
    out["c3"] = fitter.c3
    return out


def search_start(i, P, ref_nodes, prior, params):
    """
    The start-up search of interval i (treemf.search) after its solve: the parameters, and None when
    the interval did not need the search, 'few' when it has too few stations for one, else the gain in
    log posterior (0: solution kept).
    """
    tm, prob, sig2, S = G["c"]["treemf"], P["prob"], P["sig2"], G["S"]
    nodes, fitter = prob["nodes"], S["fitter"]
    nsolved = sum(nd["sens"] > 0 for k, nd in enumerate(nodes) if k not in ref_nodes)
    if len({nd["ant"] for k, nd in enumerate(nodes) if k not in ref_nodes and nd["sens"] > 0}) < srch.NUCLEUS:
        return params, "few" if nsolved else None
    if tm["search"] == "auto":
        bl, st = srch.start_snr(prob, ref_nodes, sig2)
        if bl >= tm["search_blsnr"] or st <= tm["search_stsnr"] or srch.likelihood_excess(
                prob, params, fitter, sig2, ref_nodes) >= tm["search_excess"] * max(1.0, (nsolved / 25) ** 0.5):
            return params, None
    # the time blocks of every node, for the TEC prior between solutions at different times
    nant, solint, nsub = S["nant"], S["solint"], S["nsub"]
    blocks = np.zeros((len(nodes), nsub), bool)
    for k, nd in enumerate(nodes):
        blocks[k, (nd["members"] // nant) * nsub // solint] = True
    cov = srch.tec_covariance(P["x"], P["ref"], tm["tecsig100"], tm["tecsigmin"], [nd["ant"] for nd in nodes],
                              blocks, S["info"].dt * solint / nsub)
    return srch.search(prob, ref_nodes, fitter, sig2, prior, cov, params, tm["search_npart"], seed=i)


def search_summary(found):
    """What the summary says about the start-up search, from the second value of search_start per interval."""
    if G["c"]["treemf"]["search"] == "none":
        return ""
    gain, few = [v for v in found if v is not None and v != "few"], found.count("few")
    out = f"; start-up search: {len(gain)} of {len(found)} intervals searched, {sum(v > 0 for v in gain)} improved"
    if few:
        out += (f"; WARNING: {few} intervals not searched (treemf.search needs at least {srch.NUCLEUS} stations "
                "to solve)")
    return out


def fr_interval_terms(i, ref):
    """
    Joint Faraday rotation fit: set the mode (G['fr_mode']) and the per-antenna terms of interval i
    on the fitter, relative to the reference ref. In mode 'tied' eta from kappa, and the RM centre
    keep + slow RM, with keep = -(applied RM) + term 2, term 2 = (kappa_a - kappa_ref) times the
    slant TEC of the reference. Returns keep (per antenna, rad/m^2; zeros in mode 'free').
    """
    S = G["S"]
    fitter, nant = S["fitter"], S["nant"]
    mode = G.get("fr_mode", "free")
    fitter.set_mode(mode)
    if mode == "free":
        fitter.set_fr(None, None)
        return np.zeros(nant)
    kap, centre = fr_tied_terms(i, ref)
    fitter.set_fr(fitter.eta_from_kappa(kap), centre)
    return fr_keep(i, ref)


def fr_kfac(i):
    """The kappa factor of interval i (fr_kappa=auto; 1 otherwise)."""
    k = G.get("fr_kfac")
    return 1.0 if k is None else float(k[i])


def fr_tied_terms(i, ref, d=0, f=None, comp=None):
    """
    kappa (per antenna, rad/m^2 per TECU) and RM centre (relative to ref) of the tie of interval i
    and direction d: kappa = f kappa_base, centre = fr_keep (term 2 scaled by f) + slow RM
    + comp. f: the kappa factor (default: the interval's, fr_kfac); comp: an extra centre (the
    compensation of the kappa profile, fr_profile_interval).
    """
    f = fr_kfac(i) if f is None else f
    nant = G["S"]["nant"]
    slow = np.zeros(nant)
    if G.get("fr_S") is not None:
        slow = G["fr_S"][i] - G["fr_S"][i][ref]
    centre = fr_keep(i, ref, d, f) + slow
    if comp is not None:
        centre = centre + comp
    return f * np.nan_to_num(G["fr_kappa"][d][i]), centre


def fr_slow_sums(prob, params, fitter, ref_nodes, keep, nant):
    """
    Residual sums (uR, uL), each (nant, nblk), of the solved nodes without their slow RM, summed per
    antenna over the interval (FrFitter.slow_sums), and the curvature weights W (nant, nant) of the
    baselines between the antennas (sum over channel blocks of lambda^4 |Y|, both polarisations),
    for the slow-RM update of a tied solve (faraday.slow_rm_blocks).
    """
    nodes = prob["nodes"]
    hflat = _empty_gains(fitter, prob["nflat"])
    g = _gains(fitter, params, nodes)
    for k, nd in enumerate(nodes):
        hflat[nd["members"]] = g[k]
    nblk = len(fitter.x)
    uR, uL = np.zeros((nant, nblk), complex), np.zeros((nant, nblk), complex)
    W = np.zeros((nant, nant))
    pant = np.array([nd["ant"] for nd in nodes])[prob["node_of"].ravel()]  # antenna of each flat index
    lam4 = fitter.lam2 ** 2
    ref_set = set(ref_nodes)
    for k, nd in enumerate(nodes):
        if k in ref_set or nd["sens"] <= 0:
            continue
        a = nd["ant"]
        r, l_ = fitter.slow_sums(_z(nd, hflat), params[k], a, keep[a])
        uR[a] += r
        uL[a] += l_
        if "Y" in nd:
            np.add.at(W[a], pant[nd["pidx"]], np.abs(nd["Y"]).sum(axis=1) @ lam4)
        else:  # the sums of |Y| per partner node (solver.build_nodes_collapsed with absw)
            np.add.at(W[a], pant[nd["pc"]], nd["Ya"] @ lam4)
    return uR, uL, W


def interval_prior(i, P, prev):
    """
    Prior of interval i (P from prepare; prev as in solve_interval) and the delay-window centres
    (relative to the reference, or None), which are set on the fitter.
    """
    c, S = G["c"], G["S"]
    nant, tm = S["nant"], c["treemf"]
    rm = tm["kind"] == "rm"
    ref, sig2, tec_mu, tec_sig = P["ref"], P["sig2"], P["tec_mu"], P["tec_sig"]
    nu0 = S["nu_blk"][0]
    fitter = S["fitter"]
    # the delay windows (and the mean of a Gaussian delay prior) around the centres
    cen = None if G.get("centre") is None else G["centre"][i] - G["centre"][i][ref]
    fitter.set_centre(cen)
    dl_mu = np.zeros(nant) if cen is None else cen.copy()
    dl_sig = np.full(nant, np.inf if tm["delaysigma"] is None or rm else tm["delaysigma"] * 1e-9)
    if G.get("clock_sig") is not None and not rm:
        # stations with a clock model: a Gaussian prior around it (the narrower of the two)
        dl_sig = np.minimum(dl_sig, G["clock_sig"])
    if prev is not None and prev[2][ref]:
        ptec, pdl, pok = prev
        ok = pok.copy()
        tec_mu[ok] = ptec[ok] - ptec[ref]
        tec_sig[ok] = tm["propagate_rmsigma"] if rm else tm["propagate_tecsigma"]
        if not rm:
            dl_mu[ok] = pdl[ok] - pdl[ref]
            dl_sig[ok] = tm["propagate_delaysigma"] * 1e-9
        tec_mu[ref], dl_mu[ref] = 0.0, 0.0
    prior = Prior(nant, ref, sig2, nu0, tec_mu, tec_sig, dl_mu, dl_sig, scale=fitter.scale,
                  offset_sigma=tm["offsetsigma"] if tm["kind"] in ("rm", "polalign") else None)
    return prior, cen


def choose_ref(names, sens_ant, geo, how):
    """Reference antenna from per-antenna sensitivities, as in prepare."""
    core = np.array([n == "ST001" or n.startswith("CS") for n in names]) & (sens_ant > 0)
    near = (geo["dground"] < 100.0) & (sens_ant > 0)
    if how == "core" and np.any(core | near):
        cand = np.flatnonzero(core if np.any(core) else near)
        return int(cand[np.argmax(sens_ant[cand])])
    return int(np.argmax(sens_ant))


def dd_problem(i, prev):
    """
    The several-direction problem of interval i (submods.treemf.directions.DDSolve, not solved
    yet), or None without data. prev: the previous interval's (tec, delay, valid), each
    (ndir, nant) relative to its reference, for propagation (or None).
    """
    c, S = G["c"], G["S"]
    info, nant, solint, tm = S["info"], S["nant"], S["solint"], c["treemf"]
    ndir, nsubs = c["ndir"], c["nsubs"]
    s0 = i * solint
    fr = tm["fr"] != "none"
    slots = read_interval(i, c["modelcolumns"], fr=fr)
    slots += [None] * (solint - len(slots))
    if G.get("bp") is not None:
        bpmod.apply(slots, G["bp"])
    # sensitivity per antenna over all directions, counted on the first antenna of its group (as
    # the nodes of build_nodes), for the reference
    group_of = S["group_of"]
    first = {}
    for a in range(nant - 1, -1, -1):
        first[group_of[a]] = a
    sens_ant = np.zeros(nant)
    power, power_bl = model_powers(slots, ndir)
    for sl, m2 in zip(slots, power_bl):
        if sl is None:
            continue
        g1, g2 = group_of[sl["a1"]], group_of[sl["a2"]]
        keep = g1 != g2
        for g, v in zip(np.concatenate([g1[keep], g2[keep]]), np.concatenate([m2[keep], m2[keep]])):
            sens_ant[first[g]] += v
    if not np.any(sens_ant > 0):
        return None
    tmid = info.t0 + (s0 + (solint - 1) / 2) * info.dt if tm["geometry_time"] == "interval" else info.t0
    geos = [geometry(info.names, info.pos, S["dirs"][d], tmid, tm["height"] * 1e3) for d in range(ndir)]
    ref = choose_ref(info.names, sens_ant, geometry(info.names, info.pos, info.pdir, tmid,
                                                    tm["height"] * 1e3), tm["ref"])
    fitter, fitter_sh = S["fitter"], S["fitter_sh"]
    dshare = fitter_sh is not None and tm["delayshare_used"]
    nu0 = S["nu_blk"][0]
    pok = prev is not None and np.any(prev[2][:, ref])

    def make_prior(d, sig2, shared):
        tec_mu, tec_sig = np.zeros(nant), np.full(nant, np.inf)
        if tm["tecprior"] == "geometric":
            tec_sig = geometric_tec_sigma(geos[d], ref, tm["tecsig100"], tm["tecsigmin"], None,
                                          tm["priorcal"])
        dl_mu = np.zeros(nant)
        nodelay = shared and dshare  # the delay is fixed in the fits with the shared terms
        dl_sig = np.full(nant, np.inf if tm["delaysigma"] is None or nodelay else tm["delaysigma"] * 1e-9)
        if pok and prev[2][d, ref]:
            ok = prev[2][d].copy()
            tec_mu[ok] = prev[0][d, ok] - prev[0][d, ref]
            tec_sig[ok] = tm["propagate_tecsigma"]
            if not nodelay:
                dl_mu[ok] = prev[1][d, ok] - prev[1][d, ref]
                dl_sig[ok] = tm["propagate_delaysigma"] * 1e-9
            tec_mu[ref], dl_mu[ref] = 0.0, 0.0
        return Prior(nant, ref, sig2, nu0, tec_mu, tec_sig, dl_mu, dl_sig, scale=fitter.scale)

    # the prior of the shared delay (zero mean with delaysigma, or the propagated delay)
    dmu = np.zeros(nant)
    dsig = np.full(nant, np.inf if tm["delaysigma"] is None else tm["delaysigma"] * 1e-9)
    if pok:
        d0 = int(np.flatnonzero(prev[2][:, ref])[0])
        ok = prev[2][d0]
        dmu[ok] = prev[1][d0, ok] - prev[1][d0, ref]
        dsig[ok] = tm["propagate_delaysigma"] * 1e-9
    dsig[ref] = np.inf
    terms = FrDDTerms(i, ref) if fr else None
    s = DDSolve(slots, ndir, nant, solint, nsubs, S["factors"], group_of, S["blocks"], info.nu,
                   fitter, fitter_sh, ref, make_prior, delayshare=dshare,
                   offsetshare=fitter_sh is not None and tm["offsetshare_used"], nsweep=tm["nsweep"],
                   T0=tm["T0"], delay_mu=dmu, delay_sig=dsig, use=terms.use if fr else None,
                   pass_start=terms.pass_start if fr else None, power=power)
    s.fr_terms = terms
    return s


class FrDDTerms:
    """
    The per-direction terms of the joint Faraday rotation fit of interval i with several
    directions (directions.solve_dd `use` and `pass_start`), on both fitters.
    fr=tied: per direction eta from its kappa and the RM centre keep_d + slow RM (fr_tied_terms
    of the direction; one slow RM for all directions; factor and comp for the kappa profile).
    fr=free, fr_ddfree=shared: one RM per station for all directions. Pass 0: the brightest
    direction with a free RM, the others with its RM (per antenna, the mean over its
    sub-solutions) fixed. Before each later pass the shared RM is updated from the residual sums
    of all directions (faraday.joint_rm_step), and every direction uses it fixed.
    fr_ddfree=direction: a free RM per direction.
    """

    def __init__(self, i, ref):
        c, S = G["c"], G["S"]
        self.i, self.ref, self.nant = i, ref, S["nant"]
        self.ddfree = c["treemf"]["fr_ddfree"]
        self.fits = [f for f in (S["fitter"], S["fitter_sh"]) if f is not None]
        self.mode = G.get("fr_mode", "free")
        self.factor, self.comp = None, None  # kappa profile: factor and centre compensation
        self.r_sh = None  # the shared free RM (per antenna), once set
        self.shared = self.mode == "free" and self.ddfree == "shared"

    def set_all(self, mode, eta, rmc):
        for f in self.fits:
            f.set_mode(mode)
            f.set_fr(eta, rmc)

    def use(self, d, s):
        if self.mode == "tied":
            kap, centre = fr_tied_terms(self.i, self.ref, d, self.factor, self.comp)
            self.set_all("tied", self.fits[0].eta_from_kappa(kap), centre)
            return
        if not self.shared:
            self.set_all("free", None, None)
            return
        if self.r_sh is not None:
            self.set_all("tied", None, self.r_sh)  # no tie: the shared RM fixed
            return
        d0 = s.order[0] if s.order else d
        self.set_all("free", None, None)
        if d != d0 and s.params[d0] is not None:
            self.set_all("tied", None, self.brightest_rm(s))

    def brightest_rm(self, s):
        """Per-antenna RM of the brightest direction's free fit (mean over its sub-solutions)."""
        d0 = s.order[0]
        self.set_all("free", None, None)
        nodes = s.probs[d0]["nodes"]
        rmv = self.fits[0].rm_of(s.params[d0], [nd["ant"] for nd in nodes])
        acc, cnt = np.zeros(self.nant), np.zeros(self.nant)
        for k, nd in enumerate(nodes):
            acc[nd["ant"]] += rmv[k]
            cnt[nd["ant"]] += 1
        r = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
        r[self.ref] = 0.0
        return r

    def pass_start(self, s):
        if not self.shared or not s.order:
            return
        if self.r_sh is None:
            # from the brightest direction's free fit: its RM moves into the shared centre
            self.r_sh = self.brightest_rm(s)
            d0 = s.order[0]
            par = s.params[d0].copy()
            par[:, 3] = 0.0
            s.params[d0] = par
        f = self.fits[0]
        uR, uL, W = fr_dd_sums(s, f, lambda d: np.zeros(self.nant), self.nant)
        self.r_sh = joint_rm_step(uR, uL, W, self.r_sh, self.ref, f.lam2, f.rmmax, f.rmstep)


def fr_dd_sums(dds, fitter, keep_of, nant):
    """Residual sums of the slow-RM update (fr_slow_sums) of a tied several-direction solve
    (directions.DDSolve), summed over the directions, each from its problem on the current residual
    of the others; keep_of(d): the RM centre without the slow RM of direction d."""
    tot = None
    for d in dds.order:
        prob = dds.build(d, dds.nfree, absw=True)
        dds.use(d)
        sm = fr_slow_sums(prob, dds.params[d], fitter, sorted(set(prob["node_of"][:, dds.ref])),
                          keep_of(d), nant)
        tot = sm if tot is None else tuple(a + b for a, b in zip(tot, sm))
    return tot


def solve_interval_dd(i, prev):
    """
    Solve interval i for several directions (dd_problem; with tec3 at the interval's C3). prev
    as in dd_problem.

    Returns
    -------
    dict
        tec, phase, delay, weight: (nsub, nant, ndir) on the finest sub-solution grid; ref; the
        last sub-solution as `last`; diagnostics.
    """
    c, S = G["c"], G["S"]
    nant, solint, nsub, tm = S["nant"], S["solint"], S["nsub"], c["treemf"]
    ndir = c["ndir"]
    t0 = time.time()
    shape = (nsub, nant, ndir)
    out = dict(tec=np.zeros(shape), phase=np.zeros(shape), delay=np.zeros(shape),
               weight=np.zeros(shape), ref=-1, last=None, nodes=0, sweeps=0, sparse=0,
               centre=np.zeros(nant), passes=0, rm=np.zeros(shape), sums=None)
    fr = tm["fr"] != "none"
    dds = dd_problem(i, prev)
    if dds is None:
        return out
    fitter, ref = S["fitter"], dds.ref
    if G.get("c3") is not None:
        dds.set_c3(G["c3"][i])
    dds.run(tm["ddpasses"], tm["ddtol"])
    res = dds.result()
    nnode = 0
    for d in range(ndir):
        par, prob = res["params"][d], res["probs"][d]
        if par is None:
            continue
        nodes = prob["nodes"]
        nnode += len(nodes)
        ref_nodes = set(prob["node_of"][:, ref])
        tec, off, dl = fitter.physical(par)
        if fr:
            dds.use(d)
            rmv = fitter.rm_of(par, [nd["ant"] for nd in nodes])
        for s in range(nsub):
            k = prob["node_of"][s * solint // nsub]
            out["tec"][s, :, d], out["phase"][s, :, d], out["delay"][s, :, d] = tec[k], off[k], dl[k]
            if fr:
                out["rm"][s, :, d] = rmv[k]
            out["weight"][s, :, d] = [1.0 if nodes[kk]["sens"] > 0 or kk in ref_nodes else 0.0 for kk in k]
    out.update(ref=ref, nodes=nnode, passes=res["passes"], order=res["order"],
               changes=res["changes"], sig2=res["sig2"], shared_delay=res["delay"],
               shared_offset=res["offset"], power=dds.power,
               last=(out["tec"][-1].T.copy(), out["delay"][-1].T.copy(), out["weight"][-1].T > 0))
    if fr and G.get("fr_mode") == "tied":
        out["sums"] = fr_dd_sums(dds, fitter, lambda d: fr_keep(i, ref, d), nant)
    out["seconds"] = time.time() - t0
    out["c3"] = fitter.c3
    return out


def c3_grid(tm):
    """The C3 grid of tec3=auto (MHz^2)."""
    return np.arange(0.0, tm["tec3_max"] + tm["tec3_step"] / 2, tm["tec3_step"])


def c3_profile_interval(i):
    """
    Whole-array log likelihood of interval i over the C3 grid: one solve at tec3_start, then the
    hard sweeps (with the priors) from that solution at each grid value, the objective without
    the prior penalties: a larger C3 explains the same phase with a smaller TEC, so the TEC
    prior penalty would pull C3 to the top of the grid where the data do not constrain it.
    (i, profile) or (i, None) without data.
    """
    c, S = G["c"], G["S"]
    tm = c["treemf"]
    if c["ndir"] > 1:
        return c3_profile_interval_dd(i)
    P = prepare(i)
    if P["ref"] < 0:
        return i, None
    prob, sig2 = P["prob"], P["sig2"]
    fitter = S["fitter"]
    fitter.set_c3(1e12 * tm["tec3_start"])
    prior, _ = interval_prior(i, P, None)
    ref_nodes = sorted(set(prob["node_of"][:, P["ref"]]))
    params0, _ = treemf(prob, ref_nodes, fitter, sig2, prior, tm["nsweep"], tm["T0"])
    grid = c3_grid(tm)
    prof = np.zeros(len(grid))
    # continuation along the grid: up from the start value, then down, each grid value starting
    # from the solution at its neighbour (few sweeps per value). The first sweep always has
    # the grid search: a step of C3 moves the optimum of a long baseline by many radians and to
    # other peaks, so refinements from the neighbour alone favour the start value.
    j0 = int(np.argmin(np.abs(grid - tm["tec3_start"])))
    for order in (range(j0, len(grid)), range(j0 - 1, -1, -1)):
        params = params0
        for j in order:
            fitter.set_c3(1e12 * grid[j])
            params, _ = converge(prob, params, set(ref_nodes), fitter, prior,
                                 local=tm["profile_fits"] == "local", nsearch=1)
            prof[j] = array_objective(prob, params, fitter, None, ref_nodes) / sig2
    return i, prof


def c3_profile_interval_dd(i):
    """
    c3_profile_interval for several directions: the directions solved at tec3_start, then the
    profile from the brightest direction (tec3_ddprofile=bright) or from all of them (all).
    """
    tm = G["c"]["treemf"]
    dds = dd_problem(i, None)
    if dds is None:
        return i, None
    dds.set_c3(1e12 * tm["tec3_start"])
    dds.run(tm["ddpasses"], tm["ddtol"])
    grid = c3_grid(tm)
    j0 = int(np.argmin(np.abs(grid - tm["tec3_start"])))
    prof = (c3_profile_all if tm["tec3_ddprofile"] == "all" else c3_profile_bright)(dds, 1e12 * grid, j0)
    return i, prof


def read_fof2(fn):
    """Ionosonde foF2 series: (times in MJD seconds, foF2 in MHz), sorted by time."""
    import datetime
    t, f = [], []
    mjd0 = datetime.datetime(1858, 11, 17, tzinfo=datetime.timezone.utc)
    with open(fn) as fh:
        for line in fh:
            line = line.split("#")[0].split()
            if len(line) < 2:
                continue
            try:
                tt = float(line[0]) * 86400.0  # MJD in days
            except ValueError:
                d = datetime.datetime.fromisoformat(line[0].replace("Z", "+00:00"))
                if d.tzinfo is None:
                    d = d.replace(tzinfo=datetime.timezone.utc)
                tt = (d - mjd0).total_seconds()
            if line[1].lower() in ("nan", "-", "na"):
                continue
            t.append(tt)
            f.append(float(line[1]))
    if not t:
        raise ValueError(f"no foF2 values in {fn}")
    o = np.argsort(t)
    return np.asarray(t)[o], np.asarray(f)[o]


def c3_track(t_start):
    """
    tec3=auto: C3 per interval (Hz^2) from the stacked whole-array profiles, and the details for
    <h5parm>.tec3.npz.
    """
    c, S = G["c"], G["S"]
    tm, nint = c["treemf"], S["nint"]
    grid = c3_grid(tm)
    prof = np.full((nint, len(grid)), np.nan)
    for k, (i, p) in enumerate(parallel_map(c3_profile_interval, range(nint), "C3 profiles",
                                             intervals=lambda i: [i])):
        if p is not None:
            prof[i] = p
        if (k + 1) % max(1, nint // 10) == 0 or k + 1 == nint:
            print(f"  {k + 1}/{nint} C3 profiles done ({time.time() - t_start:.0f} s)", flush=True)
    return c3_select(prof, t_start)


def c3_select(prof, t_start, verbose=True):
    """
    tec3=auto: the C3 track from per-interval profiles prof (nint, ngrid; NaN without data):
    block sums, the optional foF2 prior and the track with at most tec3_maxstep per block.
    Returns C3 per interval (Hz^2) and the details for <h5parm>.tec3.npz.
    """
    c, S = G["c"], G["S"]
    tm, nint, info = c["treemf"], S["nint"], S["info"]
    grid = c3_grid(tm)
    block_of = S["c3_block_of"]
    nblock = int(block_of.max()) + 1
    bprof = np.zeros((nblock, len(grid)))
    for i in range(nint):
        fin = np.isfinite(prof[i])
        if np.any(fin):  # outside a profile window (fr with tec3=auto): excluded
            bprof[block_of[i]] += np.where(fin, prof[i] - np.max(prof[i][fin]), -np.inf)
    tblock = info.t0 + block_times((np.arange(nint) * S["solint"] + (S["solint"] - 1) / 2) * info.dt,
                                   block_of, nblock)
    pmean = np.full(nblock, np.nan)
    psig = np.full(nblock, np.nan)
    post = bprof.copy()
    if tm["tec3_fof2file"] is not None:
        ft, ff = read_fof2(tm["tec3_fof2file"])
        fof2 = np.interp(tblock, ft, ff)
        pmean = tm["tec3_fof2factor"] * (0.16 * fof2 ** 2 + 1.6)
        psig = np.maximum(tm["tec3_fof2width"] * pmean, 1e-3)
        post += -0.5 * ((grid[None, :] - pmean[:, None]) / psig[:, None]) ** 2
        far = (tblock < ft[0] - 3600) | (tblock > ft[-1] + 3600)
        if np.any(far):
            print(f"WARNING: {int(far.sum())} C3 blocks are more than 1 h outside the foF2 series "
                  f"of {tm['tec3_fof2file']} (nearest value used)")
    maxstep = int(np.floor(tm["tec3_maxstep"] / tm["tec3_step"] + 1e-9))
    path, _ = viterbi(post, maxstep)
    blk = grid[path]
    # 1-sigma range of each block's posterior (where it drops by 0.5 from its peak)
    lo, hi = np.full(nblock, np.nan), np.full(nblock, np.nan)
    for b in range(nblock):
        ok = post[b] >= post[b].max() - 0.5
        if np.any(bprof[b] != 0):
            lo[b], hi[b] = grid[ok].min(), grid[ok].max()
    c3_int = 1e12 * to_intervals(blk[:, None], block_of, nint)[:, 0]
    if not verbose:
        return c3_int, dict(grid=grid, profile=prof, block_profile=bprof, block_of=block_of,
                            track=blk, track_lo=lo, track_hi=hi, block_time=tblock,
                            prior_mean=pmean, prior_sigma=psig)
    print(f"C3 track ({time.time() - t_start:.0f} s): grid 0-{tm['tec3_max']:g} MHz^2 in steps of "
          f"{tm['tec3_step']:g}, start {tm['tec3_start']:g}, {nblock} blocks of "
          f"{tm['tec3_block']:g} min, max step {tm['tec3_maxstep']:g} MHz^2 per block"
          + (f", profiles from {'all directions' if tm['tec3_ddprofile'] == 'all' else 'the brightest direction'}"
             if c["ndir"] > 1 else "")
          + (f", foF2 prior from {tm['tec3_fof2file']} (factor {tm['tec3_fof2factor']:g}, "
             f"width {tm['tec3_fof2width']:g})" if tm["tec3_fof2file"] else "")
          + "; C3 per block (MHz^2) [range where the block posterior is within 0.5 of its peak]"
          + (" {prior mean}" if tm["tec3_fof2file"] else ""))
    for b in range(nblock):
        print(f"  block {b:3d}: {blk[b]:5.1f} [{lo[b]:5.1f}, {hi[b]:5.1f}]"
              + (f" {{{pmean[b]:.1f}}}" if tm["tec3_fof2file"] else ""))
    return c3_int, dict(grid=grid, profile=prof, block_profile=bprof, block_of=block_of,
                        track=blk, track_lo=lo, track_hi=hi, block_time=tblock,
                        prior_mean=pmean, prior_sigma=psig)


def track_prob(P):
    """
    Nodes of interval P for the delay track, when they differ from the solve's: (prob, ref), or
    None.
    - The core stations tied (as tiecore) when they are solved separately and the reference is a
      core station: each station's track then uses its baselines to the whole core, not to one
      core station, and the reference is the same core station in every interval.
    - Each station's node at least delaytrack_nodetime long (within the interval): at low S/N a
      station's coherent sum over a longer node sets the delay better than the sum of the maps of
      shorter nodes, each with its own TEC (sub-solutions shorter than that, e.g. with
      solutions_per_direction).
    """
    S, tm = G["S"], G["c"]["treemf"]
    nant, names, group_of = S["nant"], S["info"].names, S["group_of"]
    g, f, ref = group_of.copy(), S["factors"].copy(), P["ref"]
    core = [a for a in range(nant) if names[a].startswith("CS") and group_of[a] == a]
    tie = not tm["tiecore"] and len(core) >= 2 and P["ref"] in core
    if tie:
        sens_ant = np.zeros(nant)
        for nd in P["prob"]["nodes"]:
            sens_ant[nd["ant"]] += nd["sens"]
        g[core] = 2 * nant
        f[core] = f[core].min()
        ref = min(a for a in core if sens_ant[a] > 0)
    sub = S["info"].dt * S["solint"] / S["nsub"]
    fmin = int(min(S["nsub"], max(1, np.floor(tm["delaytrack_nodetime"] / sub + 1e-6))))
    coarse = np.any(f < fmin)
    f = np.maximum(f, fmin)
    if not tie and not coarse:
        return None
    prob = build_nodes(P["slots"], nant, S["solint"], S["nsub"], f, g, S["blocks"])
    nfree = sum(S["fitter"].free) + int(G.get("fr_mode") == "free")
    for nd in prob["nodes"]:
        if 0 < nd["nblk"] < nfree:
            nd["sens"] = 0.0
    isolate(prob, set(prob["node_of"][:, ref]))
    return prob, ref


def track_ref_key(ref):
    """
    The reference node that the delay-track maps of an interval with reference ref (from
    profile_interval) are relative to: -2 for the core tied for the track (track_prob; its
    reference is the first core station with data, which changes when that station has no data,
    while the node and so the maps stay the same), else the reference station's group. Maps
    stack only when their keys are equal.
    """
    S, tm = G["S"], G["c"]["treemf"]
    names, group_of = S["info"].names, S["group_of"]
    core = [a for a in range(S["nant"]) if names[a].startswith("CS") and group_of[a] == a]
    if not tm["tiecore"] and len(core) >= 2 and ref in core:
        return -2
    return int(group_of[ref])


def profile_interval(i):
    """Delay-TEC maps and TEC log priors of interval i for the delay track, and its reference,
    on the nodes of track_prob: (i, ref, maps, lp), maps a dict antenna -> (ntec, ntau) map of the
    antennas whose map is finite (the others are NaN; the maps go to the main process through a
    pipe, and with the clock model's finer delay bins those of all antennas are a few hundred MB
    per interval)."""
    S = G["S"]
    P = prepare(i)
    if P["ref"] < 0:
        return i, -1, None, None
    ref, wide, prob = P["ref"], S["wide"], P["prob"]
    tp = track_prob(P)
    if tp is not None:
        prob, ref = tp
    prior = Prior(S["nant"], ref, P["sig2"], S["nu_blk"][0], P["tec_mu"], P["tec_sig"],
                  scale=wide.scale)
    ref_nodes = sorted(set(prob["node_of"][:, ref]))
    tm = G["c"]["treemf"]
    fr = None
    if tm["fr"] != "none":
        f = S["fitter"]
        fr = (f.lam2, tm["fr_rmmax"], f.rmstep)
    maps, lp = interval_maps(prob, ref_nodes, wide, P["sig2"], prior, S["nant"],
                             tm["delaytrack_tecwander"], fr)
    return i, ref, {a: maps[a] for a in range(S["nant"]) if np.all(np.isfinite(maps[a]))}, lp


def load_rmextract(c, info):
    """
    RM per antenna from RMextract (getRM) over the MS time range, for the 'rmextract' RM prior:
    (times, rm (ntime, nant)), or None when RMextract is not available or fails.
    """
    tm = c["treemf"]
    try:
        from RMextract.getRM import getRM
    except ImportError as e:
        print(f"WARNING: rmprior=rmextract but RMextract cannot be imported ({e}); no RM prior mean")
        return None
    kw = dict(ionexPath=tm["rmextract_ionexpath"], timestep=300.0)
    if tm["rmextract_server"]:
        kw["server"] = tm["rmextract_server"]
    if tm["rmextract_prefix"]:
        kw["prefix"] = tm["rmextract_prefix"]
    try:
        res = getRM(MS=c["ms"], **kw)
    except Exception as e:  # network or IONEX problems: run without the prior mean
        print(f"WARNING: RMextract getRM failed ({e}); no RM prior mean")
        return None
    times = np.asarray(res["times"], float)
    rm = np.full((len(times), len(info.names)), np.nan)
    for a, n in enumerate(info.names):
        if n in res["RM"]:
            rm[:, a] = np.asarray(res["RM"][n]).ravel()[:len(times)]
    print(f"RMextract: {len(times)} times, RM for {int(np.sum(np.isfinite(rm[0])))} antennas")
    return times, rm


def rmextract_at(rmx, t):
    """RMextract RM per antenna interpolated to time t."""
    times, rm = rmx
    return np.array([np.interp(t, times, rm[:, a]) if np.all(np.isfinite(rm[:, a])) else np.nan
                     for a in range(rm.shape[1])])


def interval_times():
    """Centre times of the solution intervals (MJD s)."""
    S = G["S"]
    info, solint, nint = S["info"], S["solint"], S["nint"]
    return info.t0 + (np.arange(nint) * solint + (np.minimum(solint, info.nslot - np.arange(nint) * solint)
                                                  - 1) / 2) * info.dt


def fr_inputs(t_start):
    """
    Joint Faraday rotation fit, fr=tied: kappa (and the slant TEC for term 2) per direction,
    interval and antenna, and the applied RM per interval and antenna (computed for the phase
    centre, so the same for every direction), in G (fr_kappa and fr_stec (ndir, nint, nant),
    fr_rmapp (nint, nant)). Returns them for the .fr.npz.
    """
    from submods.treemf.faraday import read_applied_rm, spinifex_kappa
    c, S = G["c"], G["S"]
    tm, info, nint, nant, ndir = c["treemf"], S["info"], S["nint"], S["nant"], c["ndir"]
    tmid = interval_times()
    out = dict(interval_time=tmid)
    G["fr_kappa"], G["fr_stec"], G["fr_rmapp"] = None, None, None
    if tm["fr"] != "tied":
        if tm["fr_applied"] != "none" or tm["fr_appliedsolve"] != "none":
            print("fr=free: fr_applied and fr_appliedsolve are not used (the free RM is the RM left in the data)")
        return out

    def to_int(t, v, names_in=None):
        """(ntime, nant_in) on times t -> (nint, nant) at the interval centres (NaN without)."""
        res = np.full((nint, nant), np.nan)
        for j in range(v.shape[1]):
            a = j if names_in is None else (info.names.index(names_in[j]) if names_in[j] in info.names else -1)
            if a >= 0 and np.all(np.isfinite(v[:, j])):
                res[:, a] = np.interp(tmid, t, v[:, j])
        return res

    kap = stec = rm_sp = None
    kf = tm["fr_kappa"]
    need_sp = kf == "spinifex" or tm["fr_applied"] == "spinifex"
    aps = None
    if tm["fr_appliedsolve"] != "none":
        # the slant TEC of every direction for its term 2
        need_sp = True
        from submods.treemf.faraday import read_applied_solve
        aps = read_applied_solve(tm["fr_appliedsolve"], info.names,
                                 info.t0 + np.arange(info.nslot) * info.dt, S["solint"], tmid)
    if isinstance(kf, str) and kf != "spinifex":
        z = np.load(kf)
        names_in = [str(n) for n in z["ant"]]
        kap = np.stack([to_int(z["times"], z["kappa"], names_in)] * ndir)
        if "stec" in z.files:
            stec = np.stack([to_int(z["times"], z["stec"], names_in)] * ndir)
        elif tm["fr_term2"] == "spinifex":
            need_sp = True
        print(f"kappa from {kf} ({len(names_in)} antennas)" + (", the same for all directions" if ndir > 1 else ""))
    if need_sp:
        step = tm["fr_spinifex_step"]
        t0, t1 = info.t0 - info.dt / 2, info.t0 + (info.nslot - 0.5) * info.dt
        tg = np.arange(t0, t1 + step, step)
        t1s = time.time()
        dirs = [info.pdir] if ndir == 1 else list(S["dirs"])
        sp = [spinifex_kappa(info.pos, info.used, tg, dd, tm["fr_ionexdir"], tm["fr_ionexprefix"],
                             tm["fr_ionexserver"], tm["fr_height"]) for dd in dirs]
        if aps is not None and aps[0] is None:
            # kappa and slant TEC of the earlier solve's direction
            k_a, s_a, _ = spinifex_kappa(info.pos, info.used, tg, aps[3], tm["fr_ionexdir"], tm["fr_ionexprefix"],
                                         tm["fr_ionexserver"], tm["fr_height"])
            # times the earlier solve's kappa factor, from the table sol000/treemf_kappa
            from submods.treemf.faraday import applied_solve_kappa_factor
            kfac0 = applied_solve_kappa_factor(tm["fr_appliedsolve"], tmid)
            aps = (to_int(tg, k_a) * kfac0[:, None], to_int(tg, s_a), aps[2], aps[3])
        if tm["fr_applied"] == "spinifex":
            # the applied RM of the phase centre
            r_pc = sp[0][2] if ndir == 1 else spinifex_kappa(
                info.pos, info.used, tg, info.pdir, tm["fr_ionexdir"], tm["fr_ionexprefix"],
                tm["fr_ionexserver"], tm["fr_height"])[2]
            rm_sp = to_int(tg, r_pc)
        print(f"spinifex ({time.time() - t1s:.0f} s): kappa and slant TEC for {len(info.used)} antennas "
              f"{'' if ndir == 1 else f'and {ndir} directions '}on {len(tg)} times (IONEX prefix "
              f"{tm['fr_ionexprefix']} in {tm['fr_ionexdir']})")
        if kap is None:
            kap = np.stack([to_int(tg, k_sp) for k_sp, _, _ in sp])
        if stec is None:
            stec = np.stack([to_int(tg, s_sp) for _, s_sp, _ in sp])
    if isinstance(kf, float):
        kap = np.full((ndir, nint, nant), kf)
    kap = kap * tm["fr_kappafactor"]
    rmapp = None
    if tm["fr_applied"] == "spinifex":
        rmapp = rm_sp
        print("applied RM: spinifex recomputation (a proxy for the RM applied to the data)")
    elif isinstance(tm["fr_applied"], list):
        rmapp = read_applied_rm(tm["fr_applied"], info.names, tmid)
        print(f"applied RM from {', '.join(tm['fr_applied'])}")
    u = info.used
    for d in range(ndir):
        k_d = kap[d][:, u]
        ok = np.isfinite(k_d)
        lab = "" if ndir == 1 else " " + c["modelcolumns"][d]
        print(f"kappa{lab} (rad/m^2 per TECU, factor "
              f"{tm['fr_kappafactor']:g}): median {np.median(k_d[ok]):.4f}, range {k_d[ok].min():.4f}-"
              f"{k_d[ok].max():.4f}"
              + (f"; slant TEC (term 2) {np.nanmin(stec[d][:, u]):.1f}-{np.nanmax(stec[d][:, u]):.1f} TECU"
                 if stec is not None and tm["fr_term2"] == "spinifex" else "; no term 2"))
    G["fr_kappa"], G["fr_stec"], G["fr_rmapp"] = kap, stec, rmapp
    G["fr_appsolve"] = None
    if aps is not None:
        G["fr_appsolve"] = dict(k0=aps[0], s0=aps[1], tec0=aps[2])
        fr_appliedsolve_report(tm, aps, kap, stec, u, c["modelcolumns"], fitter_lam2max())
        out.update(appliedsolve_tec=aps[2], appliedsolve_kappa=aps[0], appliedsolve_stec=aps[1])
    sq = (lambda v: v[0]) if ndir == 1 else (lambda v: v)
    out.update(kappa=sq(kap), stec=np.zeros(0) if stec is None else sq(stec),
               rm_applied=np.zeros(0) if rmapp is None else rmapp)
    return out


def fr_keep(i, ref, d=0, f=None):
    """The RM centre without the slow RM of interval i and direction d (as fr_interval_terms),
    relative to ref: minus the applied RM, plus term 2 with kappa times the factor f (default:
    the interval's)."""
    tm, nant = G["c"]["treemf"], G["S"]["nant"]
    keep = np.zeros(nant)
    kap = (fr_kfac(i) if f is None else f) * np.nan_to_num(G["fr_kappa"][d][i])
    if G.get("fr_rmapp") is not None:
        r = np.nan_to_num(G["fr_rmapp"][i])
        keep -= r - r[ref]
    if tm["fr_term2"] == "spinifex" and G.get("fr_stec") is not None:
        keep += (kap - kap[ref]) * np.nan_to_num(G["fr_stec"][d][i, ref])
    A = G.get("fr_appsolve")
    if A is not None:
        keep += applied_solve_rm(kap, G["fr_stec"][d][i], A["k0"][i], A["s0"][i], A["tec0"][i], ref)
    return keep


def fitter_lam2max():
    """The largest lambda^2 (m^2) of the data, for reporting RMs as rotation angles."""
    return float((299792458.0 / np.min(G["S"]["info"].nu)) ** 2)


def fr_appliedsolve_report(tm, aps, kap, stec, u, columns, lam2):
    """Log the size of the term fr_appliedsolve adds per direction (reference: the first core
    station, or the first antenna), as RM and as the rotation per hand at the lowest frequency."""
    names = G["S"]["info"].names
    ref = next((a for a in u if names[a].startswith("CS")), u[0])
    k0, s0, tec0 = aps[0], aps[1], aps[2]
    print(f"applied solve {tm['fr_appliedsolve']}: TEC of {int(np.sum(np.any(np.isfinite(tec0), 0)))} antennas, "
          f"kappa and slant TEC {'recomputed with spinifex towards its direction' if aps[3] is not None else 'from the file'}"
          f"; added RM per direction relative to {names[ref]} (rms / max over intervals and antennas, and the "
          f"rotation per hand at the lowest frequency):")
    for d in range(len(kap)):
        v = np.array([applied_solve_rm(kap[d][i], stec[d][i], k0[i], s0[i], tec0[i], ref)[u]
                      for i in range(len(tec0))])
        lab = columns[d] if len(kap) > 1 else "direction"
        print(f"  {lab}: {np.sqrt(np.mean(v ** 2)):.2e} / {np.max(np.abs(v)):.2e} rad/m^2 = "
              f"{np.sqrt(np.mean(v ** 2)) * lam2:.3f} / {np.max(np.abs(v)) * lam2:.3f} rad")


# fr with tec3=auto: half width of the kappa factor window of the 2-D profile (2 prior widths)
FR_KWIN = 0.2


def fr_block_means(results, block_of, brefs):
    """
    Per slow-RM block and antenna the mean of kappa_base TEC + term 2 (at factor 1) of the last
    pass, relative to the block's reference (intervals with another reference left out; with
    several directions weighted by the model power of each direction): M of the kappa profile's
    centre compensation (fr_profile_interval).
    """
    nant = G["S"]["nant"]
    nblock = len(brefs)
    M, W = np.zeros((nblock, nant)), np.zeros((nblock, nant))
    for i, r in results.items():
        b = block_of[i]
        ref = r["ref"]
        if ref < 0 or ref != brefs[b]:
            continue
        if r["tec"].ndim == 2:
            items = [(0, r["tec"], r["weight"], 1.0)]
        else:
            items = [(d, r["tec"][..., d], r["weight"][..., d], float(r["power"][d]))
                     for d in range(r["tec"].shape[-1])]
        for d, tec, w, pw in items:
            kap = np.nan_to_num(G["fr_kappa"][d][i])
            t2 = fr_keep(i, ref, d, 1.0) - fr_keep(i, ref, d, 0.0)
            ww = (w > 0) * pw
            M[b] += np.sum((kap[None, :] * tec + t2[None, :]) * ww, axis=0)
            W[b] += ww.sum(axis=0)
    return np.where(W > 0, M / np.maximum(W, 1e-300), 0.0)


def fr_profile_interval(i):
    """
    fr_kappa=auto and/or tec3=auto with fr=tied: log likelihood of interval i over the kappa
    factor grid, or over C3 and the factor (2-D), at the current slow RM (faraday.kappa_profile).
    A factor f changes the centre by (f_cur - f) M_b, M_b the block mean of kappa TEC + term 2
    (fr_block_means), so that the RM at the block-mean TEC stays the same: the slow RM, which was
    fitted at f_cur, would absorb that change, and only the TEC variation within the block
    constrains f. (i, (nc, nf)) or (i, None) without data or with another reference than the
    block's.
    """
    from submods.treemf.faraday import kappa_profile
    c, S = G["c"], G["S"]
    tm = c["treemf"]
    M = G["fr_Mint"][i]
    P = prepare(i)
    ref = P["ref"]
    if ref < 0 or ref != G["fr_refint"][i]:
        return i, None
    fitter = S["fitter"]
    c3i = G["c3"][i] if G.get("c3") is not None else fitter.c3
    fitter.set_c3(c3i)
    fr_interval_terms(i, ref)
    prior, _ = interval_prior(i, P, None)
    prob, sig2 = P["prob"], P["sig2"]
    ref_nodes = sorted(set(prob["node_of"][:, ref]))
    params0, _ = treemf(prob, ref_nodes, fitter, sig2, prior, tm["nsweep"], tm["T0"])
    f0 = fr_kfac(i)
    fgrid = G["fr_fgrid"] if tm["fr_kappaauto"] else np.array([f0])
    k0 = int(np.argmin(np.abs(fgrid - f0)))
    cgrid, j0 = None, 0
    kwin, cwin = np.arange(len(fgrid)), np.zeros(1, int)
    if tm["tec3"] == "auto":
        # 2-D: a window around the current solution, C3 within tec3_maxstep (the track's step
        # per block) and the factor within FR_KWIN; it moves with every update
        cg = c3_grid(tm)
        cwin = np.flatnonzero(np.abs(cg - c3i / 1e12) <= tm["tec3_maxstep"] + 1e-9)
        cgrid = 1e12 * cg[cwin]
        j0 = int(np.argmin(np.abs(cgrid - c3i)))
        if tm["fr_kappaauto"]:
            kwin = np.flatnonzero(np.abs(fgrid - f0) <= FR_KWIN + 1e-9)
            k0 = int(np.argmin(np.abs(fgrid[kwin] - f0)))

    def set_terms(f):
        kap, cen = fr_tied_terms(i, ref, 0, f, (f0 - f) * M)
        fitter.set_fr(fitter.eta_from_kappa(kap), cen)

    Pw = kappa_profile(prob, params0, fitter, sig2, prior, ref_nodes, set_terms, fgrid[kwin], k0,
                       cgrid, j0, local=tm["profile_fits"] == "local")
    if cgrid is None:
        return i, Pw
    P = np.full((len(c3_grid(tm)), len(fgrid)), np.nan)
    P[np.ix_(cwin, kwin)] = Pw
    return i, P


def fr_profile_interval_dd(i):
    """
    fr_kappa=auto with several directions: log likelihood of interval i over the kappa factor
    grid from all directions together (faraday.kappa_profile_dd: one pass over the directions per
    grid value), with the centre compensation of fr_profile_interval. (i, (1, nf)) or (i, None).
    """
    from submods.treemf.faraday import kappa_profile_dd
    tm = G["c"]["treemf"]
    M = G["fr_Mint"][i]
    dds = dd_problem(i, None)
    if dds is None or dds.ref != G["fr_refint"][i]:
        return i, None
    if G.get("c3") is not None:
        dds.set_c3(G["c3"][i])
    dds.run(tm["ddpasses"], tm["ddtol"])
    terms = dds.fr_terms
    f0 = fr_kfac(i)
    fgrid = G["fr_fgrid"]
    k0 = int(np.argmin(np.abs(fgrid - f0)))

    def set_factor(f):
        if f is None:
            terms.factor, terms.comp = None, None
        else:
            terms.factor, terms.comp = f, (f0 - f) * M

    return i, kappa_profile_dd(dds, set_factor, fgrid, k0, dds.sig2)[None, :]


def fr_map_intervals(fun, label, t_start):
    """fun(i) -> (i, value) over all intervals, in parallel: list of values (None without)."""
    nint = G["S"]["nint"]
    out = [None] * nint
    for k, (i, v) in enumerate(parallel_map(fun, range(nint), label, intervals=lambda i: [i])):
        out[i] = v
        if (k + 1) % max(1, nint // 10) == 0 or k + 1 == nint:
            print(f"  {k + 1}/{nint} {label} done ({time.time() - t_start:.0f} s)", flush=True)
    return out


def fr_select(prof, block_of, fgrid, sigma, fcur, t_start, niter=10):
    """
    Kappa factor per slow-RM block and (tec3=auto) the C3 track from the per-interval profiles
    prof ((nc, nf) or None per interval): alternately the factor per block given the C3 of each
    interval (faraday.factor_select, prior around 1 of width sigma) and the C3 track given the
    factors (c3_select, the profiles interpolated along f), until neither changes. fgrid None:
    the factor is not fitted (fcur kept). Returns factors per block, their ranges, C3 per interval
    (Hz^2, or None) and the C3 details.
    """
    from submods.treemf.faraday import factor_select
    tm = G["c"]["treemf"]
    nint = len(prof)
    nblock = len(fcur)
    c3auto = tm["tec3"] == "auto"
    cg = c3_grid(tm) if c3auto else None
    c3cur = G["c3"] if G.get("c3") is not None else None
    jc = np.array([int(np.argmin(np.abs(cg - c3cur[i] / 1e12))) if c3auto else 0 for i in range(nint)])
    f_b, lo, hi = fcur.copy(), np.full(nblock, np.nan), np.full(nblock, np.nan)
    c3_int, c3info = c3cur, None
    for _ in range(niter):
        f_new = f_b
        if fgrid is not None:
            bprof = np.zeros((nblock, len(fgrid)))
            for i, P in enumerate(prof):
                row = None if P is None else P[jc[i]]
                if row is not None and np.any(np.isfinite(row)):
                    # NaN outside the factor window (the same for all intervals of a block)
                    bprof[block_of[i]] += row - np.nanmax(row)
            f_new, lo, hi = factor_select(bprof, fgrid, sigma)
        jc_new = jc
        if c3auto:
            Q = np.full((nint, len(cg)), np.nan)
            for i, P in enumerate(prof):
                if P is None:
                    continue
                if P.shape[1] == 1:
                    Q[i] = P[:, 0]
                    continue
                win = np.any(np.isfinite(P), axis=0)  # the factor window
                for j, row in enumerate(P):
                    if win.any() and np.all(np.isfinite(row[win])):
                        Q[i, j] = np.interp(f_new[block_of[i]], fgrid[win], row[win])
            c3_int, c3info = c3_select(Q, t_start, verbose=False)
            jc_new = np.array([int(np.argmin(np.abs(cg - c3_int[i] / 1e12))) for i in range(nint)])
        done = np.all(np.abs(f_new - f_b) < 1e-4) and np.array_equal(jc_new, jc)
        f_b, jc = f_new, jc_new
        if done:
            break
    return f_b, lo, hi, c3_int, c3info


def fr_profile_update(results, block_of, brefs, Sb, t_start, p):
    """
    Between tied passes: the kappa factor per block (fr_kappa=auto) and/or the C3 track
    (tec3=auto) from profiles at the current solution; with one direction a 2-D profile over C3
    and the factor, with several directions the factor from all directions, then the C3 profile
    (tec3_ddprofile) at the new factors. The slow RM is moved by (f_old - f_new) M_b, so that the
    next pass starts from the same block-mean RM. Updates G (fr_kfac, c3); returns the new slow
    RM per block and the details.
    """
    c, S = G["c"], G["S"]
    tm, nint = c["treemf"], S["nint"]
    M = fr_block_means(results, block_of, brefs)
    G["fr_Mint"] = [M[block_of[i]] for i in range(nint)]
    G["fr_refint"] = brefs[block_of]
    nblock = len(brefs)
    fcur = np.array([G["fr_kfac"][np.flatnonzero(block_of == b)[0]] for b in range(nblock)])
    dd = c["ndir"] > 1
    fgrid = G["fr_fgrid"] if tm["fr_kappaauto"] else None
    info = {}
    if dd:
        f_b, lo, hi = fcur, np.full(nblock, np.nan), np.full(nblock, np.nan)
        if fgrid is not None:
            from submods.treemf.faraday import factor_select
            prof = fr_map_intervals(fr_profile_interval_dd, f"kappa profiles (update {p})", t_start)
            bprof = np.zeros((nblock, len(fgrid)))
            for i, P in enumerate(prof):
                if P is not None and np.all(np.isfinite(P[0])):
                    bprof[block_of[i]] += P[0] - P[0].max()
            f_b, lo, hi = factor_select(bprof, fgrid, tm["fr_kappasigma"])
            info["kappa_profile"] = np.array([np.full(len(fgrid), np.nan) if P is None else P[0] for P in prof])
            G["fr_kfac"] = f_b[block_of]
        if tm["tec3"] == "auto":
            cp = fr_map_intervals(c3_profile_interval_dd, f"C3 profiles (update {p})", t_start)
            G["c3"], c3info = c3_select(np.array([np.full(len(c3_grid(tm)), np.nan) if v is None else v
                                                  for v in cp]), t_start)
            info["c3_track"] = c3info["track"]
    else:
        prof = fr_map_intervals(fr_profile_interval, f"profiles (update {p})", t_start)
        f_b, lo, hi, c3_int, c3info = fr_select(prof, block_of, fgrid, tm["fr_kappasigma"], fcur, t_start)
        info["profile"] = np.array([np.full((len(c3_grid(tm)) if tm["tec3"] == "auto" else 1,
                                             1 if fgrid is None else len(fgrid)), np.nan)
                                    if P is None else P for P in prof])
        G["fr_kfac"] = f_b[block_of]
        if tm["tec3"] == "auto":
            G["c3"] = c3_int
            info["c3_track"] = c3info["track"]
            c3_select(c3info["profile"], t_start)  # print the track
    Sb = Sb + (fcur - f_b)[:, None] * M
    if fgrid is not None:
        print(f"  kappa factor per block (update {p}; prior width {tm['fr_kappasigma']}) "
              f"[range within 0.5 of the peak]: "
              + ", ".join(f"{f:.3f} [{a:.2f}, {b:.2f}]" for f, a, b in zip(f_b, lo, hi)), flush=True)
    info.update(kappa_factor=f_b, kappa_lo=lo, kappa_hi=hi)
    return Sb, info


def fr_slow_blocks():
    """Slow-RM block of every interval (fr_slowblock minutes; a last block of less than half a
    block joins the one before it), and the number of blocks."""
    S, tm = G["S"], G["c"]["treemf"]
    block_of = np.floor(np.arange(S["nint"]) * S["solint"] * S["info"].dt / (60 * tm["fr_slowblock"])).astype(int)
    nblock = int(block_of.max()) + 1
    if nblock > 1 and 2 * np.sum(block_of == nblock - 1) < np.sum(block_of == nblock - 2):
        block_of[block_of == nblock - 1] = nblock - 2
        nblock -= 1
    return block_of, nblock


def fr_block_start(results, members):
    """Start value of the slow RM (nant) of the block with the intervals `members`, from the
    results of the free pass (see fr_run)."""
    S, tm = G["S"], G["c"]["treemf"]
    nant = S["nant"]
    Sb = np.zeros(nant)
    refs = {i: results[i]["ref"] for i in members}
    mem = [i for i in members if refs[i] >= 0]
    if not mem:
        return Sb
    vals, cnt = np.unique([refs[i] for i in mem], return_counts=True)
    ref = int(vals[np.argmax(cnt)])
    s0, w0 = [], []
    for i in mem:
        if refs[i] != ref:
            continue
        r = results[i]
        # several directions: the brightest one of the interval
        d0 = int(r["order"][0]) if r["rm"].ndim == 3 else None
        rm_i, tec_i, w_i = ((r["rm"], r["tec"], r["weight"]) if d0 is None else
                            (r["rm"][..., d0], r["tec"][..., d0], r["weight"][..., d0]))
        d0 = d0 or 0
        s0.append(rm_i - np.nan_to_num(G["fr_kappa"][d0][i])[None, :] * tec_i
                  - fr_keep(i, ref, d0)[None, :])
        w0.append(w_i > 0)
    s0, w0 = np.concatenate(s0), np.concatenate(w0)
    for a in range(nant):
        if a != ref and w0[:, a].any():
            v = s0[w0[:, a], a]
            Sb[a] = np.median(v)
            if tm["fr_slowsigma"] is not None:
                # shrink to term 2 by the prior and the uncertainty of the median (its scatter;
                # the values of the sub-solutions of an interval are not independent)
                nind = max(1, len(v) // max(1, S["nsub"]))
                sm2 = (1.2533 * 1.4826 * np.median(np.abs(v - Sb[a]))) ** 2 / nind
                Sb[a] *= tm["fr_slowsigma"] ** 2 / (tm["fr_slowsigma"] ** 2 + sm2)
    return Sb


def fr_slow_update(results, members, block_of, S_cur):
    """
    The slow RM per block after a tied pass, from the residual sums of the intervals `members`
    (faraday.slow_rm_blocks, which adds them in time order), solved with S_cur (nblock, nant).
    The blocks without an interval in `members` keep S_cur. Returns the slow RM and the reference
    per block (-1: none).
    """
    S, tm = G["S"], G["c"]["treemf"]
    nint, fitter = S["nint"], S["fitter"]
    refs, sums, sig2s = np.full(nint, -1), [None] * nint, [1.0] * nint
    for i in members:
        refs[i], sums[i] = results[i]["ref"], results[i]["sums"]
        sig2s[i] = float(np.mean(np.atleast_1d(results[i].get("sig2", 1.0))))
    prec = 0.0 if tm["fr_slowsigma"] is None else tm["fr_slowsigma"] ** -2
    return slow_rm_blocks(sums, block_of, refs, S["nant"], fitter.lam2, fitter.rmmax, fitter.rmstep,
                          S_cur=S_cur, prec=prec, sig2=sig2s)


def fr_update_report(p, Sb, S_old, t_start):
    """Print the size of slow-RM update p; returns the largest change of the RR-LL phase (rad)."""
    dS = np.abs(Sb - S_old)
    dph = 2 * float(np.max(G["S"]["fitter"].lam2)) * float(dS.max())
    print(f"  slow RM update {p}: change rms {np.sqrt(np.mean(dS ** 2)):.4f}, max {dS.max():.4f} rad/m^2 "
          f"({dph:.3f} rad RR-LL phase at the lowest frequency) ({time.time() - t_start:.0f} s)",
          flush=True)
    return dph


def fr_pipelined(nblock):
    """
    Whether the slow-RM blocks can go through the passes of fr=tied independently: several blocks,
    and nothing between the passes that needs all of them: no profiles (fr_kappa=auto, tec3=auto),
    no convergence test (fr_tol=0), no propagation between intervals and no warm start.
    """
    c = G["c"]
    tm = c["treemf"]
    return (nblock > 1 and tm["fr_tol"] <= 0 and not tm["fr_kappaauto"] and tm["tec3"] != "auto"
            and not tm["propagate"] and not (tm["fr_warmstart"] and c["ndir"] == 1))


def fr_pass_job(job):
    """Worker of fr_run_pipelined: solve an interval with the state of its pass and block (set in
    this process only). Returns (pass, interval, result)."""
    feed, p, i, (mode, slow) = job
    nint, nant = G["S"]["nint"], G["S"]["nant"]
    G["feed"], G["fr_mode"], G["fr_p0"] = feed, mode, None
    G["fr_S"] = None if slow is None else np.broadcast_to(slow, (nint, nant))
    G["fr_kfac"] = None if slow is None else np.ones(nint)
    (_, r), = solve_chunk([i])
    return p, i, r


def fr_run_pipelined(t_start, block_of, nblock):
    """
    The free pass and the fr_npass tied passes of fr_run with the slow-RM blocks independent of
    each other (pipeline.PassPipeline): the slow RM of a block and the next pass over its intervals
    follow as soon as its intervals have finished a pass. Every value is computed from the same
    numbers in the same order as pass by pass. Returns the results of the last pass and the slow RM
    (nblock, nant) of every tied pass, or None when the intervals are too small for one process
    each (pipeline_map).
    """
    S = G["S"]
    nint, nant, npass = S["nint"], S["nant"], G["c"]["treemf"]["fr_npass"]
    out = pipeline_map(fr_pass_job, npass + 1, range(nint), block_of, "solve")
    if out is None:
        return None
    pipe, finished = out
    for b in range(nblock):
        pipe.open_block(0, b, ("free", None))
    labels = ["intervals (free RM)"] + [f"intervals (tied, pass {p})" for p in range(1, npass + 1)]
    members = [np.flatnonzero(block_of == b) for b in range(nblock)]
    results = [{} for _ in labels]
    ndone, bdone = np.zeros(npass + 1, int), np.zeros((npass + 1, nblock), int)
    hist = [np.zeros((nblock, nant)) for _ in range(npass)]  # hist[p - 1]: slow RM of tied pass p
    for p, i, r in finished:
        b = block_of[i]
        results[p][i] = r
        ndone[p] += 1
        bdone[p, b] += 1
        if ndone[p] % max(1, nint // 10) == 0 or ndone[p] == nint:
            print(f"  {ndone[p]}/{nint} {labels[p]} done ({time.time() - t_start:.0f} s)", flush=True)
        if p == npass:
            continue
        if bdone[p, b] == len(members[b]):
            if p == 0:
                hist[0][b] = fr_block_start(results[0], members[b])
            else:
                hist[p][b] = fr_slow_update(results[p], members[b], block_of, hist[p - 1])[0][b]
            pipe.open_block(p + 1, b, ("tied", hist[p][b].copy()))
            for k in members[b]:
                del results[p][k]
        if p > 0 and ndone[p] == nint:
            fr_update_report(p, hist[p], hist[p - 1], t_start)
    G["fr_mode"], G["fr_S"], G["fr_kfac"] = "tied", hist[-1][block_of], np.ones(nint)
    return results[npass], hist


def fr_tied_info(frinfo, hist, block_of, nblock, p, pinfo):
    """Print the summary of the tied passes and add the slow RM and the kappa factors to frinfo."""
    tm = G["c"]["treemf"]
    print(f"fr=tied: {nblock} slow-RM blocks of {tm['fr_slowblock']:g} min, {p} tied passes; "
          f"term 2 {tm['fr_term2']}, applied RM "
          f"{tm['fr_applied'] if isinstance(tm['fr_applied'], str) else 'from h5parm'}")
    frinfo.update(slow_rm_blocks=np.array(hist), slow_block_of=block_of, slow_rm=G["fr_S"],
                  kappa_factor=G["fr_kfac"])
    if pinfo:
        frinfo["kappa_factor_blocks"] = np.array([q["kappa_factor"] for q in pinfo])
        for k in ("profile", "kappa_profile", "c3_track"):
            if k in pinfo[-1]:
                frinfo[k] = pinfo[-1][k]


def fr_run(t_start, frinfo):
    """
    Joint Faraday rotation fit over all intervals: one pass with a free RM per node; for fr=tied
    then the slow RM per block (start: the median over the block of free RM - kappa TEC - centre,
    with several directions from the brightest direction of each interval; one slow RM for all
    directions) and fr_npass tied passes, the slow RM updated between them from the residual sums
    (faraday.slow_rm_blocks). The results are those of the last pass, with the slow RM it used.
    With several slow-RM blocks and nothing that couples them, the blocks go through the passes
    independently (fr_run_pipelined), with the same results.
    """
    c, S = G["c"], G["S"]
    tm, nint, nant = c["treemf"], S["nint"], S["nant"]
    ints = list(range(nint))
    G["fr_mode"], G["fr_S"] = "free", None
    tied = tm["fr"] == "tied"
    if tied:
        block_of, nblock = fr_slow_blocks()
        if fr_pipelined(nblock):
            out = fr_run_pipelined(t_start, block_of, nblock)
            if out is not None:
                results, hist = out
                fr_tied_info(frinfo, hist, block_of, nblock, tm["fr_npass"], [])
                return results
    results = run_intervals(ints, t_start, "intervals (free RM)" if tied else "intervals")
    if not tied:
        return results
    Sb = np.zeros((nblock, nant))
    for b in range(nblock):
        Sb[b] = fr_block_start(results, np.flatnonzero(block_of == b))
    G["fr_S"] = Sb[block_of]
    hist = [Sb.copy()]
    G["fr_mode"] = "tied"
    G["fr_kfac"] = np.ones(nint)
    G["fr_fgrid"] = np.arange(tm["fr_kappamin"], tm["fr_kappamax"] + tm["fr_kappastep"] / 2,
                              tm["fr_kappastep"])
    profiled = tm["fr_kappaauto"] or tm["tec3"] == "auto"
    pinfo = []
    warm = tm["fr_warmstart"] and c["ndir"] == 1
    for p in range(1, tm["fr_npass"] + 1):
        G["fr_p0"] = [results[i].get("params") for i in ints] if warm else None
        G["fr_pass"] = p
        searched = {i: r["searched"] for i, r in results.items() if r.get("searched") is not None}
        results = run_intervals(ints, t_start, f"intervals (tied, pass {p})")
        for i, gain in searched.items():  # for the summary: the gain of the search in an earlier pass
            results[i].setdefault("searched", gain)
        G["fr_p0"] = None
        if p == tm["fr_npass"]:
            break
        Sb, bref = fr_slow_update(results, ints, block_of, hist[-1])
        dph = fr_update_report(p, Sb, hist[-1], t_start)
        conv = tm["fr_tol"] > 0 and dph < tm["fr_tol"]
        if profiled:
            kfac_old = G["fr_kfac"].copy()
            c3_old = None if G.get("c3") is None else np.array(G["c3"], float)
            Sb, info = fr_profile_update(results, block_of, bref, Sb, t_start, p)
            c3_new = None if G.get("c3") is None else np.array(G["c3"], float)
            conv = conv and np.max(np.abs(G["fr_kfac"] - kfac_old)) < 0.5 * tm["fr_kappastep"] and \
                ((c3_old is None and c3_new is None) or
                 (c3_old is not None and c3_new is not None and np.allclose(c3_old, c3_new)))
            if conv:
                # the results of this pass used the old factor and C3: keep them with the solutions
                G["fr_kfac"] = kfac_old
                if c3_old is not None:
                    G["c3"] = c3_old
            else:
                pinfo.append(info)
        if conv:
            print(f"  converged after tied pass {p} (fr_tol {tm['fr_tol']:g} rad): no further passes",
                  flush=True)
            break
        hist.append(Sb.copy())
        G["fr_S"] = Sb[block_of]
    fr_tied_info(frinfo, hist, block_of, nblock, p, pinfo)
    return results


def timetrack_spectra(i):
    """
    Station spectra of solution interval i for the tracker (timeaxis.station_sums per time slot)
    with the solutions and the known part of each station's own gain in G['tt'].
    Returns (i, z, n): (nunit, solint, nh * nblk).
    """
    c, S, T = G["c"], G["S"], G["tt"]
    info, solint = S["info"], S["solint"]
    fr = T["fr"]
    slots = read_interval(i, c["modelcolumn"], fr=fr)
    slots += [None] * (solint - len(slots))
    if G.get("bp") is not None:
        bpmod.apply(slots, G["bp"])
    nf = (2 if fr else 1) * len(T["starts"])
    z = np.zeros((T["nunit"], solint, nf), np.complex64)
    n = np.zeros((T["nunit"], solint, nf), np.float32)
    kap, cen, c3 = T["kap"][i], T["cen"][i], T["c3"][i]
    for s, sl in enumerate(slots):
        t = i * solint + s
        if sl is None or not len(sl["a1"]) or t >= info.nslot:
            continue
        gain = ta.phases(info.nu, T["tec"][t], T["off"][t], T["delay"][t], c3,
                         kap * T["tec"][t] + cen if fr else None)
        gain = np.exp(1j * gain) * (T["ok"][t] * T["pw"])[:, None, None]   # no solution: not a partner
        if T.get("mix") is not None:
            timetrack_softgain(gain, t, i)
        dem = ta.phases(info.nu, T["tecref"][t], 0.0, T["delay"][t], c3,
                        kap * T["tecref"][t] + cen if fr else None)
        zz, nn = ta.station_sums(sl, gain, np.exp(-1j * dem), T["unit_of"], T["nunit"], T["starts"])
        z[:, s], n[:, s] = zz.reshape(T["nunit"], nf), nn.reshape(T["nunit"], nf)
    return i, z, n


def timetrack_softgain(gain, t, i):
    """
    Puts into gain (nant, nh, nchan; time slot t of solution interval i) the expected gains of
    the stations with a soft track (G['tt']['mix']; timeaxis.soft_track): per channel the gain of
    the track that was made without the cross-validation fold of that channel.
    """
    S, T = G["S"], G["tt"]
    info, mix, fr = S["info"], T["mix"], T["fr"]
    kap, cen, c3 = T["kap"][i], T["cen"][i], T["c3"][i]
    for a in np.flatnonzero(mix["idx"] >= 0):
        k = mix["idx"][a]
        ga = np.zeros(gain.shape[1:], complex)
        if T["chfold"] is None:      # first iteration: nothing is known of these stations
            gain[a] = ga
            continue
        for f in range(mix["w"].shape[0]):
            w = mix["w"][f, t, k]
            nz = w > 0
            ch = T["chfold"] == f
            if not nz.any() or not ch.any():
                continue
            tec = mix["tec"][f, t, k, nz].astype(float)
            ph = ta.phases(info.nu[ch], tec, mix["off"][f, t, k, nz].astype(float), T["delay"][t, a], c3,
                           kap[a] * tec + cen[a] if fr else None)
            ga[:, ch] = (w[nz][:, None, None] * np.exp(1j * ph)).sum(axis=0)
        gain[a] = ga


def timetrack_softjob(job):
    """
    The soft track of unit u made without the channels of a cross-validation fold, per time slot
    (timeaxis.soft_track, soft_mixture): (job, (tec, offset, weight, certainty)), the TEC absolute;
    (job, None) when it cannot be made.
    """
    u, fold = job
    T = G["tt"]
    z, n, F, fi, blk, tsec, o, _, prior, ref = timetrack_inputs(u)
    p = ta.prepare(z, n, F, fi, blk, prior)
    if p is None:
        return job, None
    z, n, F, blk, c = p
    S = ta.soft_track(z, n, F, fi, blk, tsec, o, T["softL"][u], c, fold, ref)
    if S is None:
        return job, None
    tec, off, w = ta.soft_mixture(S, tsec, o)
    return job, (tec.astype(np.float32), off.astype(np.float32), w.astype(np.float32), S["pmax"], S["amp"])


def timetrack_phase_per_tec(u):
    """
    Phase per TECU of the tracker channels of unit u: F (nF, nf) and its row per time slot.
    K (1/nu + C3/nu^3), with a tied Faraday rotation -+ kappa lambda^2 for the two
    polarisations; C3 and kappa per solution interval, kappa in steps of 2e-4 rad/m^2 per TECU
    (the TEC of the tracker is the small part around the reference TEC).
    """
    S, T = G["S"], G["tt"]
    nu, a = T["nu"], T["first"][u]
    kq = np.round(T["kap"][:, a] / 2e-4) * 2e-4
    rows, inv = np.unique(np.column_stack([T["c3"], kq]), axis=0, return_inverse=True)
    base = K_TEC * (1 / nu[None, :] + rows[:, :1] / nu[None, :] ** 3)
    if T["fr"]:
        pol = rows[:, 1:] * (C_LIGHT / nu[None, :]) ** 2
        F = np.concatenate([base - pol, base + pol], axis=1)
    else:
        F = base
    return F, np.ravel(inv)[np.minimum(np.arange(T["nslot"]) // S["solint"], len(inv) - 1)]


def timetrack_inputs(u):
    """The spectra and settings of unit u as timeaxis.track_station takes them."""
    T = G["tt"]
    F, fi = timetrack_phase_per_tec(u)
    nblk = len(T["nu"])
    blk = np.tile(np.arange(nblk), 2 if T["fr"] else 1)
    a = T["first"][u]
    prior = (T["tec"][:, a] - T["tecref"][:, a], T["off"][:, a])
    return T["z"][u], T["n"][u], F, fi, blk, T["tsec"], T["opts"], T["L"][u], prior, T["tecref"][:, a]


def timetrack_cvjob(job):
    """One fold of the cross-validation of window length L of unit u: (job, score per slot)."""
    u, L, fold, slow = job
    z, n, F, fi, blk, tsec, o, _, prior, ref = timetrack_inputs(u)
    p = ta.prepare(z, n, F, fi, blk, prior)
    if p is None:
        return job, None
    z, n, F, blk, c = p
    return job, ta.cv_fold(z, n, F, fi, blk, tsec, o, L, c, fold, slow, ref)


def timetrack_windows(todo):
    """
    The window length of every unit in `todo` by cross-validation (timeaxis.WindowSearch), with
    the fits of all units, lengths and folds side by side: {unit: (length, scores, score with
    the slow offset)}. Units without data are left out.
    """
    T = G["tt"]
    o = T["opts"]
    search = {}
    for u in todo:
        z, n, F, fi, blk, tsec, _, start, prior, _ = timetrack_inputs(u)
        p = ta.prepare(z, n, F, fi, blk, prior)
        if p is not None:
            search[u] = ta.WindowSearch(p[1], len(tsec), o, p[4], start)
    while True:
        need = {u: s.need() for u, s in search.items()}
        jobs = [(u, L, f, False) for u, Ls in need.items() for L in Ls for f in range(o.folds)]
        if not jobs:
            break
        got = dict(parallel_map(timetrack_cvjob, jobs, "timetrack windows"))
        for u, s in search.items():
            for L in need[u]:
                s.add(L, ta.cv_sum([got[(u, L, f, False)] for f in range(o.folds)]))
            s.step()
    chosen = {u: s.result() for u, s in search.items()}
    if o.slow > 0:
        jobs = [(u, L, f, True) for u, (L, sc) in chosen.items() if L in sc for f in range(o.folds)]
        got = dict(parallel_map(timetrack_cvjob, jobs, "timetrack windows"))
        chosen = {u: (L, sc, ta.cv_sum([got[(u, L, f, True)] for f in range(o.folds)]) if L in sc else None)
                  for u, (L, sc) in chosen.items()}
    return chosen


def timetrack_station(u):
    """The track of unit u from its spectra in G['tt'] (timeaxis.track_station): (u, track)."""
    T = G["tt"]
    z, n, F, fi, blk, tsec, o, start, prior, ref = timetrack_inputs(u)
    r = ta.track_station(z, n, F, fi, blk, tsec, o, start, prior, ref, T["chosen"].get(u))
    if r is not None and T.get("rmfit"):
        r["dx_rm"] = ta.slow_rm(z, n, F, fi, blk, tsec, o, r, prior=prior, ref=ref, **T["rmfit"])
    if r is not None:
        for k in ("rho", "wkey", "lohi", "line"):
            r.pop(k, None)
    return u, r


def timetrack_run(results, t_start):
    """
    The time-axis tracker (treemf.timetrack; timeaxis.py) after the solve: station spectra per
    time slot from the solutions in `results`, a track of TEC and offset per station, iterated.
    The results get one sub-solution per time slot (S['nsub'] becomes solint): the tracks, and
    the solutions of the solve for the stations that the tracker does not detect. Returns the
    diagnostics for <h5parm>.timetrack.npz (None when there is nothing to track).
    """
    c, S = G["c"], G["S"]
    info, tm, nant, nint, solint, nsub = S["info"], c["treemf"], S["nant"], S["nint"], S["solint"], S["nsub"]
    refs = [r["ref"] for r in results.values() if r["ref"] >= 0]
    if not refs:
        return None
    vals, cnt = np.unique(refs, return_counts=True)
    ref0 = int(vals[np.argmax(cnt)])
    fr = tm["fr"] == "tied"
    nslot, ntot, rep = info.nslot, nint * solint, solint // nsub
    _, unit_of = np.unique(S["group_of"], return_inverse=True)
    unit_of = np.ravel(unit_of)
    nunit = int(unit_of.max()) + 1
    members = [np.flatnonzero(unit_of == u) for u in range(nunit)]
    tsec = np.arange(ntot) * info.dt
    # the solve on the slot grid, relative to one reference
    first = {k: np.zeros((ntot, nant)) for k in ("tec", "phase", "delay", "rm", "weight")}
    c3 = np.zeros(nint)
    for i, r in results.items():
        if r["ref"] < 0:
            continue
        sl = slice(i * solint, (i + 1) * solint)
        for k in ("tec", "phase", "delay", "rm"):
            v = np.repeat(r[k], rep, axis=0)
            first[k][sl] = v - v[:, [ref0]]
        w = np.repeat(r["weight"], rep, axis=0)
        first["weight"][sl] = np.where(w[:, [ref0]] > 0, w, 0.0)
        c3[i] = r.get("c3") or 0.0
    kap, cen = np.zeros((nint, nant)), np.zeros((nint, nant))
    if fr:
        for i in range(nint):
            kap[i], cen[i] = fr_tied_terms(i, ref0)
    ok1 = first["weight"] > 0
    cur = dict(tec=first["tec"].copy(), off=first["phase"].copy(), ok=ok1.copy())
    if MODELS[tm["model"]][2] and tm["timetrack_delaywin"] > 0:
        delay = ta.smooth_series(first["delay"], ok1, tsec, 60 * tm["timetrack_delaywin"])
        if tm["timetrack_delaymodel"] == "clock" or (tm["timetrack_delaymodel"] == "auto"
                                                     and tm["delaycentre"] == "clock"):
            delay = timetrack_clock(first["delay"], ok1, tsec, delay, rep, ref0)
        # the solve's solutions with the slow delay: TEC and offset take over the phase of the
        # delay difference (a delay is close to a TEC and an offset; without this the
        # solutions of the other stations would be off by 2 pi nu times that difference)
        a_tec, a_off = ta.delay_as_tec_offset(info.nu)
        dd = np.where(ok1, first["delay"] - delay, 0.0)
        cur["tec"] += a_tec * dd
        cur["off"] += a_off * dd
    else:
        delay = first["delay"].copy()
    start = dict(tec=cur["tec"].copy(), off=cur["off"].copy())
    # weight of every station as a partner: how reliable its current solutions are (1: all)
    pw = np.ones(nant)
    cold = np.zeros(nant, bool)
    refzero = np.zeros(nant, bool)
    if tm["timetrack_partnerweight"]:
        # A station whose solutions of the solve are not continuous in time (they are fitted to
        # noise): the single solutions of the solve are no guide for it. The tracker starts it
        # from the median of its solutions over an hour (the 10-min version of noise would have
        # slopes that the windows cannot follow; the median over an hour still follows a slow
        # drift where part of the solutions is right), with offset zero, and until it is
        # detected it counts as a partner of the other stations only by how reliable it is: its
        # gain would otherwise print the noise of the baselines it shares with them into their
        # spectra, coherent across the band. The other stations are partners as they are.
        Fnu = K_TEC * (1 / info.nu + float(np.median(c3)) / info.nu ** 3)
        pw0 = ta.solution_continuity(cur["tec"], cur["off"], ok1, Fnu[::max(1, len(Fnu) // 24)])
        cold = pw0 < ta.MIN_CONTINUITY
        cold[ref0] = False
        refzero = cold.copy()
        pw = np.where(cold, pw0, 1.0)
        slowref = ta.smooth_series(cur["tec"], ok1, tsec, 3600.0)
        for d in (cur, start):
            d["tec"][:, cold] = slowref[:, cold]
            d["off"][:, cold] = 0.0
        print("time-axis tracker: continuity of the solve's solutions: "
              + " ".join(f"{info.names[a][:5]}:{pw0[a]:.2f}" for a in range(nant) if a != ref0), flush=True)
        print(f"time-axis tracker: {int(cold.sum())} stations start from their hourly median (continuity "
              f"below {ta.MIN_CONTINUITY:g})", flush=True)
    pw_start = pw.copy()
    # joint start: the stations whose solve failed are partners with the expected gain of a soft
    # track, made per cross-validation fold of the channels (timeaxis.soft_track); nothing is
    # known of them at the start
    joint = bool(tm["timetrack_joint"]) and bool(cold.any())
    # channel blocks of the tracker
    blocks, nu = S["blocks"], info.nu
    nb = tm["timetrack_nchan"]
    if nb == "auto":
        width = (nu[-1] - nu[0]) / max(len(nu) - 1, 1) * len(nu) / len(blocks)
        nb = int(2.0 / (K_TEC * width / nu.min() ** 2))
        nb = max(1, min(nb, len(blocks) // 24))
    starts = np.asarray(blocks[::nb])
    nu_t = np.add.reduceat(nu, starts) / np.diff(np.append(starts, len(nu)))
    o = ta.options(dt=info.dt, tecrange=tm["timetrack_tecrange"], tecstep=0.8 * nu.min() / K_TEC,
                   ratemax=tm["timetrack_ratemax"], slow=tm["timetrack_slow"],
                   maxwin=max(2, int(tm["timetrack_maxwindow"] / info.dt)),
                   window=tm["timetrack_window"], look=tm["timetrack_look"], ncandmax=max(16, tm["timetrack_ncand"]),
                   flagtime=60 * tm["timetrack_flagtime"])
    # the slow rotation measure of a tied Faraday rotation, fitted by the tracker (timeaxis.rm_from_hands)
    rmfit = None
    if tm["timetrack_rmfit"] and fr:
        lam2 = (C_LIGHT / nu_t) ** 2
        nrm = max(1, int(round(tm["timetrack_rmfitmax"] / 0.004)))
        rmfit = dict(pol=np.repeat([0, 1], len(nu_t)), lam2=np.tile(lam2, 2),
                     xs=np.arange(-nrm, nrm + 1) * tm["timetrack_rmfitmax"] / nrm, width=60 * float(tm["fr_slowblock"]))
        if G.get("fr_S") is not None:
            # the slow RM that the tracker starts from: a block of the solve that is far from the
            # median of the blocks of its station is taken as failed and starts from that median
            S0 = G["fr_S"] - G["fr_S"][:, [ref0]]
            med = np.median(S0, axis=0)
            mad = 1.4826 * np.median(np.abs(S0 - med), axis=0)
            out = np.abs(S0 - med) > np.maximum(0.05, 4 * mad)[None, :]
            cen = cen + np.where(out, med[None, :] - S0, 0.0)
            if out.any():
                print("time-axis tracker: slow RM of the solve replaced by the median of the station in "
                      f"{100 * out[:, np.arange(nant) != ref0].mean():.1f}% of the solution intervals ("
                      + ", ".join(f"{info.names[a][:5]} {100 * out[:, a].mean():.0f}%"
                                  for a in np.flatnonzero(out.any(axis=0))) + ")", flush=True)
    cen0 = cen.copy()
    mix, chfold = None, None
    if joint:
        cidx = -np.ones(nant, int)
        cidx[cold] = np.arange(int(cold.sum()))
        nmix = 3 * o.softkeep
        mix = dict(idx=cidx, **{k: np.zeros((o.folds, ntot, int(cold.sum()), nmix), np.float32) for k in ("tec", "off", "w")})
        pw[cold] = 1.0
        print(f"time-axis tracker: joint start of {int(cold.sum())} stations (soft tracks, {o.folds} folds of the "
              "channel blocks)", flush=True)
    print(f"time-axis tracker: {nunit - 1} stations relative to {info.names[ref0]}, {nslot} time slots "
          f"of {info.dt:.3f} s, {len(starts)} channel blocks of {nb} x {c['nchan']} channels"
          f"{' per polarisation' if fr else ''}, TEC grid +-{o.tecrange:g} in steps of {o.tecstep:.2g} "
          f"TECU, {tm['timetrack_iter']} to {max(tm['timetrack_iter'], tm['timetrack_maxiter'])} iterations", flush=True)
    data_slot = np.zeros((nunit, ntot), bool)
    used = np.zeros(nunit, bool)
    Lprev = [None] * nunit
    diag = {}
    nf = (2 if fr else 1) * len(starts)
    Fbar = K_TEC / float(np.mean(info.nu))
    change_before, nused_before, change_low, stalled = np.inf, 0, np.inf, 0
    for it in range(max(tm["timetrack_iter"], tm["timetrack_maxiter"]) + (4 if joint else 0)):
        before = (cur["tec"].copy(), cur["off"].copy())
        tecref = ta.smooth_series(cur["tec"], cur["ok"], tsec, 600.0)
        if refzero.any():
            tecref[:, refzero] = slowref[:, refzero]
        G["tt"] = dict(unit_of=unit_of, nunit=nunit, starts=starts, fr=fr, tec=cur["tec"], off=cur["off"],
                       ok=cur["ok"], delay=delay, tecref=tecref, kap=kap, cen=cen, c3=c3, pw=pw.copy(),
                       mix=mix, chfold=chfold, rmfit=rmfit)
        z = np.zeros((nunit, ntot, nf), np.complex64)
        n = np.zeros((nunit, ntot, nf), np.float32)
        for i, zi, ni in parallel_map(timetrack_spectra, list(range(nint)), "timetrack spectra",
                                      intervals=lambda job: [job]):
            z[:, i * solint:(i + 1) * solint], n[:, i * solint:(i + 1) * solint] = zi, ni
        if joint and o.foldmap is None:
            # the cross-validation folds of the joint start are the same for all stations: the
            # channel blocks that have data, in turn
            has = np.any(n > 0, axis=(0, 1)).reshape(-1, len(starts)).any(axis=0)
            o.foldmap = (np.cumsum(has) - 1) % o.folds
            chfold = o.foldmap[np.searchsorted(starts, np.arange(len(nu)), side="right") - 1]
        G["tt"].update(z=z, n=n, tsec=tsec, opts=o, nu=nu_t, L=Lprev, nslot=ntot,
                       first=[int(m[0]) for m in members])
        todo = [u for u in range(nunit) if u != unit_of[ref0] and np.any(n[u] > 0)]
        G["tt"]["chosen"] = timetrack_windows(todo) if o.window == 0 else {}
        res = dict(parallel_map(timetrack_station, todo, "timetrack"))
        certain = {}
        if joint:
            softu = [u for u in todo if cold[members[u][0]] and res[u] is not None]
            G["tt"]["softL"] = {u: res[u]["L"] for u in softu}
            got = dict(parallel_map(timetrack_softjob, [(u, f) for u in softu for f in range(o.folds)],
                                    "timetrack soft"))
            mix = dict(idx=cidx, **{k: np.zeros_like(mix[k]) for k in ("tec", "off", "w")})
            for (u, f), v in got.items():
                if v is None:
                    continue
                m = min(v[0].shape[1], nmix)
                for a in members[u]:
                    for k, arr in zip(("tec", "off", "w"), v[:3]):
                        mix[k][f, :, cidx[a], :m] = arr[:, :m]
                certain.setdefault(u, []).append(v[3:5])
        print(f"  tracker iteration {it + 1} ({time.time() - t_start:.0f} s)\n"
              "  station      window    S/N per slot  amplitude  detection  not highest peak  "
              "offset  window scores", flush=True)
        # the amplitude that a reliable station has here (1 for a perfect model)
        level = 1.0
        if cold.any():
            amps = [res[u]["cvamp"] for u in todo if res[u] is not None and not cold[members[u][0]]
                    and np.isfinite(res[u]["cvamp"]) and res[u]["cvsnr"] >= ta.MIN_CVSNR]
            if len(amps) >= 3:
                level = float(np.median(amps))
        for u in todo:
            r, a = res[u], members[u]
            name = info.names[a[0]] + (f" (+{len(a) - 1})" if len(a) > 1 else "")
            if r is None:
                used[u] = False
                continue
            Lprev[u] = r["L"]
            # used when detected: the channels left out of the track sum coherently with it.
            # (The coherent sum of the solve's own solutions over the same spectra is no
            # measure: those solutions were fitted to these channels, noise included.)
            used[u] = not np.isfinite(r["cvsnr"]) or r["cvsnr"] >= ta.MIN_CVSNR
            g = r["good"]
            is_cold = bool(cold[a[0]])
            soft = False
            if is_cold:
                amp_rel = r["cvamp"] / level
                if np.isfinite(amp_rel) and amp_rel > 1.5:
                    # an amplitude far above that of a signal: the track follows noise that it
                    # shares with the solutions of its partners
                    used[u] = False
                    amp_rel = 0.0
                # the track of a station that is not detected is still its best guess: as a
                # partner it counts by its cross-validated amplitude
                soft = not used[u] and np.isfinite(amp_rel) and amp_rel > 0
            nlost = 0
            if used[u] and r.get("lost") is not None:
                # time ranges in which the track is lost: no solution there
                nlost = int((g & r["lost"]).sum())
                g = g & ~r["lost"]
            if used[u] or soft:
                cur["tec"][np.ix_(g, a)] = tecref[np.ix_(g, a)] + r["tec"][g, None]
                cur["off"][np.ix_(g, a)] = r["off"][g, None]
                cur["ok"][:, a] = g[:, None]
            else:
                cur["tec"][:, a], cur["off"][:, a] = start["tec"][:, a], start["off"][:, a]
                cur["ok"][:, a] = ok1[:, a]
                cen[:, a] = cen0[:, a]
            dxrm = r.get("dx_rm") if used[u] else None
            if dxrm is not None:
                # the slow RM that the tracker fitted: the next iteration takes it out
                cen[:, a] += dxrm[:nint * solint].reshape(nint, solint).mean(axis=1)[:, None]
            if is_cold:
                refzero[a] = not used[u]
                pw[a] = 1.0 if used[u] or joint else (float(np.clip(amp_rel, 0.0, 1.0)) if soft else pw_start[a])
            cv = " ".join(f"{L}:{v:.3f}" for L, v in sorted(r["cv"].items()))
            note = f"lost {100 * nlost / max(len(g), 1):.0f}%  " if nlost else ""
            if dxrm is not None and np.any(dxrm != 0):
                note += f"rm {dxrm.min():+.3g}..{dxrm.max():+.3g}  "
            print(f"  {name:12s} {r['L']:4d} ({r['L'] * info.dt:5.0f} s) {r['snr1']:8.2f}      "
                  f"{r['amp']:.3f}   {r['cvsnr']:8.1f}   {100 * r['switched']:8.1f}%      "
                  f"{'slow  ' if r['slow'] else 'window'}{'' if used[u] else '   NOT USED'}  "
                  f"{'w ' + format(pw[a[0]], '.2f') + '  ' if cold[a[0]] and not joint else ''}"
                  f"{'a %.2f p %.2f  ' % tuple(np.mean(certain[u], axis=0)[::-1]) if u in certain else ''}{note}{cv}", flush=True)
            diag[info.names[a[0]]] = r
        data_slot = np.any(n > 0, axis=2)
        del z, n
        # how much the solutions of the tracked stations changed in this iteration: the rms over
        # the time slots of the change of the phase at the band centre
        ch = []
        for u in np.flatnonzero(used):
            a0 = members[u][0]
            d = -Fbar * (cur["tec"][:, a0] - before[0][:, a0]) + cur["off"][:, a0] - before[1][:, a0]
            ch.append(np.sqrt(np.mean(np.angle(np.exp(1j * d[cur["ok"][:, a0]])) ** 2)))
        change = float(np.median(ch)) if ch else 0.0
        print(f"  change of the tracks in this iteration: median {change:.3f} rad"
              + (f", largest {max(ch):.3f} rad" if ch else ""), flush=True)
        # after timetrack_iter iterations: go on only while the tracks are not settled and the
        # change still falls (at the lowest S/N it stays at a level and more rounds add nothing)
        if joint:
            # the joint start settles slowly: it goes on while it finds more stations or the change
            # of the tracks reaches a new low, and stops after two iterations without either
            nused = int(used.sum())
            if nused > nused_before or change < change_low:
                stalled = 0
            else:
                stalled += 1
            nused_before, change_low = max(nused, nused_before), min(change, change_low)
            if it + 1 >= tm["timetrack_iter"] and (change <= tm["timetrack_tol"] or stalled >= 2):
                break
            continue
        if it + 1 >= tm["timetrack_iter"] and (change <= tm["timetrack_tol"] or change > 0.85 * change_before):
            break
        change_before = change
    G["tt"] = None
    # the results on the slot grid
    tracked = np.zeros(nant, bool)
    slot_ok = np.zeros((ntot, nant), bool)
    for u in np.flatnonzero(used):
        tracked[members[u]] = True
        slot_ok[:, members[u]] = (cur["ok"][:, members[u][0]] & data_slot[u])[:, None]
    # the stations that are not tracked keep the solutions of the solve, with their weights or flagged
    wfirst = first["weight"] if tm["timetrack_undetected"] == "solve" else np.zeros((ntot, nant))
    for i, r in results.items():
        sl = slice(i * solint, (i + 1) * solint)
        old_w = np.repeat(r["weight"], rep, axis=0)
        w = np.where(tracked[None, :], slot_ok[sl], wfirst[sl])
        w[:, ref0] = np.any(old_w > 0)
        r["detected"] = np.repeat(r["detected"], rep, axis=0)
        r["tec"] = np.where(tracked[None, :], cur["tec"][sl], first["tec"][sl])
        r["phase"] = np.where(tracked[None, :], cur["off"][sl], first["phase"][sl])
        r["delay"] = np.where(tracked[None, :], delay[sl], first["delay"][sl])
        r["rm"] = np.where(tracked[None, :], kap[i][None, :] * cur["tec"][sl] + cen[i][None, :],
                           first["rm"][sl]) if fr else np.zeros((solint, nant))
        r["weight"] = w.astype(float)
        if r["ref"] >= 0:
            r["ref"] = ref0
    S["nsub"] = solint
    names = sorted(diag)
    print(f"time-axis tracker: {int(used.sum())} of {len(used) - 1} stations tracked, solutions per time "
          f"slot ({time.time() - t_start:.0f} s)", flush=True)
    return dict(ant=np.array(names), window=np.array([diag[k]["L"] for k in names]),
                window_seconds=np.array([diag[k]["L"] * info.dt for k in names]),
                snr_slot=np.array([diag[k]["snr1"] for k in names]),
                amplitude=np.array([diag[k]["amp"] for k in names]),
                detection=np.array([diag[k]["cvsnr"] for k in names]),
                slow_offset=np.array([bool(diag[k]["slow"]) for k in names]),
                used=np.array([bool(used[unit_of[info.names.index(k)]]) for k in names]),
                reference=info.names[ref0],
                **{f"scores_{k}": np.array(sorted(diag[k]["cv"].items())) for k in names},
                **{f"windows_{k}": np.column_stack([diag[k]["tcs"], diag[k]["sel"]]) for k in names})


def solve_chunk(intervals):
    """Solve a list of consecutive intervals; with propagation each starts from the previous."""
    res, prev = [], None
    solve = solve_interval if G["c"]["ndir"] == 1 else solve_interval_dd
    for i in intervals:
        r = solve(i, prev if G["c"]["treemf"]["propagate"] else None)
        res.append((i, r))
        prev = r["last"] if r["ref"] >= 0 else None
    return res


def run_intervals(intervals, t_start, label="intervals"):
    """Solve the given intervals in parallel (in chunks with propagation): {interval: result}."""
    tm = G["c"]["treemf"]
    n = len(intervals)
    if tm["propagate"]:
        nchunk = max(1, min(tm["nchunk"], n))
        edges = np.linspace(0, n, nchunk + 1).astype(int)
        jobs = [list(intervals[edges[j]:edges[j + 1]]) for j in range(nchunk) if edges[j + 1] > edges[j]]
    else:
        jobs = [[i] for i in intervals]
    results = {}
    for res in parallel_map(solve_chunk, jobs, "solve", intervals=lambda job: job):
        results.update(dict(res))
        done = len(results)
        if done % max(1, n // 10) == 0 or done == n:
            print(f"  {done}/{n} {label} done ({time.time() - t_start:.0f} s)", flush=True)
    return results


def bandpass_chunk(intervals):
    """Sums of the amplitude-template measurement over the given intervals (bandpass=measure)."""
    c = G["c"]
    tm = c["treemf"]
    acc = None
    for i in intervals:
        slots = read_interval(i, c["modelcolumns"] if c["ndir"] > 1 else c["modelcolumn"],
                              fr=tm["fr"] != "none")
        nh = next((1 if sl["d"].ndim == 2 else sl["d"].shape[0] for sl in slots if sl is not None), None)
        if nh is None:
            continue
        acc = bpmod.add_slots(bpmod.empty(G["bp_layout"], nh) if acc is None else acc, slots,
                              G["bp_layout"])
    return acc


def print_template(g, sel, head, cols="", extra=None):
    """Per used station the template level relative to the median of the stations sel, at five
    frequencies across the band."""
    info = G["S"]["info"]
    nu, names = info.nu, info.names
    ref = np.median(g[:, sel], axis=1) if len(sel) else np.ones(len(nu))
    fs = np.unique(np.linspace(0, len(nu) - 1, 5).round().astype(int))
    print(f"{head}; per station the level relative to the median station at "
          + ", ".join(f"{nu[f] / 1e6:.1f}" for f in fs) + f" MHz{cols}")
    for k in info.used:
        print(f"  {names[k]:10} " + " ".join(f"{g[f, k] / ref[f]:6.3f}" for f in fs)
              + (extra(k) if extra is not None else ""))


def template_from_file(t_start):
    """bandpass=<file>: the amplitude template g (nchan, nant) from the file, printed per station
    and written to <h5parm>.bandpass.npz."""
    c, info = G["c"], G["S"]["info"]
    tm = c["treemf"]
    g, inf = bpmod.load_template(tm["bandpass"], info.nu, info.names, tm["bandpass_intl"])
    note = ""
    if inf["missing"]:
        used_missing = [info.names[k] for k in info.used if info.names[k] in inf["missing"]]
        if used_missing:
            note += f"; not in the file (median template): {', '.join(used_missing)}"
    if inf["beyond"] > 0:
        note += f"; {100 * inf['beyond']:.0f}% of the channels beyond its frequencies (held constant)"
    if inf["kind"] == "text" and tm["bandpass_intl"] != 1.0:
        note += f"; international stations x {tm['bandpass_intl']:g}"
    print_template(g, list(info.used), f"bandpass ({time.time() - t_start:.0f} s): template from "
                   f"{tm['bandpass']}{note}")
    np.savez(c["h5parm"] + ".bandpass.npz", nu=info.nu, ant=np.array(info.names), g=g,
             source=str(tm["bandpass"]))
    return g


def measure_bandpass(t_start):
    """
    bandpass=measure: the amplitude template g (nchan, nant) from all intervals, printed per
    station and written to <h5parm>.bandpass.npz.
    """
    c, S = G["c"], G["S"]
    info, nint, nant = S["info"], S["nint"], S["nant"]
    lay = bpmod.layout(info.nu, nant)
    G["bp_layout"] = lay
    nchunk = max(1, min(c["nproc"], nint))
    edges = np.linspace(0, nint, nchunk + 1).astype(int)
    jobs = [list(range(edges[j], edges[j + 1])) for j in range(nchunk) if edges[j + 1] > edges[j]]
    if readahead_wanted():
        jobs = [[i] for i in range(nint)]  # the intervals in time order, as the read-ahead reads
    acc = None
    # in job order: the sums then do not depend on which process finishes first
    for part in parallel_map(bandpass_chunk, jobs, "bandpass", ordered=True, intervals=lambda job: job):
        if part is not None:
            acc = bpmod.merge(acc, part)
    if acc is None:
        print("bandpass: no data, no template")
        return None
    g, inf = bpmod.fit(acc, lay, info.nu)
    names = info.names
    sel = [k for k in info.used if not np.isnan(inf["x"]).all(axis=0)[k]]
    print_template(g, sel, f"bandpass ({time.time() - t_start:.0f} s): template from {nint} intervals, "
                   f"blocks of {inf['cb']} channels, {inf['nbin']} bins",
                   f", the polynomial degree and the bins measured to S/N > {bpmod.SNR_GOOD:g}",
                   lambda k: f"   deg {inf['deg'][k]:2d}  {inf['ngood'][k]:3d} / {inf['nbin']} bins")
    np.savez(c["h5parm"] + ".bandpass.npz", nu=info.nu, ant=np.array(names), g=g, x=inf["x"],
             xe=inf["xe"], bin_freq=inf["bnu"], deg=inf["deg"], ngood=inf["ngood"],
             block_chan=inf["cb"])
    return g


def block_times(t, block_of, nblock):
    """Time of each block: the mean of t over its intervals; for a block without intervals
    (intervals longer than a block) interpolated in the block index."""
    tb = np.array([t[block_of == b].mean() if np.any(block_of == b) else np.nan for b in range(nblock)])
    have = np.isfinite(tb)
    if not np.all(have) and np.any(have):
        tb[~have] = np.interp(np.flatnonzero(~have), np.flatnonzero(have), tb[have])
    return tb


def delay_track(t_start):
    """
    Delay-window centres from the data (delaycentre=track): per interval and antenna (s), the
    block track and the per-antenna statistics.
    """
    c, S = G["c"], G["S"]
    tm, nint, nant, names = c["treemf"], S["nint"], S["nant"], S["info"].names
    wide, block_of, short_of = S["wide"], S["block_of"], S["short_of"]
    stack = BlockStack(int(block_of.max()) + 1, nant, len(wide.tecs), len(wide.taus),
                       tm["delaytrack_nperm"], nshort=0 if short_of is None else int(short_of.max()) + 1,
                       threads=min(STACK_THREADS, c["nproc"]))
    # in the order of the intervals: the reference kept and the shifts of the permutation test
    # then do not depend on which process finishes first
    res = parallel_map(profile_interval, range(nint), "delay track", ordered=True, chunksize=2,
                       intervals=lambda i: [i])
    # maps relative to different reference nodes cannot be stacked: keep those of the first
    # interval's (track_ref_key)
    ref0, key0, nskip = None, None, 0
    for i, ref, maps, lp in res:
        if ref < 0:
            continue
        if ref0 is None:
            ref0, key0 = ref, track_ref_key(ref)
        if track_ref_key(ref) != key0:
            nskip += 1
            continue
        stack.add(block_of[i], maps, lp, None if short_of is None else short_of[i])
    if ref0 is None:
        return np.zeros((nint, nant)), None, None
    blk, inf = stack.track(wide.taus, tm["delaytrack_maxstep"] * 1e-9,
                           tm["delaytrack_shortblock"] / tm["delaytrack_block"], tm["delaytrack_margin"])
    centre = to_intervals(blk, block_of, nint)
    for a in np.flatnonzero(inf["short"]):
        centre[:, a] = to_intervals(inf["short_track"][:, [a]], short_of, nint)[:, 0]
    binw = abs(wide.taus[1] - wide.taus[0]) * 1e9 if len(wide.taus) > 1 else 0.0
    print(f"delay track ({time.time() - t_start:.0f} s): reference {names[ref0]}"
          f"{f' ({nskip} intervals with another reference left out)' if nskip else ''}, search "
          f"+-{tm['delaytrack_search']:g} ns (bins {binw:.3g} ns), "
          f"TEC wander {tm['delaytrack_tecwander']:g} TECU, nodes >= {tm['delaytrack_nodetime']:g} s, "
          f"{blk.shape[0]} blocks of {tm['delaytrack_block']:g} min, "
          f"max step {tm['delaytrack_maxstep']:g} ns; score vs largest of {tm['delaytrack_nperm']} "
          f"shuffled; track per block (ns)"
          + (f"; decisive short blocks of {tm['delaytrack_shortblock']:g} min (margin "
             f"{tm['delaytrack_margin']:g}): fraction, and the short-block track where it is used"
             if short_of is not None else ""))
    for a in range(nant):
        if inf["nint"][a] == 0:
            continue
        trk = " ".join(f"{1e9 * v:6.1f}" for v in blk[:, a]) if inf["used"][a] else "not used (centre 0)"
        if inf["used"][a] and short_of is not None:
            trk += f"  short {inf['decisive'][a]:.2f}"
            if inf["short"][a]:
                trk += ": " + " ".join(f"{1e9 * v:6.1f}" for v in inf["short_track"][:, a])
        print(f"  {names[a]:10} {inf['nint'][a]:5d} int  score {inf['score'][a]:9.1f} / "
              f"{inf['null'][a]:9.1f}  {trk}")
    return centre, blk, inf


def clock_track(t_start):
    """
    Delay-window centres from a clock model per station (delaycentre=clock; clockmodel.py): per
    interval and antenna (s), the model per clock block and the per-antenna statistics.

    The delay-TEC maps of the intervals (as for the delay track) are summed over blocks of
    clock_block minutes and the TEC is marginalised per block. The clock model (continuous,
    piecewise linear, rate at most clock_ratemax, knots clock_minseg apart) is fitted to the
    block profiles of the whole observation. It is used when its score beats the same fit on
    all delaytrack_nperm sets of profiles in which every block is shifted along the delay axis
    by a random amount. A station with blocks that set the delay on their own
    (delaytrack_margin) of which a fifth or more (and at least 3) lie more than 30 ns from its
    model does not behave as a clock: it gets the path through its decisive blocks instead, and
    no clock prior.
    """
    c, S = G["c"], G["S"]
    tm, nint, nant, names = c["treemf"], S["nint"], S["nant"], S["info"].names
    wide, clock_of = S["wide"], S["clock_of"]
    nblock = int(clock_of.max()) + 1
    stack = BlockStack(nblock, nant, len(wide.tecs), len(wide.taus), 0,
                       threads=min(STACK_THREADS, c["nproc"]))
    res = parallel_map(profile_interval, range(nint), "clock model", ordered=True, chunksize=2,
                       intervals=lambda i: [i])
    ref0, key0, nskip = None, None, 0
    for i, ref, maps, lp in res:
        if ref < 0:
            continue
        if ref0 is None:
            ref0, key0 = ref, track_ref_key(ref)
        if track_ref_key(ref) != key0:
            nskip += 1
            continue
        stack.add(clock_of[i], maps, lp)
    if ref0 is None:
        return np.zeros((nint, nant)), None, None
    tint = (np.arange(nint) + 0.5) * S["solint"] * S["info"].dt
    tb = block_times(tint, clock_of, nblock)
    ratemax = tm["clock_ratemax"] * 1e-9 / 3600.0
    minseg = 60.0 * tm["clock_minseg"]
    knots = clk.knot_grid(tb.min(), tb.max(), minseg)
    rng = np.random.default_rng(0)
    centre, model = np.zeros((nint, nant)), np.zeros((nblock, nant))
    info = dict(used=np.zeros(nant, bool), clock=np.zeros(nant, bool), score=np.zeros(nant),
                null=np.zeros(nant), nint=stack.count.sum(axis=0), short=np.zeros(nant, bool),
                decisive=np.zeros(nant), short_track=np.zeros((0, nant)), clock_knots=knots,
                clock_delay=np.zeros((len(knots), nant)), clock_rate=np.zeros((len(knots) - 1, nant)),
                clock_kinks=np.zeros(nant, int), clock_of=clock_of, clock_time=tb,
                clock_disagree=np.zeros(nant))
    taus = None
    prof = {}
    ants = sorted(stack.sums)
    # the shifts of the shuffled sets drawn first, in antenna order: the fits then run in threads
    # with the same shifts
    shifts = {a: [rng.integers(0, len(wide.taus), nblock) for _ in range(tm["delaytrack_nperm"])]
              for a in ants}

    def fit_one(a):
        Sb, taus = stack.profiles(a, wide.taus)
        sets = [Sb] + [np.stack([np.roll(r, k) for r, k in zip(Sb, ks)]) for ks in shifts[a]]
        return Sb, taus, clk.detect(np.stack(sets), taus, tb, ratemax, minseg, tm["clock_kinkpenalty"])

    nthread = min(STACK_THREADS, c["nproc"], max(1, len(ants)))
    if nthread > 1:
        with ThreadPoolExecutor(nthread) as pool:
            fits = dict(zip(ants, pool.map(fit_one, ants)))
    else:
        fits = {a: fit_one(a) for a in ants}
    for a in ants:
        Sb, taus, fit = fits[a]
        prof[a] = Sb.astype(np.float32)
        has = stack.count[:, a] > 0
        info["score"][a], info["null"][a] = fit["score"], fit["null"]
        if not fit["used"]:
            continue
        info["used"][a] = True
        dec = has & (peak_margin(Sb, taus) >= tm["delaytrack_margin"])
        far = dec & (np.abs(taus[np.argmax(Sb, axis=1)] - fit["model"]) > 30e-9)
        info["decisive"][a] = dec[has].mean() if np.any(has) else 0.0
        info["clock_disagree"][a] = far.sum() / max(dec.sum(), 1)
        if far.sum() >= max(3, 0.2 * dec.sum()):
            step = max(1, int(np.ceil(ratemax * 60 * tm["clock_block"] / abs(taus[1] - taus[0]))))
            path, _ = viterbi(Sb, np.where(dec[:-1] & dec[1:], len(taus), step))
            model[:, a] = taus[path]
            info["short"][a] = True
            centre[:, a] = np.interp(tint, tb, model[:, a])
            continue
        info["clock"][a] = True
        model[:, a] = fit["model"]
        info["clock_delay"][:, a], info["clock_rate"][:, a] = fit["delay"], fit["rate"]
        info["clock_kinks"][a] = fit["nkink"]
        centre[:, a] = clk.evaluate(fit, tint)
    info["clock_taus"] = np.zeros(0) if taus is None else taus
    info["clock_profiles"] = np.stack([prof.get(a, np.zeros((nblock, len(info["clock_taus"])), np.float32))
                                       for a in range(nant)])
    binw = abs(taus[1] - taus[0]) * 1e9 if taus is not None and len(taus) > 1 else 0.0
    print(f"clock model ({time.time() - t_start:.0f} s): reference {names[ref0]}"
          f"{f' ({nskip} intervals with another reference left out)' if nskip else ''}, search "
          f"+-{tm['delaytrack_search']:g} ns (bins {binw:.3g} ns), TEC wander "
          f"{tm['delaytrack_tecwander']:g} TECU, nodes >= {tm['delaytrack_nodetime']:g} s, {nblock} blocks "
          f"of {tm['clock_block']:g} min, knots {tm['clock_minseg']:g} min apart, rate at most "
          f"{tm['clock_ratemax']:g} ns/h, penalty per rate change {tm['clock_kinkpenalty']:g}; prior width "
          f"{tm['clock_sigma']:g} ns; score vs largest of {tm['delaytrack_nperm']} shuffled; delay at the "
          f"knots (ns), rate changes, largest rate (ns/h)")
    odd = []
    for a in range(nant):
        if info["nint"][a] == 0:
            continue
        if info["clock"][a]:
            d, r = 1e9 * info["clock_delay"][:, a], 3.6e12 * info["clock_rate"][:, a]
            trk = " ".join(f"{v:6.1f}" for v in d) + f"  changes {info['clock_kinks'][a]}  rate {np.abs(r).max():.1f}"
            if np.abs(d).max() > 70 or np.abs(r).max() > 0.95 * tm["clock_ratemax"]:
                odd.append(names[a])
        elif info["short"][a]:
            trk = (f"not a clock ({info['clock_disagree'][a]:.0%} of its decisive blocks off the model): "
                   "path through the decisive blocks " + " ".join(f"{1e9 * v:6.1f}" for v in model[::6, a]))
        else:
            trk = "not used (centre 0, no prior)"
        print(f"  {names[a]:10} {info['nint'][a]:5d} int  score {info['score'][a]:9.1f} / "
              f"{info['null'][a]:9.1f}  {trk}")
    if odd:
        print("clock model: beyond 70 ns of 0 or at the rate limit (check the data and the fit): "
              + ", ".join(odd))
    return centre, model, info


def clock_from_solutions(results, t_start):
    """
    The clock model of every station from the solved delays (clockmodel.fit_points), for the
    second pass of delaycentre=clock. The solve uses all baselines of a station, the block
    profiles of clock_track only those to the reference, so this model also exists for stations
    without baselines to the reference (a uv cut), and it is better for weak stations. Sets the
    delay-window centres (G['centre']) to the model and the width of the Gaussian delay prior
    around it per station (G['clock_sig']): clock_sigma and the error estimate of the model
    (half the difference of the models from the even and the odd solutions) added in
    quadrature. A station whose width would exceed half the delay bound gets no prior and keeps
    its centre. Returns the arrays for <h5parm>.delaycentre.npz, or None without solutions.
    """
    c, S = G["c"], G["S"]
    tm, nint, nant, nsub, names = c["treemf"], S["nint"], S["nant"], S["nsub"], S["info"].names
    refs = [r["ref"] for r in results.values() if r["ref"] >= 0]
    if not refs:
        return None
    vals, cnt = np.unique(refs, return_counts=True)
    ref0 = int(vals[np.argmax(cnt)])
    d, w = np.zeros((nint * nsub, nant)), np.zeros((nint * nsub, nant))
    for i, r in results.items():
        if r["ref"] != ref0:
            continue
        sl = slice(i * nsub, (i + 1) * nsub)
        dl = np.atleast_2d(r["delay"])
        d[sl], w[sl] = dl - dl[:, [ref0]], np.atleast_2d(r["weight"])
    t = (np.arange(nint * nsub) + 0.5) * S["info"].dt * S["solint"] / nsub
    tint = (np.arange(nint) + 0.5) * S["info"].dt * S["solint"]
    ratemax, minseg = tm["clock_ratemax"] * 1e-9 / 3600.0, 60.0 * tm["clock_minseg"]
    knots = clk.knot_grid(t.min(), t.max(), minseg)
    centre = np.zeros((nint, nant)) if G.get("centre") is None else G["centre"].copy()
    sig = np.full(nant, np.inf)
    out = dict(clock2_knots=knots, clock2_delay=np.zeros((len(knots), nant)), clock2_err=np.full(nant, np.nan),
               clock2_core=np.full(nant, np.nan), clock2_outside=np.full(nant, np.nan),
               clock2_sigma=sig, clock2_ref=ref0)
    lines = []
    for a in range(nant):
        if a == ref0 or not np.any(w[:, a] > 0):
            continue
        fit = clk.fit_points(d[:, a], w[:, a], t, ratemax, minseg, tm["clock_kinkpenalty"],
                             block=60.0 * tm["clock_block"], window=2 * tm["delaymax"] * 1e-9)
        if fit is None:
            continue
        err = np.inf if fit["err"] is None else fit["err"]
        total = float(np.hypot(tm["clock_sigma"] * 1e-9, err))
        out["clock2_delay"][:, a] = np.interp(knots, fit["knots"], fit["delay"])
        out["clock2_err"][a], out["clock2_core"][a], out["clock2_outside"][a] = err, fit["core"], fit["outside"]
        use = total <= 0.5 * tm["delaymax"] * 1e-9
        if use:
            centre[:, a] = clk.evaluate(fit, tint)
            sig[a] = total
        lines.append(f"  {names[a]:10} " + " ".join(f"{1e9 * v:6.1f}" for v in out["clock2_delay"][:, a])
                     + f"  changes {fit['nkink']}  core {1e9 * fit['core']:.1f} ns  outside {fit['outside']:.2f}  "
                     + (f"prior width {1e9 * total:.1f} ns" if use else "no prior (model too uncertain)"))
    if not np.any(np.isfinite(sig)):
        return None
    G["centre"], G["clock_sig"] = centre, sig
    print(f"clock model from the solved delays ({time.time() - t_start:.0f} s): reference {names[ref0]}, knots "
          f"{tm['clock_minseg']:g} min apart, rate at most {tm['clock_ratemax']:g} ns/h; delay at the knots (ns), "
          f"rate changes, width of the core of the solutions, fraction outside it, width of the delay prior "
          f"(clock_sigma {tm['clock_sigma']:g} ns and the error of the model); solving again with the prior")
    print("\n".join(lines), flush=True)
    return out


def timetrack_clock(delay, ok, tsec, slow, rep, ref0):
    """
    The delay that the tracker keeps fixed as a clock model (timetrack_delaymodel=clock): per
    station the model fitted to the delays of the solve (clockmodel.fit_points; delay and ok on
    the slot grid, each solution repeated rep times), evaluated at the slot times. A station
    whose model is too uncertain (its error estimate and clock_sigma together above half the
    delay bound) keeps the slow delay `slow` (the medians over timetrack_delaywin).

    The delay also has parts that the clock model does not follow: changes within clock_minseg,
    and on a poor model of the sky the delay that the model error gives. Where the medians are
    precise they hold those parts, so the two are combined per station:
    clock + w (median - clock), w = v / (v + s^2), with s the error of a median (from the
    scatter of the solutions about the median of their window of timetrack_delaywin) and v the
    variance of the medians about the clock model beyond s^2; w is 0 while that total variance
    is below 2 s^2 and counts in full from 4 s^2. Where the medians scatter about the model by
    about their own error (low S/N) this is the clock model; where they differ from it by
    clearly more (high S/N, or a delay that is not a clock) it is the medians.
    """
    tm = G["c"]["treemf"]
    out = slow.copy()
    idx = np.arange(0, len(tsec), max(1, rep))
    width = 60.0 * tm["timetrack_delaywin"]
    win = np.floor(tsec[idx] / max(width, 1e-9)).astype(int) if width > 0 else None
    used = []
    for a in range(delay.shape[1]):
        if a == ref0 or ok[idx, a].sum() < 6:
            continue
        fit = clk.fit_points(delay[idx, a], ok[idx, a].astype(float), tsec[idx], tm["clock_ratemax"] * 1e-9 / 3600.0,
                             60.0 * tm["clock_minseg"], tm["clock_kinkpenalty"], block=60.0 * tm["clock_block"],
                             window=2 * tm["delaymax"] * 1e-9)
        if fit is None or fit["err"] is None or \
                np.hypot(tm["clock_sigma"] * 1e-9, fit["err"]) > 0.5 * tm["delaymax"] * 1e-9:
            continue
        model = clk.evaluate(fit, tsec)
        wmed = 0.0
        if win is not None:
            s2, dev = [], []
            for j in np.unique(win):
                sel = (win == j) & ok[idx, a]
                if sel.sum() < 4:
                    continue
                d = delay[idx[sel], a]
                med = np.median(d)
                s2.append((1.2533 * 1.4826 * np.median(np.abs(d - med))) ** 2 / sel.sum())
                dev.append(med - np.median(model[idx[sel]]))
            if len(dev) >= 4:
                s2m = max(float(np.median(s2)), 1e-30)
                vtot = (1.4826 * np.median(np.abs(np.asarray(dev) - np.median(dev)))) ** 2
                v = max(vtot - s2m, 0.0)
                # only where the medians differ from the model by clearly more than their error:
                # at low S/N the two are equal up to the noise of the estimate, and a median of
                # solutions that are mostly fitted to noise is no measure of the delay
                wmed = float(np.clip((vtot / s2m - 2.0) / 2.0, 0.0, 1.0)) * v / (v + s2m)
        out[:, a] = model + wmed * (slow[:, a] - model)
        used.append((a, wmed))
    print(f"time-axis tracker: delay from the clock model of the solve's delays for {len(used)} stations; "
          "weight of the medians per station: "
          + " ".join(f"{G['S']['info'].names[a][:5]}:{w:.2f}" for a, w in used), flush=True)
    return out


def clock_split(results, times, tec, phase, delay, weight, rm, parset_text, t_start):
    """
    The terms of the solved phases (treemf.clocksplit; clocksplit.py): clock, TEC, third-order
    term, offset and rotation measure per station, written together to <h5parm>.split.h5, with
    C3(t), the errors and the phase left over in <h5parm>.split.npz. The solutions themselves do
    not change. tec, phase, delay, weight, rm: (ntime, nant) as they go to the h5parm.
    """
    c, S = G["c"], G["S"]
    info, tm, nsub = S["info"], c["treemf"], S["nsub"]
    refs = [r["ref"] for r in results.values() if r["ref"] >= 0]
    if not refs:
        return
    vals, cnt = np.unique(refs, return_counts=True)
    ref0 = int(vals[np.argmax(cnt)])
    c3 = np.zeros(len(times))
    for i, r in results.items():
        c3[i * nsub:(i + 1) * nsub] = r.get("c3") or 0.0
    # the weight of the channel blocks in the fits: the summed |w V M| of some intervals
    wch = np.zeros(len(S["nu_blk"]))
    for i in np.unique(np.linspace(0, S["nint"] - 1, 8).astype(int)):
        for nd in prepare(int(i))["prob"]["nodes"]:
            y = np.abs(nd["Y"])
            wch += y.reshape(-1, y.shape[-1]).sum(axis=0)
    out = csp.split(np.asarray(S["nu_blk"]), times, tec, phase, delay, weight, info.names, ref0, c3=c3,
                    chanweight=wch, knot=60.0 * tm["clocksplit_knot"], c3knot=60.0 * tm["clocksplit_c3knot"],
                    ratesig=tm["clocksplit_ratesig"], log=lambda x: print(x, flush=True))
    if out is None:
        print("WARNING: clock split: no station with enough solutions; no terms written")
        return
    u = info.used
    ok = np.repeat((out["used"][u] & np.isfinite(out["clock"][:, u]).all(axis=0))[None, :], len(times), axis=0)
    ok[:, np.asarray(u) == ref0] = True
    nt = len(times)
    val = dict(clock=out["clock"], tec=out["tec"], phase=np.repeat(out["offset"][None, :], nt, axis=0),
               # LoSoTo's definition: phase = -1e21 tec3rd / nu^3
               tec3rd=K_TEC * out["tec"] * out["c3"][:, None] / 1e21)
    if rm is not None:
        out["rm"] = np.where(np.isfinite(out["tec"]), rm - rm[:, [ref0]], np.nan)
        val["rotationmeasure"] = out["rm"]
        # the rotation measure per TECU, from the changes of both over the run
        lab = []
        for a in range(len(info.names)):
            g = np.isfinite(out["tec"][:, a]) & np.isfinite(out["rm"][:, a])
            if g.sum() > 50 and np.ptp(out["tec"][g, a]) > 0.1:
                lab.append(f"{info.names[a]} {np.polyfit(out['tec'][g, a], out['rm'][g, a], 1)[0]:.4f}")
        if lab:
            print("  rotation measure per TECU of the split (rad/m^2): " + ", ".join(lab))
    fn = c["h5parm"] + ".split.h5"
    write_h5parm_terms(fn, info.names, info.pos, u, [f"[{c['modelcolumn']}]"], [info.pdir], times,
                       {k: v[:, u] for k, v in val.items()}, ok.astype(float), parset_text,
                       kappa=kappa_record())
    np.savez(c["h5parm"] + ".split.npz", times=times, ant=np.array(info.names), ref=ref0, **out)
    print(f"clock split: wrote {fn} ({', '.join(k + '000' for k in val)}; {time.time() - t_start:.0f} s); the phase "
          "solutions are unchanged")


def kappa_record():
    """
    The kappa of a fr=tied solve for the table sol000/treemf_kappa of <h5parm>.terms.h5 and
    <h5parm>.split.h5 (h5out._write_kappa_table): per solution interval the factor on the spinifex
    kappa (the fitted factor of fr_kappa=auto times fr_kappafactor), and the kappa source. None
    without fr=tied.
    """
    tm = G["c"]["treemf"]
    if tm["fr"] != "tied" or G.get("fr_kfac") is None:
        return None
    src = tm["fr_kappa"] if isinstance(tm["fr_kappa"], str) else f"{tm['fr_kappa']:g}"
    return dict(time=interval_times(), factor=np.asarray(G["fr_kfac"], float) * tm["fr_kappafactor"],
                source=src, auto=tm["fr_kappaauto"])


def write_terms(c, info, times, dnames, dirs, tec, phase, delay, rm, weight, c3, parset_text):
    """
    The terms of the phase of a tied Faraday rotation solve, as solved, to <h5parm>.terms.h5:
    tec000, phase000 (offset), delay000, rotationmeasure000 and, with a third-order term,
    tec3rd000 (LoSoTo's definition, phase = -1e21 tec3rd / nu^3). tec, phase, delay, rm, weight:
    (ntime, nused, ndir); c3 (ntime) in Hz^2.
    """
    val = dict(tec=tec, phase=phase, delay=delay, rotationmeasure=rm)
    if np.any(c3 != 0):
        val["tec3rd"] = K_TEC * tec * np.asarray(c3)[:, None, None] / 1e21
    fn = c["h5parm"] + ".terms.h5"
    write_h5parm_terms(fn, info.names, info.pos, info.used, dnames, dirs, times, val, weight, parset_text,
                       kappa=kappa_record())
    circ = list(info.corr_type) in ([5, 6, 7, 8], [5, 8])
    print(f"terms of the phase: wrote {fn} ({', '.join(k + '000' for k in val)})"
          + ("; circular data: apply the h5parm itself, not this rotationmeasure000 (DP3 rotates "
             "the linear basis)" if circ else ""))


def centres_from_h5(fn):
    """Delay-window centres (nint, nant; s) from the delay000 of an h5parm, nearest solution time
    per interval (relative to the reference later, per interval)."""
    import h5py
    S = G["S"]
    info, nint, solint = S["info"], S["nint"], S["solint"]
    with h5py.File(fn, "r") as f:
        ds = f["sol000/delay000/val"]
        axes = ds.attrs["AXES"].decode().split(",")
        v = np.moveaxis(ds[()], [axes.index("time"), axes.index("ant")], [0, 1])
        v = v.reshape(v.shape[0], v.shape[1], -1)[..., 0]
        hn = [a.decode() for a in f["sol000/delay000/ant"][:]]
        ht = f["sol000/delay000/time"][:]
    tmid = info.t0 + (np.arange(nint) * solint + (solint - 1) / 2) * info.dt
    idx = np.abs(tmid[:, None] - ht[None, :]).argmin(1)
    centre = np.zeros((nint, S["nant"]))
    for j, n in enumerate(hn):
        if n in info.names:
            centre[:, info.names.index(n)] = v[idx, j]
    print(f"delay-window centres from {fn} ({len(hn)} antennas, {len(ht)} solution times)")
    return centre


def per_interval(results, key, nint, nant):
    """Per interval and antenna: the last sub-solution's value (key delay/weight) or the centre."""
    out = np.zeros((nint, nant))
    for i, r in results.items():
        out[i] = r[key][-1] if r[key].ndim == 2 else r[key]
    return out


def fr_layout(c, info):
    """h5parm layout of a joint Faraday rotation solve: fr_output, with auto diagonalphase for
    circular data and rotationmeasure for linear data."""
    circ = list(info.corr_type) in ([5, 6, 7, 8], [5, 8])
    out = c["treemf"]["fr_output"]
    if out == "auto":
        out = "diagonalphase" if circ else "rotationmeasure"
    if out == "rotationmeasure" and circ:
        print("WARNING: fr_output=rotationmeasure on circular data: DP3 applies a rotationmeasure soltab "
              "as a rotation of the linear basis, which mixes RR and LL (use diagonalphase)")
    return out


def fr_rm_stats(c, info, rv, wv):
    """|RM| per station group; rv, wv (ntime, nused, ...)."""
    u = info.used
    dutch = np.array([info.names[a][:2] in ("CS", "RS", "ST") for a in u])
    ok = wv > 0
    print(f"joint Faraday rotation fit, fr={c['treemf']['fr']}: RM (rad/m^2) per solution in "
          f"{c['h5parm']}.fr.npz")
    for lab, sel in (("Dutch", dutch), ("international", ~dutch)):
        v = np.abs(rv[:, sel][ok[:, sel]])
        if v.size:
            print(f"  |RM| {lab}: median {np.median(v):.3g}, 90th percentile {np.percentile(v, 90):.3g} rad/m^2")


def write_dd(c, S, results, kv, t_start, c3info=None, frinfo=None):
    """
    h5parm (tec+phase+delay layout with a dir axis, or with tec3 per-channel phases in the
    scalarphase layout and <h5parm>.tec3.npz) and <h5parm>.dd.npz of a DD solve. With fr as
    write_fr, with a dir axis: per-channel phase000 plus rotationmeasure000 (time, ant, dir)
    (rotationmeasure), or per-channel phases with a pol axis (diagonalphase); everything also in
    <h5parm>.fr.npz.
    """
    info, nint, nsub, nant, ndir = S["info"], S["nint"], S["nsub"], S["nant"], c["ndir"]
    tec = np.zeros((nint * nsub, nant, ndir))
    phase, delay, weight = np.zeros_like(tec), np.zeros_like(tec), np.zeros_like(tec)
    rm = np.zeros_like(tec)
    for i, r in results.items():
        sl = slice(i * nsub, (i + 1) * nsub)
        tec[sl], phase[sl], delay[sl], weight[sl] = r["tec"], r["phase"], r["delay"], r["weight"]
        rm[sl] = r["rm"]
    fr = c["treemf"]["fr"] != "none"
    layout = fr_layout(c, info) if fr else None
    times = solution_times(info.t0, info.dt, info.nslot, info.dt * S["solint"] / nsub)
    n = len(times)
    u = info.used
    tm = c["treemf"]
    shared = S["fitter_sh"] is not None
    sd, so = shared and tm["delayshare_used"], shared and tm["offsetshare_used"]
    ok = [r for r in results.values() if r["ref"] >= 0]
    refs = [info.names[r["ref"]] for r in ok]
    npass = [r["passes"] for r in ok]
    print(f"{ndir} directions ({', '.join(c['modelcolumns'])}), solutions per direction {c['nsubs']}, "
          f"shared delay {sd}, shared offset {so}; reference antenna(s): {sorted(set(refs))}; passes over the "
          f"directions: median {np.median(npass) if npass else 0:.0f}, max {max(npass) if npass else 0}"
          f" (limit {max(tm['ddpasses'], 3 if shared else 1)}); median time per interval "
          f"{np.median([r.get('seconds', 0) for r in ok]) if ok else 0:.1f} s")
    for d in range(ndir):
        w = weight[:n, u, d] > 0
        print(f"  {c['modelcolumns'][d]}: {int(w.sum())} of {w.size} station solutions solved")
    parset_text = "".join(f"{k}={v}\n" for k, v in sorted(kv.items()))
    dnames = [f"[{col}]" for col in c["modelcolumns"]]
    c3 = np.zeros(nint * nsub)
    for i, r in results.items():
        c3[i * nsub:(i + 1) * nsub] = r.get("c3") or 0.0
    c3 = c3[:n]
    if layout == "diagonalphase":
        # per-channel phases, RR = phase + RM lambda^2 and LL = phase - RM lambda^2 (correlations 0 and
        # 3, named in the basis of the data)
        nu = info.nu[None, :, None]
        tv, ov, dv, rv = tec[:n][:, u], phase[:n][:, u], delay[:n][:, u], rm[:n][:, u]
        ph = np.zeros((n, len(info.nu), len(u), ndir, 2), np.float32)
        for d in range(ndir):
            base = (-K_TEC * tv[:, None, :, d] * (1 / nu + c3[:, None, None] / nu ** 3)
                    + ov[:, None, :, d] + 2 * np.pi * dv[:, None, :, d] * nu)
            th = rv[:, None, :, d] * (C_LIGHT / nu) ** 2
            ph[..., d, 0] = np.mod(base + th + np.pi, 2 * np.pi) - np.pi
            ph[..., d, 1] = np.mod(base - th + np.pi, 2 * np.pi) - np.pi
        wt = np.broadcast_to(weight[:n][:, None, u, :, None], ph.shape).astype(np.float32)
        write_h5parm_phase(c["h5parm"], info.names, info.pos, u, dnames, S["dirs"], times, info.nu,
                           ph, wt, parset_text, pols=diagonal_pols(info.corr_type))
    elif tm["tec3"] != 0 or layout == "rotationmeasure":
        # per-channel phase: with the third-order term (DP3's tec+phase+delay layout has none),
        # and next to a rotationmeasure000 soltab (see write_fr)
        nu = info.nu
        tv, ov, dv = tec[:n][:, u], phase[:n][:, u], delay[:n][:, u]
        ph = np.zeros((n, len(nu), len(u), ndir), np.float32)
        for d in range(ndir):  # (time, freq, ant) per direction
            ph[..., d] = (-K_TEC * tv[:, None, :, d] * (1 / nu[None, :, None]
                                                        + c3[:, None, None] / nu[None, :, None] ** 3)
                          + ov[:, None, :, d] + 2 * np.pi * dv[:, None, :, d] * nu[None, :, None])
        if layout == "rotationmeasure":
            ph = np.mod(ph + np.pi, 2 * np.pi) - np.pi
        wt = np.broadcast_to(weight[:n][:, None, u, :], ph.shape)
        write_h5parm_phase(c["h5parm"], info.names, info.pos, u, dnames, S["dirs"], times, nu, ph,
                           wt, parset_text)
    if tm["tec3"] != 0 and layout != "diagonalphase":
        nu = info.nu
        tv, ov, dv = tec[:n][:, u], phase[:n][:, u], delay[:n][:, u]
        extra = {} if c3info is None else {k: np.asarray(v) for k, v in c3info.items()}
        np.savez(c["h5parm"] + ".tec3.npz", times=times, ant=np.array([info.names[a] for a in u]),
                 columns=np.array(c["modelcolumns"]), tec=tv, offset=ov, delay=dv,
                 weight=weight[:n][:, u], c3=c3 / 1e12, **extra)
        print(f"C3 used: median {np.median(c3) / 1e12:.2f}, range {c3.min() / 1e12:.2f}-"
              f"{c3.max() / 1e12:.2f} MHz^2; per-channel phases in the scalarphase layout, TEC, "
              f"offset, delay (time, ant, dir) and C3 in {c['h5parm']}.tec3.npz")
    if layout not in ("diagonalphase", "rotationmeasure") and tm["tec3"] == 0:
        write_h5parm(c["h5parm"], info.names, info.pos, u, dnames, S["dirs"], times,
                     float(info.nu.mean()), tec[:n][:, u], phase[:n][:, u], delay[:n][:, u],
                     weight[:n][:, u], parset_text)
    if layout == "rotationmeasure":
        add_rotationmeasure(c["h5parm"], info.names, u, dnames, times, float(info.nu.mean()),
                            rm[:n][:, u], weight[:n][:, u], parset_text)
    if tm["fr"] == "tied":
        write_terms(c, info, times, dnames, S["dirs"], tec[:n][:, u], phase[:n][:, u], delay[:n][:, u],
                    rm[:n][:, u], weight[:n][:, u], c3, parset_text)
    if fr:
        extra = {} if frinfo is None else {k: np.asarray(v) for k, v in frinfo.items()}
        np.savez(c["h5parm"] + ".fr.npz", times=times, ant=np.array([info.names[a] for a in u]),
                 columns=np.array(c["modelcolumns"]), tec=tec[:n][:, u], offset=phase[:n][:, u],
                 delay=delay[:n][:, u], rm=rm[:n][:, u], weight=weight[:n][:, u], c3=c3 / 1e12,
                 mode=tm["fr"], ddfree=tm["fr_ddfree"], output=layout,
                 refs=np.array([results[i]["ref"] for i in range(nint)]), **extra)
        print(f"h5parm layout {layout}")
        fr_rm_stats(c, info, rm[:n][:, u], weight[:n][:, u])
    maxp = max(npass) if npass else 1
    chg = np.full((nint, maxp), np.nan)
    s2 = np.full((nint, maxp), np.nan)
    order = np.full((nint, ndir), -1)
    sdl, sof = np.zeros((nint, nant)), np.zeros((nint, nant))
    for i, r in results.items():
        if r["ref"] < 0:
            continue
        chg[i, 1:1 + len(r["changes"])] = r["changes"]
        s2[i, :len(r["sig2"])] = r["sig2"]
        order[i, :len(r["order"])] = r["order"]
        sdl[i], sof[i] = r["shared_delay"], r["shared_offset"]
    np.savez(c["h5parm"] + ".dd.npz", ant=np.array(info.names), columns=np.array(c["modelcolumns"]),
             dirs=S["dirs"], refs=np.array([results[i]["ref"] for i in range(nint)]), order=order,
             changes=chg, sig2=s2, shared_delay=sdl, shared_offset=sof, delayshare=sd,
             offsetshare=so)
    print(f"Wrote {c['h5parm']}: {n} solution times x {len(u)} antennas x {ndir} directions. "
          f"Total time {time.time() - t_start:.1f} s")


def write_fr(c, S, results, times, tec, phase, delay, weight, rm, parset_text, frinfo):
    """
    h5parm of a joint Faraday rotation solve. fr_output 'rotationmeasure' (default for linear
    data): per-channel scalar phase000 (DP3's scalarphase layout) plus rotationmeasure000 (DP3's
    faradayrotation layout), which DP3 applies as a rotation of the linear basis. 'diagonalphase' (default for circular
    data): per-channel phase000 with a pol axis, correlation 0 = phase + RM lambda^2 and correlation
    3 = phase - RM lambda^2 (RR and LL of circular data, named in the basis of the data). All values also in
    <h5parm>.fr.npz. tec, phase, delay, weight, rm: (ntime, nant).
    """
    info, tm = S["info"], c["treemf"]
    nint, nsub = S["nint"], S["nsub"]
    u = info.used
    n = len(times)
    out = fr_layout(c, info)
    c3 = np.zeros(nint * nsub)
    for i, r in results.items():
        c3[i * nsub:(i + 1) * nsub] = r.get("c3") or 0.0
    c3 = c3[:n]
    tv, ov, dv, rv, wv = tec[:, u], phase[:, u], delay[:, u], rm[:, u], weight[:, u]
    dname = [f"[{c['modelcolumn']}]"]
    nu = info.nu[None, :, None]
    if out == "rotationmeasure":
        # per-channel scalar phases (not tec000/delay000 next to the rotation, which mergers
        # combine with a rotation less reliably), TEC, offset and delay in <h5parm>.fr.npz
        ph = (-K_TEC * tv[:, None, :] * (1 / nu + c3[:, None, None] / nu ** 3) + ov[:, None, :]
              + 2 * np.pi * dv[:, None, :] * nu)
        ph = np.mod(ph + np.pi, 2 * np.pi) - np.pi
        wt = np.repeat(wv[:, None, :], len(info.nu), axis=1)
        write_h5parm_phase(c["h5parm"], info.names, info.pos, u, dname, [info.pdir], times,
                           info.nu, ph[..., None], wt[..., None], parset_text)
        add_rotationmeasure(c["h5parm"], info.names, u, dname, times, float(info.nu.mean()),
                            rv[..., None], wv[..., None], parset_text)
    else:
        base = (-K_TEC * tv[:, None, :] * (1 / nu + c3[:, None, None] / nu ** 3) + ov[:, None, :]
                + 2 * np.pi * dv[:, None, :] * nu)
        th = rv[:, None, :] * (C_LIGHT / nu) ** 2
        ph = np.stack([base + th, base - th], axis=-1)[:, :, :, None, :]
        ph = np.mod(ph + np.pi, 2 * np.pi) - np.pi
        wt = np.broadcast_to(wv[:, None, :, None, None], ph.shape).astype(np.float32)
        write_h5parm_phase(c["h5parm"], info.names, info.pos, u, dname, [info.pdir], times, info.nu,
                           ph, wt, parset_text, pols=diagonal_pols(info.corr_type))
    if tm["fr"] == "tied":
        write_terms(c, info, times, dname, [info.pdir], tv[..., None], ov[..., None], dv[..., None],
                    rv[..., None], wv[..., None], c3, parset_text)
    extra = {} if frinfo is None else {k: np.asarray(v) for k, v in frinfo.items()}
    np.savez(c["h5parm"] + ".fr.npz", times=times, ant=np.array([info.names[a] for a in u]),
             tec=tv, offset=ov, delay=dv, rm=rv, weight=wv, c3=c3 / 1e12, mode=tm["fr"], output=out,
             refs=np.array([results[i]["ref"] for i in range(nint)]), **extra)
    print(f"h5parm layout {out}")
    fr_rm_stats(c, info, rv, wv)


def polalign_coremean(names, dl, off, wt, det):
    """
    Polalign delays dl and offsets off (ntime, nused) relative to the mean over the detected core
    stations (CS*) per solution instead of the fit's reference station: the mean delay and the
    circular mean offset are subtracted from every detected station. Undetected stations stay at 0
    (no correction). Solutions without a detected core station are left as they are.
    """
    dl, off = dl.copy(), off.copy()
    ok = (wt > 0) & det
    core = np.array([n.startswith("CS") for n in names])
    nskip = 0
    for t in range(dl.shape[0]):
        sel = ok[t] & core
        if not sel.any():
            nskip += 1
            continue
        d0 = np.mean(dl[t, sel])
        o0 = np.angle(np.mean(np.exp(1j * off[t, sel])))
        dl[t, ok[t]] -= d0
        off[t, ok[t]] = np.angle(np.exp(1j * (off[t, ok[t]] - o0)))
    if nskip:
        print(f"WARNING: treemf.polalignref=coremean: {nskip} of {dl.shape[0]} solutions without a "
              f"detected core station keep the reference station")
    return dl, off


def write_polalign(c, info, times, dl, off, wt, parset_text, results, det):
    """
    Polalign h5parm in the LoSoTo polalign layout: per-channel phases, XX = 0 and
    YY = -(2 pi tau nu + offset), the fitted X - Y gain phase with the sign that corrects Y onto X
    (named RR and LL on circular data);
    delay and offset per solution in <h5parm>.polalign.npz. dl, off, wt, det: (ntime, nused);
    det is False where a station was below the detection threshold (written as no correction).
    """
    u = info.used
    names = [info.names[a] for a in u]
    coremean = c["treemf"]["polalignref"] == "coremean"
    if coremean:
        dl, off = polalign_coremean(names, dl, off, wt, det)
    nu = info.nu[None, :, None]
    ph = np.zeros((len(times), len(info.nu), len(u), 1, 2))
    ph[..., 0, 1] = -(2 * np.pi * dl[:, None, :] * nu + off[:, None, :])
    ph = np.mod(ph + np.pi, 2 * np.pi) - np.pi
    w = np.repeat(np.repeat(wt[:, None, :, None, None], len(info.nu), axis=1), 2, axis=-1)
    write_h5parm_phase(c["h5parm"], info.names, info.pos, u, [f"[{c['modelcolumn']}]"], [info.pdir],
                       times, info.nu, ph, w.astype(np.float32), parset_text,
                       pols=diagonal_pols(info.corr_type))
    np.savez(c["h5parm"] + ".polalign.npz", times=times, ant=np.array(names), delay=dl, offset=off,
             weight=wt, detected=det,
             alpha=np.array([r.get("alpha") or np.nan for _, r in sorted(results.items())]))
    ok = (wt > 0) & det
    print("polalign per station (median over solutions): delay [ns], offset [rad]"
          + (", relative to the core mean" if coremean else ""))
    for k, nm in enumerate(names):
        if ok[:, k].any():
            print(f"  {nm:12s} {1e9 * np.median(dl[ok[:, k], k]):8.3f} {np.median(off[ok[:, k], k]):8.3f}")
        else:
            print(f"  {nm:12s} {'not detected' if (wt[:, k] > 0).any() else 'no data'}")
    if ok.any():
        print(f"|delay|: median {1e9 * np.median(np.abs(dl[ok])):.3f} ns, max "
              f"{1e9 * np.abs(dl[ok]).max():.3f} ns; |offset| median {np.median(np.abs(off[ok])):.3f} rad")


def tune_malloc():
    """
    Keep numpy's large temporaries on the heap (glibc): by default every array above 128 kB is
    mapped from and returned to the system, and the solver makes several of a few MB in every
    station update, so that a fifth of the run time went into page faults. Set before the worker
    processes are forked; without glibc nothing changes.
    """
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(-3, 32 << 20)  # M_MMAP_THRESHOLD (its maximum, 32 MB)
        libc.mallopt(-1, 256 << 20)  # M_TRIM_THRESHOLD
        libc.mallopt(-2, 64 << 20)  # M_TOP_PAD
    except (OSError, AttributeError):
        pass


def main(argv=None):
    t_start = time.time()
    tune_malloc()
    kv = ps.read_args(sys.argv[1:] if argv is None else argv)
    print("DP3_Python_treeMF\nParameters:\n" + "\n".join(f"  {k}={v}" for k, v in sorted(kv.items())))
    c = configure(kv)
    S = setup(c)
    info = S["info"]
    G.update(c=c, S=S)
    tm = c["treemf"]
    if tm["kind"] == "rm" and tm["rmprior"] == "rmextract":
        G["rmx"] = load_rmextract(c, info)
    if tm["kind"] in ("rm", "polalign") and tm["pdiffamp"] == "snr":
        t_snr = time.time()
        G["snrtab"] = SnrTable(info, c["datacolumn"], c["weightcolumn"],
                               source="xxyy" if tm["kind"] == "polalign" else tm["pdiffsource"],
                               nproc=c["nproc"])
        print(f"pdiffamp snr: S/N table in {time.time() - t_snr:.1f} s")
    print(f"MS {c['ms']}: {len(info.names)} antennas ({len(info.used)} used), {len(info.nu)} channels "
          f"{info.nu[0] / 1e6:.3f}-{info.nu[-1] / 1e6:.3f} MHz in {len(S['blocks'])} blocks, "
          f"{info.nslot} time slots of {info.dt:.3f} s")
    print(f"solint {S['solint']} slots, {S['nsub']} sub-solutions, {S['nint']} intervals; "
          f"averaging factors (factor: antennas) "
          f"{ {int(k): int(n) for k, n in zip(*np.unique(S['factors'], return_counts=True))} }; "
          + (f"model {tm['model']} on RR conj(LL) ({tm['pdiffamp']} amplitude), RM bound {tm['rmmax']} "
             f"rad/m^2, RM grid step {S['fitter'].tecs[1] - S['fitter'].tecs[0]:.4g} rad/m^2, RM prior "
             f"{tm['rmprior']}, offset prior {tm['offsetsigma']}, "
             if tm["kind"] == "rm" else
             f"model {tm['model']} on XX conj(YY) ({tm['pdiffamp']} amplitude), delay bound "
             f"{tm['delaymax']} ns, offset prior {tm['offsetsigma']}, tiecore {tm['tiecore']}, "
             f"reference {tm['polalignref']}, "
             if tm["kind"] == "polalign" else
             f"model {tm['model']}, delay bound {tm['delaymax']} ns, TEC bound {tm['tecmax']} TECU, "
             f"TEC grid step {S['fitter'].tecs[1] - S['fitter'].tecs[0] if len(S['fitter'].tecs) > 1 else 0:.4g} "
             f"TECU, delay grid step {1e9 / (S['fitter'].nfft * S['fitter'].dnu):.4g} ns (nfft "
             f"{S['fitter'].nfft}), TEC prior {tm['tecprior']}"
             f"{' (s100 %.3g TECU)' % tm['tecsig100'] if tm['tecprior'] == 'geometric' else ''}, "
             + (f"third-order term C3 {tm['tec3']}{'' if tm['tec3'] == 'auto' else ' MHz^2'}, "
                if tm["tec3"] != 0 else ""))
          + f"propagate {tm['propagate']}"
          + (f"; joint Faraday rotation fit fr={tm['fr']} on RR and LL (RM bound {tm['fr_rmmax']:g}, grid "
             f"step {S['fitter'].rmstep:.4g} rad/m^2"
             + (f"; kappa {tm['fr_kappa']}, slow RM per {tm['fr_slowblock']:g} min, at most {tm['fr_npass']} "
                f"tied passes (fr_tol {tm['fr_tol']:g} rad{', warm start' if tm['fr_warmstart'] and c['ndir'] == 1 else ''}"
                + (f", slow-RM prior {tm['fr_slowsigma']:g} rad/m^2" if tm["fr_slowsigma"] is not None else "")
                + "), "
                f"term 2 {tm['fr_term2']}" if tm["fr"] == "tied" else "") + ")"
             if tm["fr"] != "none" else ""))
    nint, nsub, nant = S["nint"], S["nsub"], S["nant"]
    # compiled before the worker processes are forked, so that they inherit it
    t_nb = time.time()
    print("refinement: " + (f"compiled (numba, {time.time() - t_nb:.1f} s)" if refine_compiled() else
                            "numpy (numba not available or TREEMF_NUMBA=0)"), flush=True)
    t_nb = time.time()
    print("sums over the visibilities: " + (f"compiled (numba, {time.time() - t_nb:.1f} s)" if bulk_kernels()
                                            else "numpy (numba not available or TREEMF_NUMBA=0)"), flush=True)
    if tm["bandpass"] == "measure":
        G["bp"] = measure_bandpass(t_start)
    elif tm["bandpass"] != "none":
        G["bp"] = template_from_file(t_start)
    trk_blk, trk_info = None, None
    if tm["kind"] != "rm" and tm["delaycentre"] == "track":
        G["centre"], trk_blk, trk_info = delay_track(t_start)
    elif tm["kind"] != "rm" and tm["delaycentre"] == "clock":
        G["centre"], trk_blk, trk_info = clock_track(t_start)
    elif tm["kind"] != "rm" and tm["delaycentre"] != "zero":
        G["centre"] = centres_from_h5(tm["delaycentre"])
    c3info = None
    if tm["tec3"] == "auto":
        G["c3"], c3info = c3_track(t_start)
    frinfo = None
    if tm["fr"] != "none":
        frinfo = fr_inputs(t_start)
        results = fr_run(t_start, frinfo)
    else:
        results = run_intervals(list(range(nint)), t_start)
    piles, visited = [], {}
    if c["ndir"] > 1:
        write_dd(c, S, results, kv, t_start, c3info, frinfo)
        return
    if tm["kind"] != "rm":
        bound = tm["delaymax"] * 1e-9
        # stations whose delay track was rejected (window centred at 0): the fallback rounds
        rej = [] if trk_info is None else \
            [a for a in range(nant) if trk_info["nint"][a] > 0 and not trk_info["used"][a]]
        nround = max(tm["delayadapt"], tm["delaytrack_fallback"] if rej else 0)
        for rnd in range(nround + 1):
            dly, wgt, cen = (per_interval(results, k, nint, nant) for k in ("delay", "weight", "centre"))
            shift, found = check_bound(dly, wgt, cen, bound, S["block_of"], tm["delayadapt_frac"])
            if found:
                print(f"delay bound check{'' if rnd == nround else f' (round {rnd + 1})'}: "
                      "pile-ups at the window edge (station block side fraction): "
                      + ", ".join(f"{info.names[a]} {b} {'+' if sd > 0 else '-'} {f:.0%}"
                                  for b, a, sd, f in found))
            if not found or rnd == nround:
                break
            fallback = rnd >= tm["delayadapt"]
            if fallback:
                shift, found = check_bound(dly, wgt, cen, bound, S["block_of"], tm["delayadapt_frac"],
                                           ants=rej, minpile=5)
                if not found:
                    break
            base = np.zeros((nint, nant)) if G.get("centre") is None else G["centre"]
            # never back to a centre a station had in that block (no oscillation)
            for b, a, sd, f in found:
                rows = S["block_of"] == b
                key = (b, a)
                visited.setdefault(key, {round(1e10 * base[rows, a].mean())})
                new = round(1e10 * (base[rows, a] + shift[rows, a]).mean())
                if new in visited[key]:
                    shift[rows, a] = 0.0
                visited[key].add(new)
            if not np.any(shift):
                break
            piles.append(found)
            G["centre"] = base + shift
            redo = list(range(nint)) if tm["propagate"] else \
                [int(i) for i in np.flatnonzero(np.any(shift != 0, axis=1))]
            what = ("the windows of " + ", ".join(sorted({info.names[a] for _, a, _, _ in found}))
                    + " (no delay track)") if fallback else "those windows"
            print(f"  moving {what} by {tm['delaymax'] / 2:g} ns and solving {len(redo)} intervals again")
            results.update(run_intervals(redo, t_start, f"intervals (round {rnd + 1})"))
    clk2 = None
    if tm["kind"] != "rm" and tm["delaycentre"] == "clock" and tm["clock_sigma"] > 0:
        clk2 = clock_from_solutions(results, t_start)
        if clk2 is not None:
            results = fr_run(t_start, frinfo) if tm["fr"] != "none" else \
                run_intervals(list(range(nint)), t_start, "intervals (clock prior)")
    if tm["timetrack"]:
        ttinfo = timetrack_run(results, t_start)
        nsub = S["nsub"]
        if ttinfo is not None:
            np.savez(c["h5parm"] + ".timetrack.npz", **ttinfo)
    tec = np.zeros((nint * nsub, nant))
    phase, delay, weight = np.zeros_like(tec), np.zeros_like(tec), np.zeros_like(tec)
    for i, r in results.items():
        sl = slice(i * nsub, (i + 1) * nsub)
        tec[sl], phase[sl], delay[sl], weight[sl] = r["tec"], r["phase"], r["delay"], r["weight"]
    times = solution_times(info.t0, info.dt, info.nslot, info.dt * S["solint"] / nsub)
    n = len(times)
    u = info.used
    refs = [info.names[r["ref"]] for r in results.values() if r["ref"] >= 0]
    print(f"reference antenna(s): {sorted(set(refs))}; median sweeps "
          f"{np.median([r['sweeps'] for r in results.values()]):.0f}; median time per interval "
          f"{np.median([r.get('seconds', 0) for r in results.values()]):.1f} s; "
          f"{sum(r['sparse'] for r in results.values())} station solutions not solved (data in "
          f"fewer channel blocks than free parameters); "
          f"{sum(r.get('isolated', 0) for r in results.values())} not solved (no baselines with "
          f"data that link them to the reference)"
          + search_summary([r.get("searched") for r in results.values()])
          + (f"; {sum(r.get('undetected', 0) for r in results.values())} station solutions not "
             f"detected (coherent S/N below {S['minsnr'] if tm['minsnr'] == 'auto' else tm['minsnr']:.2f}; "
             f"set to no correction)" if tm["kind"] in ("rm", "polalign") else ""))
    parset_text = "".join(f"{k}={v}\n" for k, v in sorted(kv.items()))
    rm = None
    if tm["fr"] != "none":
        rm = np.zeros((nint * nsub, nant))
        for i, r in results.items():
            rm[i * nsub:(i + 1) * nsub] = r["rm"]
    if tm["clocksplit"]:
        clock_split(results, times, tec[:n], phase[:n], delay[:n], weight[:n], None if rm is None else rm[:n],
                    parset_text, t_start)
    if tm["fr"] != "none":
        write_fr(c, S, results, times, tec[:n], phase[:n], delay[:n], weight[:n], rm[:n],
                 parset_text, frinfo)
    elif tm["kind"] == "rm":
        # RR - LL phase per channel: 2 RM lambda^2 + offset
        rmv, off = tec[:n][:, u], phase[:n][:, u]
        ph = 2 * C_LIGHT ** 2 * rmv[:, None, :] / info.nu[None, :, None] ** 2 + off[:, None, :]
        wt = np.repeat(weight[:n][:, None, u], len(info.nu), axis=1)
        write_h5parm_phasediff(c["h5parm"], info.names, info.pos, u, [f"[{c['modelcolumn']}]"],
                               [info.pdir], times, info.nu, ph[..., None], wt[..., None], parset_text)
        np.savez(c["h5parm"] + ".rm.npz", times=times, ant=np.array([info.names[a] for a in u]),
                 rm=rmv, offset=off, weight=weight[:n][:, u],
                 alpha=np.array([r.get("alpha") or np.nan for _, r in sorted(results.items())]))
        dutch = np.array([info.names[a][:2] in ("CS", "RS", "ST") for a in u])
        ok = weight[:n][:, u] > 0
        for lab, sel in (("Dutch", dutch), ("international", ~dutch)):
            v = np.abs(rmv[:, sel][ok[:, sel]])
            if v.size:
                print(f"|RM| {lab}: median {np.median(v):.3g}, 90th percentile {np.percentile(v, 90):.3g} rad/m^2")
    elif tm["kind"] == "polalign":
        det = np.zeros((nint * nsub, nant), bool)
        for i, r in results.items():
            det[i * nsub:(i + 1) * nsub] = r["detected"]
        write_polalign(c, info, times, delay[:n][:, u], phase[:n][:, u], weight[:n][:, u],
                       parset_text, results, det[:n][:, u])
    elif tm["tec3"] != 0:
        # per-channel phase with the third-order term (DP3's tec+phase+delay layout has none)
        c3 = np.zeros(nint * nsub)
        for i, r in results.items():
            c3[i * nsub:(i + 1) * nsub] = r.get("c3") or 0.0
        c3 = c3[:n]
        tv, ov, dv = tec[:n][:, u], phase[:n][:, u], delay[:n][:, u]
        nu = info.nu[None, :, None]
        ph = (-K_TEC * tv[:, None, :] * (1 / nu + c3[:, None, None] / nu ** 3) + ov[:, None, :]
              + 2 * np.pi * dv[:, None, :] * nu)
        wt = np.repeat(weight[:n][:, None, u], len(info.nu), axis=1)
        write_h5parm_phase(c["h5parm"], info.names, info.pos, u, [f"[{c['modelcolumn']}]"],
                           [info.pdir], times, info.nu, ph[..., None], wt[..., None], parset_text)
        extra = {} if c3info is None else {k: np.asarray(v) for k, v in c3info.items()}
        np.savez(c["h5parm"] + ".tec3.npz", times=times, ant=np.array([info.names[a] for a in u]),
                 tec=tv, offset=ov, delay=dv, weight=weight[:n][:, u], c3=c3 / 1e12, **extra)
        print(f"C3 used: median {np.median(c3) / 1e12:.2f}, range {c3.min() / 1e12:.2f}-"
              f"{c3.max() / 1e12:.2f} MHz^2; per-channel phases in the scalarphase layout, TEC, "
              f"offset, delay and C3 in {c['h5parm']}.tec3.npz")
    else:
        write_h5parm(c["h5parm"], info.names, info.pos, u, [f"[{c['modelcolumn']}]"], [info.pdir], times,
                     float(info.nu.mean()), tec[:n, u, None], phase[:n, u, None], delay[:n, u, None],
                     weight[:n, u, None], parset_text)
    if tm["kind"] != "rm" and (tm["delaycentre"] != "zero" or tm["delayadapt"] > 0):
        np.savez(c["h5parm"] + ".delaycentre.npz", ant=np.array(info.names),
                 centre=per_interval(results, "centre", nint, nant),
                 refs=np.array([results[i]["ref"] for i in range(nint)]), block_of=S["block_of"],
                 track=np.zeros(0) if trk_blk is None else trk_blk,
                 track_used=np.zeros(0) if trk_info is None else trk_info["used"],
                 track_score=np.zeros(0) if trk_info is None else trk_info["score"],
                 track_null=np.zeros(0) if trk_info is None else trk_info["null"],
                 track_short=np.zeros(0) if trk_info is None else trk_info["short_track"],
                 track_short_used=np.zeros(0) if trk_info is None else trk_info["short"],
                 short_of=np.zeros(0) if S["short_of"] is None else S["short_of"],
                 **({} if clk2 is None else clk2),
                 **({k: trk_info[k] for k in ("clock", "clock_knots", "clock_delay", "clock_rate", "clock_kinks",
                                              "clock_of", "clock_time", "clock_disagree", "clock_taus", "clock_profiles")}
                    if trk_info is not None and "clock" in trk_info else {}),
                 piles=np.array([(r, b, a, sd, f) for r, fl in enumerate(piles) for b, a, sd, f in fl]))
    print(f"Wrote {c['h5parm']}: {n} solution times x {len(u)} antennas. "
          f"Total time {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
