# Run control: stopping, restarting and changing settings during a run

A facetselfcal run goes through self-calibration cycles 0, 1, ..., `--stop` − 1. This page
describes how to change the number of cycles or other settings while a run is going, and how to
restart a run at a later cycle with `--start`.

## Changing the number of cycles during a run: `misc/stop`

Write the number of cycles you want to the file `misc/stop` in the run directory:

```bash
echo 14 > misc/stop     # the same as --stop 14: the last cycle is 13
: > misc/stop           # an empty file: stop after the cycle that is running now
```

facetselfcal reads the file at the end of every cycle:
- **A number N** means the same as `--stop N`. It can lower or raise the number of cycles.
  Writing 14 during cycle 5 gives the same result as stopping the run after cycle 5 and restarting
  it with `--start 6 --stop 14`, but nothing is restarted and no work is lost.
- **An empty file** stops the run after the current cycle.
- **A number for a cycle that has already finished** (N − 1 at or below the current cycle) also
  stops the run after the current cycle.
- `stop = 14` is accepted too. Lines starting with `#` are ignored.

After reading it, facetselfcal renames the file to `misc/stop.cycleNNN.done`, where NNN is the cycle
at whose end it was applied. A file it cannot read (for example `fourteen`, or two numbers) is
renamed to `misc/stop.cycleNNN.rejected`, a WARNING is logged, and the run continues unchanged.

When the run directory is on a disk you cannot reach, for example node-local disk with
`--html-mirror`, write the file to `misc/stop` in the mirror directory instead. facetselfcal only
reads it there when the mirror belongs to this run (see
[html_report_remote.md](html_report_remote.md)). If there is a request in both places, the newest
one is used and both are renamed. A handled request from the mirror directory is also kept in the
run directory, as `misc/stop.cycleNNN.mirror.done` (or `.rejected`).

What happens next:
- The change is logged and written to `full_config.txt`, and the HTML report shows the new
  number of cycles.
- When the run stops early this way, the steps after self-calibration run as usual
  (`--remove-outside-center`, `--createresidualdatacolumn`, archiving). With
  `--makeimage-fullpol`, a final full-polarisation image is made with the last solutions applied.
  The HTML report shows the status "Stopped on request".
- The number of cycles set with `misc/stop` is not changed again by the automatic extra cycles
  for high-dynamic-range MeerKAT data (`--auto`).
- A request that is already in `misc/stop` when a run starts is applied at the end of its first
  cycle. facetselfcal warns about it at startup; delete the file if you no longer want it.

## Changing settings during a run: `misc/update_settings`

Write the settings to change to `misc/update_settings` in the run directory, as `key = value`
lines in the same format as the config file:

```bash
cat > misc/update_settings <<'EOF'
robust = -1.0
soltype_list = ['scalarphase', 'scalarcomplexgain']
EOF
```

facetselfcal reads the file at the end of every cycle and checks the settings as at a start:
- every key must be a facetselfcal option (the name as in `full_config.txt`), and every value
  must fit the option (a number, `True`/`False`, a list, or text in quotes);
- the new settings, together with all other settings of the run, must pass the checks that
  facetselfcal does when a run starts.

When the update is valid, the run continues with the next cycle **in a new process**, with the new
settings. facetselfcal does this itself: the `facetselfcal` command (or `facetselfcal.py`) is a
small parent process that starts the next process in the same job and run directory, so you do not
restart anything. The new process sets up every value that depends on the settings, as a restart
with `--start` does, and takes a short time to start. In detail:
- The settings of the config file in use and the update are written to
  `misc/config_cycleNNN.txt` (NNN is the cycle that just finished). The new process uses it with
  `--configpath`, so the changes also apply to every later cycle.
- `misc/restart_command.txt` names this config file, so a later restart by hand continues with
  the changed settings.
- The request is renamed to `misc/update_settings.cycleNNN.done`, and the change is logged.

When the update is not valid, nothing is changed: the file is renamed to
`misc/update_settings.cycleNNN.rejected`, a WARNING in the log gives the reason, and the run
continues with its settings.

Some settings cannot be changed during a run, because they act only on the first start (data
selection, averaging, splitting, phase-up, the flagging and the copy of the data at the first
start) or because later cycles depend on them (`imagename`, the run mode `--DDE`, `--bandpass`,
`--meerkatcal`, `--vlacal`, the Dysco storage of the data). `start` and `stop` cannot be set
here either: use `misc/stop` for the number of cycles. To change one of these settings, start a
new run.

Further points:
- As for `misc/stop`, the file can also be written to `misc/update_settings` in the
  `--html-mirror` directory. When there are several requests, they are applied together, the
  newest last.
- An update that arrives at the end of the last cycle is not applied. The file is left in place
  and applied at the end of the first cycle of a restart; facetselfcal warns about it at startup.
  To use the settings from the start of a restart, put them in the restart command or the config
  file instead.
- The config file you started with is not changed. After an update the run uses
  `misc/config_cycleNNN.txt`: change that file (or the command in `misc/restart_command.txt`)
  for a later restart, not the original config file.
- The new process needs the `facetselfcal` command or `facetselfcal.py`. When facetselfcal is run
  in another way (for example by calling `facetselfcal.main.main` from Python), an update is
  rejected.

### The parent process

The `facetselfcal` command and `facetselfcal.py` start a small parent process, which runs
facetselfcal itself as a child process; process lists therefore show two Python processes. The
parent does no processing. It ends with the exit code of the child, and starts a new child only
when a valid settings update asks for it.
- `SIGTERM` and `SIGHUP` (for example from `kill` or when a cluster job is cancelled) are passed
  on to the child, and no new child is started afterwards. `SIGUSR1` and `SIGUSR2` are passed on as
  well.
- Ctrl-C reaches the child directly from the terminal.
- A child that is killed by a signal N makes the parent end with exit code 128 + N.

## Restarting a run: `--start`

`--start N` continues an existing run with cycle N, in the same run directory. The preparation
steps (copying, splitting and averaging the data, the fixes and flagging of the first start) are
skipped. The settings come from the command line and the config file, as for a first start; the
config file overrides the command line.

**`--stop` on a restart.** Without `--stop` (on the command line or in the config file),
facetselfcal uses the number of cycles of the earlier run, including changes made with
`misc/stop` or by the automatic MeerKAT high-dynamic-range settings. It is stored in
`misc/restart_state.json` and the log says when it is used. A `--stop` that you give always wins.

**`misc/restart_command.txt`.** After every cycle, facetselfcal writes the command that continues
the run with the next cycle: the original command line with `--start` set to the next cycle and
`--stop` set to the current number of cycles. facetselfcal never reads this file. Run the command
as it is, change it, or use your own. The file also notes:
- the run directory, where the command must be run;
- when the config file sets `start` or `stop`, which then overrides the values in the command;
- when the run has done all its cycles, in which case `--stop` must be raised to run more.

A run that was copied to another place (for example to the local disk of a new cluster job) can be
restarted there in the same way.

**A new run in the same directory.** At its start, a run removes what an earlier run in the
directory left for the cycles it does again (`--start` and later). This covers images, masks, plots,
solutions and the summaries the report reads, and the handled `misc/stop` and
`misc/update_settings` records of those cycles. A run from cycle 0 removes `misc/restart_command.txt`
as well, and also the records that describe a whole run: the WR-NNLS-CLEAN state, the extract
records and the solution-settings analysis. A restart from a later cycle writes
`misc/restart_command.txt` for its start cycle at once. The Measurement Sets of the earlier run stay.

## Files

| File | Written by | Purpose |
| --- | --- | --- |
| `misc/stop` | you | Change the number of cycles at the end of the current cycle. |
| `misc/update_settings` | you | Change settings from the next cycle on. |
| `misc/stop.cycleNNN.done`, `.rejected` | facetselfcal | A handled request, kept as a record. |
| `misc/update_settings.cycleNNN.done`, `.rejected` | facetselfcal | A handled request, kept as a record. |
| `misc/<request>.cycleNNN.mirror.done`, `.rejected` | facetselfcal | In the run directory: the record of a request from the mirror directory. |
| `misc/config_cycleNNN.txt` | facetselfcal | The config file with the settings of an update, used from the next cycle on. |
| `misc/restart_next.json` | facetselfcal | Briefly, while the run continues in a new process: the options of that process. |
| `misc/restart_state.json` | facetselfcal | The number of cycles for a restart without `--stop`. |
| `misc/restart_command.txt` | facetselfcal | The command that continues the run (a suggestion only). |

## In the HTML report

The *Run control* row of the run summary on the Overview page shows:
- while the run is going, how to use `misc/stop` and `misc/update_settings`;
- the stop requests and settings updates that were handled, with the cycle;
- the restart command, under "Restart command".
