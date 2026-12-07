# Following a run from another machine

facetselfcal writes its HTML report to `html_overview/` in the run directory and refreshes it during
the run (after new images, solution plots and every self-calibration cycle). The *Live* row of the
run summary is rewritten every 15 seconds with the CPU, RAM and disk use. How you can look at the
report while the run is going depends on where the run directory is.

## Run directory on a shared filesystem

When the run directory is on a filesystem that the login node also sees (a typical `/project` or
`/scratch` on a cluster), nothing extra is needed: open `html_overview/index.html` from there. To
view it on your own computer, serve the run directory on the login node and forward the port:

```bash
# on the login node, in the run directory
python -m http.server 8000 --bind 127.0.0.1
# on your own computer
ssh -L 8000:127.0.0.1:8000 username@login-node
```

and open `http://127.0.0.1:8000/html_overview/index.html`.

## Run directory on node-local disk: `--html-mirror`

When the run directory is on a disk that only the compute node sees (`$TMPDIR` in a Slurm job, for
example), give facetselfcal a directory on shared storage:

```bash
facetselfcal --html-mirror /project/me/reports/myrun your.ms
```

At every report refresh facetselfcal copies the report and the plots it shows into that directory,
and the live resource page is written there at every sample as well. Open
`/project/me/reports/myrun/html_overview/index.html` from the login node (or serve that directory
as above).

- The mirror keeps the layout of the run directory (`html_overview/`, `plots/`, `logs/`, ...), so
  all links of the report work in it.
- Only changed files are copied. The first copy holds the plots made so far; later refreshes copy
  only new plots and the regenerated pages.
- FITS images, h5parms and measurement sets are not copied; their links do not work in the mirror.
  Files larger than 200 MB (a very long log, say) are left out too.
- The phase calibrator self-calibration runs of `--meerkatcal` and `--vlacal` are mirrored to
  `<mirror>/phasecal_selfcal/<field>/`, so the links from the main report to them work.
- A failed copy (a full or unavailable filesystem) is logged and does not stop the run; the next
  refresh tries again.

### One mirror directory per run

Each run needs its own mirror directory. Two runs writing to the same directory would overwrite each
other's pages, and each refresh removes the pages that its own report does not have. Use a directory
per run, for example `/project/me/reports/<run name>`, not a common directory such as your home
directory.

facetselfcal checks this at startup, before any processing:
- The directory is created, with its parent directories, if it does not exist.
- facetselfcal writes a marker file, `.facetselfcal_mirror.json`, into the mirror. It holds the run
  ID, the run directory, the host and the time.
- The directory is accepted when it is new or empty, or when its marker names the same run.
- It is refused, and facetselfcal stops with a message, in these cases:
  - it holds the report of another run (the message gives that run's directory and host);
  - it is not empty and has no marker, for example `--html-mirror /home/me`;
  - it is the run directory itself, or lies inside the run's `html_overview/`;
  - it is not writable.

To use a mirror directory for a new run, remove it first, or give the new run another directory.

**Restarts.** The run ID is made at the first start and kept in `misc/run_id` in the run
directory. A restart with `--start N` and the same `--html-mirror` is recognised as the same run,
also when it runs on another host or from a different path. For example, a new Slurm job can copy
the run directory to its own `$TMPDIR`. A run started again from scratch in the same run directory
on the same host is accepted as well. Do not put a job ID such as `$SLURM_JOB_ID` in the mirror
path if you plan to restart: a restart in a new job would then write a second, separate report.

**Copying a run directory to start a different run from it:** remove `misc/run_id` in the copy.
Otherwise both runs have the same run ID and are not told apart.

The phase calibrator runs of `--meerkatcal` and `--vlacal` each have their own run directory and
claim their own subdirectory of the mirror, `<mirror>/phasecal_selfcal/<field>/`. When the pipeline
starts such a run again from scratch, it removes that subdirectory first.

## Without `--html-mirror`: looking inside a running Slurm job

Slurm can start a command inside a job that is already running, on the same node and with access to
its local disk:

```bash
srun --jobid=<JOBID> --overlap --pty bash
```

From that shell you can copy the report to shared storage, e.g.
`rsync -a html_overview plots /project/me/reports/myrun/`. Many clusters also allow ssh to a node
while you have a job on it; then `--serve-html` on the compute node and

```bash
ssh -J username@login-node -L 8000:127.0.0.1:8000 username@<compute-node>
```

show the live report at `http://127.0.0.1:8000/html_overview/index.html`. Whether `--overlap` and
ssh to compute nodes are allowed depends on the cluster.

The report viewer of `--serve-html` only listens on `127.0.0.1` of the machine that runs
facetselfcal, on purpose: listening on a network interface would let other users of the cluster
read the data.
