# Disk space of a run: compressed images and solutions

WSClean writes two image files per output channel and cycle: `<name>-NNNN-image.fits` and
`<name>-NNNN-image-pb.fits`. With WR-NNLS it also writes `<name>_coresub-NNNN-image*.fits`. Their
total size grows with the image size, the number of output channels, the number of cycles and the
number of Measurement Set groups. With large images and many channels they can take up a large
part of the run directory. In other runs, the Measurement Sets, the solution files or the
direction-dependent PSFs take more space.

To save space, facetselfcal compresses these images with FITS tile compression after every
cycle. This is the compression of the FITS standard, the same one `fpack` uses. The files stay
FITS files.

| Images | Compression | Error |
| --- | --- | --- |
| Channel images: `-NNNN-image.fits`, `-NNNN-image-pb.fits`, the same per polarisation, and `_coresub` | RICE, values quantised at q=4 with subtractive dithering | within half a quantisation step; see below |
| MFS beam images: `-MFS-beam-N.fits` | GZIP_2 with byte shuffling | none (lossless) |

How much smaller the files get depends on the image:
- **Channel images:** the noise-like pixels need a fixed number of bits each, set by q and by how
  many pixels the restoring beam covers (see [How the quantisation works](#how-the-quantisation-works)).
  NaN pixels and pixels that are exactly zero take almost no space, so images that are largely
  blanked compress more.
- **Beam images:** these are smooth, so lossless compression works better on them than on noise.

Lossless compression (gzip, or q=0) saves little on noise-like float images, because the low bits
of the pixel values are random. The MFS images and the model images are not tile compressed; the
model images are gzipped.

## How the quantisation works

Each image row is one tile. cfitsio estimates the noise σ of a row from pixel differences. It
then rounds the values to steps of σ/q, with a pseudo-random dither added before the rounding
and subtracted again after it. This keeps the error uniform within half a step, so its rms is
about σ/(q√12) and it does not depend on the pixel value. Bright sources get the same absolute
error as faint pixels, so their relative error is very small.

The noise of restored images is correlated over the restoring beam. Because of that, the
pixel-difference estimate of σ is below the image noise, and the error relative to the image
noise is smaller than 1/(q√12). How much smaller depends on the number of pixels per beam: the
finer the beam is sampled, the smaller the error, and the more bits each pixel needs. Pixels
that are exactly zero stay zero (SUBTRACTIVE_DITHER_2). NaN pixels stay NaN, for example in
flagged channels or outside the primary beam.

After writing each file, facetselfcal reads it back and checks it. The file must have the same
shape, the same NaN pixels and the same header keywords, and the error must be within the
quantisation step. Only then is the original file removed. If a file fails the check, it is
kept uncompressed and a warning is printed.

## Reading the compressed images

The compressed image is in the first FITS extension (HDU 1). The primary HDU is empty.

```python
from astropy.io import fits
data = fits.getdata('image_009-0003-image.fits.fz')       # finds the image in HDU 1
header = fits.getheader('image_009-0003-image.fits.fz', 1)
with fits.open('image_009-0003-image.fits.fz') as hdul:
    data = hdul[1].data                                      # not hdul[0].data
```

- ds9 opens `.fits.fz` files directly.
- CASA, casacore and WSClean do not read tile-compressed FITS. To get a plain FITS file, use
  `funpack image_009-0003-image.fits.fz`, which writes `image_009-0003-image.fits`.
- Like `fpack`, funpack is part of cfitsio and is available in the flocs containers.

## Solution files (h5parm)

DP3, losoto and h5_merger write h5parm files without compression. With `--compress-h5` (on by
default), facetselfcal compresses the solution files in `h5_solutions/` losslessly: the values,
the attributes and the structure of the file stay the same, bit for bit. Only files in
`h5_solutions/` are compressed; solution files elsewhere, such as input files given with
`--preapplyH5-list`, are not changed.

### What is compressed

- Files of at least 1 MB. For smaller files, the chunk overhead can make the file larger.
- Within a file, the numeric datasets of at least 64 kB, usually the solution values (`val`)
  and the weights. They become chunked datasets with the standard HDF5 shuffle and gzip (level
  4) filters. Everything else, such as the axis datasets and the attributes, is copied as it is.
- Files that are already compressed, and symbolic links, are skipped.

Only the shuffle and gzip filters are used. They are part of every HDF5 build, unlike plugin
filters such as blosc, zstd or bitshuffle, which DP3 or WSClean may not be able to read.

How much smaller a file gets depends on the solutions. Smooth or constant values compress well:
for example amplitudes fixed at 1, flagged solutions, or values repeated along an axis, as in
merged files where solutions with a long solution interval are put on a finer time or frequency
grid. Noisy solutions compress less. The log gives the sizes before and after, the factor and
the time.

### When

- **After the merge of each cycle and the plot of the merged solutions:** the merged solution
  files (also the `addCS_` versions of phased-up data) and the solve outputs in `h5_solutions/`
  that went into them. The files are then still in the page cache, so they are read from memory.
- **At the end of each cycle:** a sweep over `h5_solutions/` compresses every other uncompressed
  `.h5` file of at least 1 MB.

The compression after the merge is a separate step, "Compress solutions", in the resource
monitor.

### How it works

`submods/h5_helpers/h5_compression.py` writes a compressed copy, `<file>.compress.tmp`. The
chunks of each dataset are compressed in parallel: up to 16 processes (and no more than the
available cores) each read a block of about 32 MB of whole chunks, apply the shuffle and gzip
filters, and return the compressed chunks, which are written directly into the new file. Memory
use therefore does not grow with the file size. The files are done one after the other.

The copy is then read back and compared with the original, also in parallel blocks: the same
groups and datasets, the same shapes and data types, the same attributes, and the same values
(NaN values compare as equal). Only then does the copy replace the original. If anything
fails, the original file is kept as it is and a WARNING is printed.

The time grows with the file size and depends on the number of cores and the disk. For very
large merged solution files, it adds noticeable time to each cycle.

### Reading compressed solution files

HDF5 decompresses the data on reading, so every program that reads h5parm files through the HDF5
library works unchanged. These readers were tested bit-identical against the uncompressed files:
- DP3 applycal with `phase000`, `amplitude000`, `fulljones`, `tec000`, `delay000`, `rotation000`
  and `rotationmeasure000`, alone and combined;
- applycal inside DDECal (`ddecal.applycal.*`);
- DDECal `initialsolutions`;
- h5_merger, pytables (also in-place updates) and losoto.

Notes:
- pytables sees a compressed dataset as a chunked array (`CArray`), with the same values.
- Decompression costs readers a little time, in proportion to the file size. This is small
  compared with the applycal step itself.
- losoto versions without LoSoTo PR #203 fill their solution-table cache one row (first axis) at
  a time, which decompresses every chunk once per row it spans: on large multi-direction files
  this takes hours. facetselfcal checks once per run how the installed losoto reads the cache; if
  it reads row by row, facetselfcal runs losoto through `submods/losoto_runner.py`, which reads
  each array in one call (the same values, the plots are identical). The merged solutions are
  plotted before they are compressed.
- losoto can also copy all directions and polarizations of the table for each panel of a plot, so
  the time of the merged-solution plots grows with the square of the number of directions. When the
  installed losoto does this, `submods/losoto_runner.py` also replaces that selection by one that
  copies only the values of the panel.
- DP3 cannot write compressed files. When DDECal writes to an existing compressed file, it
  replaces it with a new uncompressed one, and the next sweep compresses it again.
- To get an uncompressed copy, for example for a program that cannot read the compressed file,
  use HDF5's `h5repack -f NONE in.h5 out.h5`.

## Other disk-space savings

- **Per-channel direction-dependent PSFs.** With `-dd-psf-grid`, WSClean writes a PSF per grid
  cell and output channel: `<name>-dNNNN-NNNN-psf.fits`. That is N² × the number of output
  channels files per imaging run for an N × N grid. Nothing reads these files after the WSClean
  run that made them (WR-NNLS makes its own PSFs), so facetselfcal deletes them right after each
  imaging run, together with the other per-channel PSFs. The MFS DD PSFs
  (`-dNNNN-MFS-psf.fits`) are kept.
- **WR-NNLS positive models.** `wrnnls/positive_*.npz` is written with `np.savez_compressed`. The
  model is zero outside the WR-NNLS region, so the smaller the region is compared with the
  image, the more space this saves.
- **WR-NNLS scratch columns.** The scratch columns WRNNLS_DATA and RESIDUAL_DATA are removed from
  the Measurement Sets at the end of the run, unless you give `--keepmodelcolumns`. With
  `--createresidualdatacolumn`, RESIDUAL_DATA is kept. WR-NNLS makes the columns again when it
  needs them, also after a restart with `--start`.

## Options

| Option | Default | |
| --- | --- | --- |
| `--compress-channel-images` | `True` | Compress the channel and beam images after every cycle. |
| `--channel-image-quantize-level` | `4` | q. The error scales as 1/q; each doubling of q costs about one more bit per noise-like pixel. 0 means lossless, which saves little on noise-like images. |
| `--compress-h5` | `True` | Compress the solution files in `h5_solutions/` losslessly, after the merge and at the end of every cycle (see [Solution files](#solution-files-h5parm)). |

The images are compressed in parallel, in separate processes. Up to 8 run at the same time, and
fewer for very large images, to limit memory use.

## Compressing an existing run

The `compress_fits_images` command (`submods/fits_compression.py`) compresses the channel and
beam images of runs whose images were not compressed, for example runs made with
`--compress-channel-images False`:

```bash
compress_fits_images .                              # run directory: fits_images/, wrnnls/*.npz, h5_solutions/*.h5
compress_fits_images fits_images/                   # compress everything in the directory (recursively)
compress_fits_images --dry-run fits_images/         # only list the files and their total size
compress_fits_images -q 4 -j 16 run1/fits_images run2/fits_images
compress_fits_images --remove-ddpsf .              # also delete the per-channel DD PSFs
```

| Option | Default | |
| --- | --- | --- |
| `-q`, `--quantize-level` | 4 | q, as `--channel-image-quantize-level`. 0 means lossless. |
| `-j`, `--jobs` | up to 8 (images), up to 16 (solution files) | Number of parallel compressions of images; for solution files, the number of processes that compress the chunks of each file. |
| `--min-age` | 60 | Skip files modified less than this many minutes ago, so the images of a cycle that is still running are not touched. |
| `--remove-ddpsf` | | Also delete the per-channel DD PSFs (`-dNNNN-NNNN-psf.fits`). The MFS DD PSFs are kept. |
| `--dry-run` | | Only list what would be compressed or deleted. |

The command selects files by name:
- channel images: `-NNNN-image.fits`, `-NNNN-image-pb.fits`, and `-NNNN-<pol>-image(-pb).fits`;
- beam images: `-beam-N.fits`.

It does not change other FITS files. Running it again is safe: already compressed files are
skipped.

When it is given a run directory, it also compresses:
- the uncompressed solution files in `h5_solutions/` (`.h5` files of at least 1 MB; lossless, as
  described in [Solution files](#solution-files-h5parm));
- uncompressed WR-NNLS positive models `wrnnls/positive_*.npz` (4 bytes per pixel per output
  channel). The rewrite with `np.savez_compressed` is lossless, and `np.load` reads both forms.
