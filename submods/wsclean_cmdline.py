"""Parse and edit WSClean command lines.

A WSClean command line is a list of options, each followed by its values, and then the Measurement
Sets. :class:`WSCleanCommand` keeps the options in their original order, so that a command can be
changed (an option removed, replaced or added) and written out again without changing the rest.
"""
import os
import shlex

# WSClean options with a fixed number of values. They are consumed exactly, so that a value that
# starts with '-' (a negative declination for -shift) is not taken for an option. Other options take
# all following tokens that are not options.
FIXED_ARITY = {
    '-size': 2, '-scale': 1, '-name': 1, '-shift': 2, '-dd-psf-grid': 2, '-apply-facet-solutions': 2,
    '-channels-out': 1, '-niter': 1, '-nmiter': 1, '-data-column': 1, '-fits-mask': 1, '-pol': 1,
    '-gridder': 1, '-facet-regions': 1, '-parallel-deconvolution': 1, '-fit-spectral-pol': 1,
    '-fit-spectral-log-pol': 1, '-deconvolution-channels': 1, '-auto-mask': 1, '-auto-threshold': 1,
    '-threshold': 1, '-mgain': 1, '-gain': 1, '-j': 1, '-temp-dir': 1, '-minuv-l': 1, '-maxuv-l': 1,
    '-taper-gaussian': 1, '-taper-tukey': 1, '-taper-inner-tukey': 1, '-local-rms-window': 1,
    '-multiscale-scale-bias': 1, '-multiscale-max-scales': 1, '-multiscale-scales': 1,
    '-wgridder-accuracy': 1, '-parallel-gridding': 1, '-parallel-reordering': 1, '-baseline-averaging': 1,
    '-facet-beam-update': 1, '-beam-model': 1, '-model-storage-manager': 1, '-channel-division-frequencies': 1,
    '-intervals-out': 1, '-interval': 2, '-channel-range': 2, '-field': 1, '-spws': 1,
    '-casa-mask': 1, '-save-source-list': 0, '-multiscale': 0, '-join-channels': 0,
    '-no-update-model-required': 0, '-update-model-required': 0, '-make-psf': 0, '-make-psf-only': 0,
    '-reorder': 0, '-no-reorder': 0, '-in-memory': 0, '-save-reordered': 0, '-reuse-reordered': 0, '-apply-primary-beam': 0, '-apply-facet-beam': 0,
    '-use-differential-lofar-beam': 0, '-no-min-grid-resolution': 0, '-gap-channel-division': 0,
    '-join-polarizations': 0, '-link-polarizations': 1, '-continue': 0, '-predict': 0, '-local-rms': 0,
    '-diagonal-visibilities': 0, '-scalar-visibilities': 0, '-shared-facet-reads': 0,
    '-shared-facet-writes': 0, '-no-negative': 0, '-iuwt': 0, '-quiet': 0, '-verbose': 0,
}


def is_number(tok):
    """True if ``tok`` is a number (so that '-0.5' is a value, not an option)."""
    try:
        float(tok)
        return True
    except ValueError:
        return False


def is_option(tok):
    """True if ``tok`` is a WSClean option (starts with '-' and is not a number)."""
    return tok.startswith('-') and len(tok) > 1 and not is_number(tok)


def is_measurement_set(tok):
    """True if ``tok`` looks like a Measurement Set path (a casacore table, or a name ending in .ms)."""
    path = tok.rstrip('/')
    return os.path.isfile(os.path.join(path, 'table.dat')) or path.lower().endswith('.ms')


class WSCleanCommand:
    """
    A WSClean command line: the binary, the options (in order, with their values) and the MSs.

    Parameters
    ----------
    tokens : list of str or str
        The command line, with or without the WSClean binary as the first token.
    binary : str
        WSClean binary to use when the command line does not start with one.
    """

    def __init__(self, tokens, binary='wsclean'):
        if isinstance(tokens, str):
            tokens = shlex.split(tokens)
        tokens = list(tokens)
        self.binary = binary
        if tokens and not is_option(tokens[0]) and os.path.basename(tokens[0]).startswith('wsclean'):
            self.binary = tokens.pop(0)
        # the MSs are the trailing tokens that look like Measurement Sets
        nms = 0
        while nms < len(tokens) and is_measurement_set(tokens[len(tokens) - 1 - nms]):
            nms += 1
        self.mslist = tokens[len(tokens) - nms:]
        self.options = []  # list of [option, [values]]
        rest = tokens[:len(tokens) - nms]
        i = 0
        while i < len(rest):
            opt = rest[i]
            if not is_option(opt):
                raise ValueError('Cannot parse the WSClean command line at "%s" (not an option, and the '
                                 'Measurement Sets have to be at the end)' % opt)
            i += 1
            values = []
            if opt in FIXED_ARITY:
                n = FIXED_ARITY[opt]
                values = rest[i:i + n]
                if len(values) < n:
                    raise ValueError('WSClean option %s needs %d value(s)' % (opt, n))
                i += n
            else:
                while i < len(rest) and not is_option(rest[i]):
                    values.append(rest[i])
                    i += 1
            self.options.append([opt, values])

    def copy(self):
        """A copy that can be changed without changing this command."""
        new = WSCleanCommand.__new__(WSCleanCommand)
        new.binary = self.binary
        new.mslist = list(self.mslist)
        new.options = [[opt, list(values)] for opt, values in self.options]
        return new

    def has(self, opt):
        """True if the option is in the command."""
        return any(o == opt for o, _ in self.options)

    def get(self, opt, default=None):
        """Values of the last occurrence of an option (a list), or ``default``."""
        for o, values in reversed(self.options):
            if o == opt:
                return values
        return default

    def get1(self, opt, default=None):
        """The single value of an option, or ``default``."""
        values = self.get(opt)
        return default if not values else values[0]

    def remove(self, *opts, prefixes=()):
        """Remove the options ``opts`` and all options starting with one of ``prefixes``."""
        self.options = [[o, v] for o, v in self.options
                        if o not in opts and not any(o.startswith(p) for p in prefixes)]
        return self

    def set(self, opt, *values):
        """Replace the option (first occurrence, others removed) or append it."""
        values = [str(v) for v in values]
        for item in self.options:
            if item[0] == opt:
                item[1] = values
                self.options = [o for o in self.options if o[0] != opt or o is item]
                return self
        self.options.append([opt, values])
        return self

    def keep(self, opts, prefixes=()):
        """Keep only the options ``opts`` and the options starting with one of ``prefixes``."""
        self.options = [[o, v] for o, v in self.options
                        if o in opts or any(o.startswith(p) for p in prefixes)]
        return self

    def args(self):
        """The command as a list of tokens (binary, options, MSs)."""
        out = [self.binary]
        for opt, values in self.options:
            out.append(opt)
            out.extend(values)
        return out + list(self.mslist)

    def __str__(self):
        return shlex.join(self.args())


def scale_arcsec(value):
    """WSClean -scale value ('1.5arcsec', '0.01deg', '2asec', '1amin', or degrees) in arcsec."""
    v = value.strip().lower()
    units = (('arcsec', 1.), ('asec', 1.), ('arcmin', 60.), ('amin', 60.), ('deg', 3600.),
             ('mas', 1e-3))
    for unit, factor in units:
        if v.endswith(unit):
            return float(v[:-len(unit)]) * factor
    return float(v) * 3600.  # WSClean: a plain number is in degrees
