"""Polarization basis (linear or circular) of h5parm solutions, from the names of the pol axis.

Solutions on circular data are named RR, LL (diagonal) and RR, RL, LR, LL (full-Jones); on linear
data XX, YY and XX, XY, YX, YY. Scalar solutions have no pol axis (or a single 'I' after a
single-polarization merge): they are the same in both bases.

DP3 versions without circular names write XX/YY also for solutions of circular data, so the
names XX/YY can belong to circular solutions in solution files from such solvers. RR/LL names
are always circular.
"""
import sys

import numpy as np
import tables

LINEAR_POLS = ('XX', 'XY', 'YX', 'YY')
CIRCULAR_POLS = ('RR', 'RL', 'LR', 'LL')
BASES = ('linear', 'circular')
_TO_CIRCULAR = dict(zip(LINEAR_POLS, CIRCULAR_POLS))
_TO_LINEAR = dict(zip(CIRCULAR_POLS, LINEAR_POLS))


def _names(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def pols_basis(pols):
    """
    Basis of a list of polarization names.

    Parameters
    ----------
    pols : list of str or bytes
        Values of a pol axis.

    Returns
    -------
    str or None
        'linear', 'circular', or None for names without a basis (such as 'I').
    """
    names = set(_names(pols))
    linear, circular = bool(names & set(LINEAR_POLS)), bool(names & set(CIRCULAR_POLS))
    if linear and circular:
        raise ValueError(f'Polarization axis {sorted(names)} has both linear and circular names')
    return 'linear' if linear else 'circular' if circular else None


def pol_names(pols, basis):
    """
    The polarization names of pols in the given basis (XX <-> RR, XY <-> RL, YX <-> LR, YY <-> LL).

    Parameters
    ----------
    pols : list of str or bytes
        Values of a pol axis.
    basis : str
        'linear' or 'circular'.

    Returns
    -------
    list of str
        The names in that basis; names without a basis (such as 'I') are kept.
    """
    if basis not in BASES:
        raise ValueError(f"Unknown polarization basis {basis!r}, use 'linear' or 'circular'")
    mapping = _TO_CIRCULAR if basis == 'circular' else _TO_LINEAR
    return [mapping.get(p, p) for p in _names(pols)]


def h5_soltab_bases(h5parm):
    """
    Basis of each soltab with a pol axis.

    Parameters
    ----------
    h5parm : str
        Solution file.

    Returns
    -------
    dict
        {'solset/soltab': 'linear' or 'circular'} for the soltabs whose pol names have a basis.
    """
    bases = {}
    with tables.open_file(h5parm, 'r') as H:
        for solset in H.root._v_groups.values():
            for soltab in solset._v_groups.values():
                if 'pol' in soltab._v_children:
                    basis = pols_basis(soltab.pol[:])
                    if basis is not None:
                        bases[f'{solset._v_name}/{soltab._v_name}'] = basis
    return bases


def h5_pol_basis(h5parm):
    """
    Basis of the solutions in an h5parm.

    Parameters
    ----------
    h5parm : str
        Solution file.

    Returns
    -------
    str or None
        'linear', 'circular', or None if no soltab has polarization names with a basis.
        Raises ValueError if the soltabs have names of both bases.
    """
    bases = h5_soltab_bases(h5parm)
    found = set(bases.values())
    if len(found) > 1:
        raise ValueError(f'{h5parm} has soltabs with linear and with circular polarization names: '
                         + ', '.join(f'{k} {v}' for k, v in sorted(bases.items())))
    return found.pop() if found else None


def set_h5_pol_basis(h5parm, basis):
    """
    Name the polarizations of all soltabs of an h5parm in the given basis (in place).

    Only the names change, not the values: use it to name solutions in the basis they were solved
    in. Soltabs without a pol axis and names without a basis (such as 'I') are unchanged.

    Parameters
    ----------
    h5parm : str
        Solution file.
    basis : str
        'linear' or 'circular'.

    Returns
    -------
    bool
        True if a name was changed.
    """
    changed = False
    with tables.open_file(h5parm, 'r+') as H:
        for solset in H.root._v_groups.values():
            for soltab in solset._v_groups.values():
                if 'pol' not in soltab._v_children:
                    continue
                old = _names(soltab.pol[:])
                new = pol_names(old, basis)
                if new != old:
                    soltab.pol[:] = np.array(new, dtype=soltab.pol.dtype)
                    changed = True
    return changed


def merge_pol_basis(h5_tables, pol_basis=None, lin2circ=False, circ2lin=False):
    """
    Basis of the solutions to merge, from their polarization names; stops on inconsistent inputs.

    RR/LL names are always circular. XX/YY names can belong to circular solutions, written by
    solvers that always use XX/YY: inputs with linear and with circular names are therefore only
    merged when pol_basis says which basis the XX/YY inputs have.

    Parameters
    ----------
    h5_tables : list of str
        Input solution files.
    pol_basis : str, optional
        Basis of the inputs, 'linear' or 'circular'. Names that contradict it stop the merge, except
        XX/YY names when pol_basis is 'circular'. None: the basis follows from the names.
    lin2circ : bool, optional
        The merged solutions are converted from linear to circular: the inputs must be linear.
    circ2lin : bool, optional
        The merged solutions are converted from circular to linear: the inputs must be circular.

    Returns
    -------
    str or None
        Basis of the merged solutions (before a conversion), or None if no input has names with a
        basis and pol_basis is not given.
    """
    if pol_basis is not None and pol_basis not in BASES:
        sys.exit(f"ERROR: unknown polarization basis {pol_basis!r}, use 'linear' or 'circular'.")
    linear, circular = [], []
    for h5 in h5_tables:
        try:
            bases = set(h5_soltab_bases(h5).values())
        except ValueError as err:
            sys.exit(f'ERROR: {err}')
        if 'linear' in bases:
            linear.append(h5)
        if 'circular' in bases:
            circular.append(h5)

    if circular and pol_basis == 'linear':
        sys.exit('ERROR: these solutions have circular polarization names (RR, LL), but the polarization '
                 'basis is given as linear:\n' + '\n'.join(circular))
    if circular and linear and pol_basis is None:
        sys.exit('ERROR: the solutions to merge have linear (XX, YY) and circular (RR, LL) polarization names.\n'
                 'Linear: ' + ', '.join(linear) + '\nCircular: ' + ', '.join(circular) + '\n'
                 'Solvers that always name the polarizations XX, YY (all DP3 versions without circular '
                 'names) also write XX, YY for solutions of circular data. If the XX, YY solutions were '
                 'solved on circular data, give the basis with --pol_basis circular (pol_basis=\'circular\').')
    if lin2circ and circ2lin:
        sys.exit('Both polarization conversions are given, please choose 1.')
    if lin2circ:
        if circular or pol_basis == 'circular':
            sys.exit('ERROR: --lin2circ converts linear solutions, but these solutions are circular:\n'
                     + '\n'.join(circular or h5_tables))
        return 'linear'
    if circ2lin:
        if pol_basis == 'linear':
            sys.exit('ERROR: --circ2lin converts circular solutions, but the polarization basis is given as '
                     'linear.')
        # XX, YY names here are circular solutions of a solver that always writes XX, YY
        return 'circular'
    if pol_basis is not None:
        return pol_basis
    return 'circular' if circular else 'linear' if linear else None
