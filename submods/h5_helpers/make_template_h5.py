import tables
import os
import shutil
import numpy as np
from argparse import ArgumentParser
import ast

try:
    from .h5_compression import compress_h5parm
except ImportError:
    from h5_compression import compress_h5parm


class Template:
    """
    Find closest h5 direction in merged h5
    """

    def __init__(self, h5_in, template_name):

        os.system(' '.join(['cp', h5_in, template_name + '.tmp']))

        print(f'Created {template_name}')

        self.name_out = template_name + '.tmp'

    def make_template(self, coord=[0., 0.]):
        """
        Make template h5 with 1 direction
        """
        # open output h5, which will be modified
        with tables.open_file(self.name_out, 'r+') as self.h5:

            # loop over solsets (example: sol000, sol001, ...)
            for solset in self.h5.root._v_groups.keys():
                ss = self.h5.root._f_get_child(solset)
                ss._f_get_child('source')._f_remove()
                values = np.array([(b'Dir00', coord)], dtype=[('name', 'S128'), ('dir', '<f4', (2,))])
                title = 'Source names and directions'
                self.h5.create_table(ss, 'source', values, title=title)

                # loop over soltabs (example: phase000, amplitude000, ...)
                for soltab in ss._v_groups.keys():
                    st = ss._f_get_child(soltab)
                    AXES = st._f_get_child('val').attrs['AXES'] if 'val' in st._v_children else b''
                    AXES = AXES.decode('utf8') if isinstance(AXES, bytes) else AXES

                    if 'dir' not in AXES.split(','):
                        print(f"WARNING: {soltab} has no direction axis, left unchanged in the template")
                    else:
                        # unit gain: amplitudes and weights one, all other solutions (phase, tec,
                        # delay, rotation, rotationmeasure) zero
                        for axes in ['val', 'weight']:
                            AXES = st._f_get_child(axes).attrs['AXES']
                            dir_idx = AXES.decode('utf8').split(',').index('dir')
                            shape = list(st._f_get_child(axes)[:].shape)
                            shape[dir_idx] = 1

                            # only phases are zeros, others are ones
                            if 'phase' in soltab and axes != 'weight':
                                newvals = np.zeros(shape)
                            elif 'amplitude' in soltab or axes == 'weight':
                                newvals = np.ones(shape)
                            else:
                                newvals = np.zeros(shape)

                            # get correct value type
                            valtype = str(st._f_get_child(axes).dtype)
                            if '16' in valtype:
                                atomtype = tables.Float16Atom()
                            elif '32' in valtype:
                                atomtype = tables.Float32Atom()
                            elif '64' in valtype:
                                atomtype = tables.Float64Atom()
                            else:
                                atomtype = tables.Float64Atom()

                            # create new value/weight table
                            st._f_get_child(axes)._f_remove()
                            self.h5.create_array(st, axes, newvals.astype(valtype), atom=atomtype)
                            st._f_get_child(axes).attrs['AXES'] = AXES

                        # modify direction axes
                        st._f_get_child('dir')._f_remove()
                        self.h5.create_array(st, 'dir', np.array([b'Dir00']).astype('|S5'))

        print(f'Repack {self.name_out} -> {self.name_out.replace(".tmp", "")}')
        os.system(f'h5repack {self.name_out} {self.name_out.replace(".tmp", "")} && rm {self.name_out}')

        return self


def make_scalar_identity_h5(template_h5: str, out_h5: str) -> None:
    """
    Write a scalar h5parm with one direction, phases 0 and amplitudes 1, on the time, frequency and
    antenna axes of template_h5 (as h5_helpers/make_template_h5.py).
    """
    tmp_h5 = out_h5 + '.tmp'
    shutil.copy(template_h5, tmp_h5)
    with tables.open_file(tmp_h5, 'r+') as h5:
        for solset in [h5.root._f_get_child(name) for name in h5.root._v_groups]:
            soltabs = {name: solset._f_get_child(name) for name in solset._v_groups}
            if not soltabs:
                continue
            template = next((st for name, st in soltabs.items() if name.startswith('phase')),
                            next(iter(soltabs.values())))

            # one direction: the first source of the template
            source = solset._f_get_child('source')
            first_source = source.read(0, 1)
            source_title = source.title
            source._f_remove()
            h5.create_table(solset, 'source', first_source, title=source_title)

            # scalar axes (no polarization) of the template, with one direction
            val = template._f_get_child('val')
            axes = val.attrs['AXES']
            axes = (axes.decode('utf8') if isinstance(axes, bytes) else axes).split(',')
            axes = [axis for axis in axes if axis != 'pol']
            axis_values = {axis: (first_source['name'] if axis == 'dir' else template._f_get_child(axis)[:])
                           for axis in axes}
            shape = [len(axis_values[axis]) for axis in axes]
            val_dtype = val.dtype
            weight_dtype = template._f_get_child('weight').dtype

            for st in soltabs.values():
                st._f_remove(recursive=True)
            for name, soltype, value in (('phase000', 'phase', 0.), ('amplitude000', 'amplitude', 1.)):
                st = h5.create_group(solset, name, title=soltype)
                for axis in axes:
                    h5.create_array(st, axis, obj=axis_values[axis])
                for array, data in (('val', np.full(shape, value, dtype=val_dtype)),
                                    ('weight', np.ones(shape, dtype=weight_dtype))):
                    h5.create_array(st, array, obj=data)
                    st._f_get_child(array).attrs['AXES'] = ','.join(axes).encode('utf8')

    # copy to a new file to drop the space of the removed solutions (as h5repack), then compress
    tables.copy_file(tmp_h5, out_h5, overwrite=True)
    os.remove(tmp_h5)
    compress_h5parm(out_h5)


def parse_float_list(string):
    # Remove the square brackets and split the string by commas

    if '[[' in string:
        return ast.literal_eval(string)
    else:
        string = string.strip('[]')
        # Convert each element to a float and return as a list
        return [float(num) for num in string.split(',') if num]


def parse_args():
    """
    Command line argument parser

    :return: parsed arguments
    """

    parser = ArgumentParser(description="Make template h5parm with one direction based on existing h5parm.")
    parser.add_argument('--h5_in', help='Input h5parm', required=True)
    parser.add_argument('--h5_out', help='Output h5parm', required=True)
    parser.add_argument('--outcoor', help='Output coordinates, example: [1.2,3.1]', type=str)

    return parser.parse_args()


def main():
    """Main function"""

    args = parse_args()

    if args.outcoor is not None:
        outcoor = parse_float_list(args.outcoor)
    else:
        outcoor = [0.0, 0.0]

    T = Template(args.h5_in, args.h5_out)
    T.make_template(outcoor)


if __name__ == '__main__':
    main()
