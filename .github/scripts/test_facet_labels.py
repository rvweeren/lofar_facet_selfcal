"""Tests for the direction names of the facet region file (submods/ds9facetgenerator.py)."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import casacore.tables as pt
import numpy as np
import tables

from submods import ds9facetgenerator
from submods.ds9facetgenerator import _with_label, label_facet_regions

GENERATOR = os.path.abspath(ds9facetgenerator.__file__)
PHASE_CENTRE = (np.deg2rad(126.0), np.deg2rad(48.0))
# directions in degrees around the phase centre
DIRECTIONS = [(126.0, 48.0), (128.5, 49.0), (123.5, 49.0), (124.5, 46.5), (127.5, 46.5)]


def make_ms(path):
    """A measurement set with only a FIELD table that holds the phase centre."""
    pt.default_ms(path).close()
    with pt.table(path + '::FIELD', readonly=False, ack=False) as field:
        field.addrows(1)
        field.putcell('PHASE_DIR', 0, np.array([PHASE_CENTRE]))


def make_h5(path, directions, names, axis_names=None):
    """An h5parm with the source table of solset sol000 and a phase soltab with a direction axis."""
    source = np.array([(name.encode(), np.deg2rad(d)) for name, d in zip(names, directions)],
                      dtype=[('name', 'S128'), ('dir', '<f4', (2,))])
    with tables.open_file(path, 'w') as h5:
        solset = h5.create_group('/', 'sol000')
        h5.create_table(solset, 'source', source)
        soltab = h5.create_group(solset, 'phase000')
        h5.create_array(soltab, 'dir', np.array([n.encode() for n in (axis_names or names)]))


def read(path):
    with open(path) as f:
        return f.read()


def region_labels(path):
    """The text label of each polygon line, or None."""
    labels = []
    for line in read(path).splitlines():
        if line.lstrip().startswith('polygon'):
            match = re.search(r'text=([^\s,]+)', line)
            labels.append(match.group(1) if match else None)
    return labels


class FacetLabelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ms = os.path.join(self.tmp, 'test.ms')
        make_ms(self.ms)
        self.h5 = os.path.join(self.tmp, 'sols.h5')
        make_h5(self.h5, DIRECTIONS, ['Dir{:02d}'.format(i) for i in range(len(DIRECTIONS))])
        self.region = os.path.join(self.tmp, 'facets.reg')
        subprocess.run([sys.executable, GENERATOR, '--ms', self.ms, '--h5', self.h5,
                        '--DS9regionout', self.region, '--imsize', '3000', '--pixelscale', '10'],
                       check=True, cwd=self.tmp, capture_output=True)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_generator_names_facets_from_h5(self):
        # each polygon is named after the direction it was made for
        self.assertEqual(region_labels(self.region), ['Dir{:02d}'.format(i) for i in range(len(DIRECTIONS))])

    def test_names_follow_positions_not_order(self):
        # the same positions in another order and with other names: each facet gets the name of the
        # direction inside it
        order = [3, 0, 4, 1, 2]
        h5 = os.path.join(self.tmp, 'other.h5')
        make_h5(h5, [DIRECTIONS[i] for i in order], ['[MODEL_DATA_DD{}]'.format(i) for i in order])
        labels, message = label_facet_regions(self.region, [h5], self.ms)
        self.assertEqual(labels, ['[MODEL_DATA_DD{}]'.format(i) for i in range(len(DIRECTIONS))])
        self.assertEqual(region_labels(self.region), labels)
        self.assertIn('not in the direction order', message)

    def test_unchanged_when_labelled_again(self):
        before = read(self.region)
        labels, message = label_facet_regions(self.region, [self.h5], self.ms)
        self.assertEqual(read(self.region), before)
        self.assertNotIn('Warning', message)

    def test_direction_count_mismatch_removes_names(self):
        h5 = os.path.join(self.tmp, 'fewer.h5')
        make_h5(h5, DIRECTIONS[:4], ['Dir{:02d}'.format(i) for i in range(4)])
        labels, message = label_facet_regions(self.region, [h5], self.ms)
        self.assertIsNone(labels)
        self.assertEqual(region_labels(self.region), [None] * len(DIRECTIONS))
        self.assertIn('4 directions', message)

    def test_facet_without_direction_removes_names(self):
        # a direction moved out of its facet into another one: two directions in one facet
        moved = list(DIRECTIONS)
        moved[1] = (126.2, 48.1)
        h5 = os.path.join(self.tmp, 'moved.h5')
        make_h5(h5, moved, ['Dir{:02d}'.format(i) for i in range(len(moved))])
        labels, _ = label_facet_regions(self.region, [h5], self.ms)
        self.assertIsNone(labels)
        self.assertEqual(region_labels(self.region), [None] * len(DIRECTIONS))

    def test_h5parms_with_other_names_remove_names(self):
        h5 = os.path.join(self.tmp, 'renamed.h5')
        make_h5(h5, DIRECTIONS, ['D{}'.format(i) for i in range(len(DIRECTIONS))])
        labels, message = label_facet_regions(self.region, [self.h5, h5], self.ms)
        self.assertIsNone(labels)
        self.assertIn('differ', message)
        # the same directions in a second h5parm (one per MS) keep the names
        h5_same = os.path.join(self.tmp, 'same.h5')
        shutil.copy(self.h5, h5_same)
        labels, _ = label_facet_regions(self.region, [self.h5, h5_same], self.ms)
        self.assertEqual(labels, ['Dir{:02d}'.format(i) for i in range(len(DIRECTIONS))])

    def test_names_missing_from_soltab_remove_names(self):
        # source names that WSClean cannot find on the direction axis of the soltab
        h5 = os.path.join(self.tmp, 'axis.h5')
        make_h5(h5, DIRECTIONS, ['MODEL_DATA_DD{}'.format(i) for i in range(len(DIRECTIONS))],
                axis_names=['DIL{:02d}'.format(i) for i in range(len(DIRECTIONS))])
        labels, message = label_facet_regions(self.region, [h5], self.ms)
        self.assertIsNone(labels)
        self.assertIn('direction axis', message)

    def test_unusable_names_remove_names(self):
        h5 = os.path.join(self.tmp, 'spaces.h5')
        make_h5(h5, DIRECTIONS, ['Dir {}'.format(i) for i in range(len(DIRECTIONS))])
        labels, _ = label_facet_regions(self.region, [h5], self.ms)
        self.assertIsNone(labels)

    def test_label_replaces_text_attribute_only(self):
        line = 'polygon(1,2,3,4,5,6) # color=red text={old}, width=2\n'
        self.assertEqual(_with_label(line, 'Dir03'), 'polygon(1,2,3,4,5,6) # text=Dir03 color=red, width=2\n')
        self.assertEqual(_with_label(line, None), 'polygon(1,2,3,4,5,6) # color=red, width=2\n')
        self.assertEqual(_with_label('polygon(1,2,3,4,5,6) # text=Dir00', None), 'polygon(1,2,3,4,5,6)')
        self.assertEqual(_with_label('polygon(1,2,3,4,5,6)\n', 'Dir00'), 'polygon(1,2,3,4,5,6) # text=Dir00\n')


if __name__ == '__main__':
    unittest.main()
