"""Tests for submods/table_columns.py: removing columns deletes the files of the removed data managers."""
import os
import re
import shutil
import sys
import tempfile
import unittest

import numpy as np
from casacore.tables import makearrcoldesc, makescacoldesc, maketabdesc, table

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from submods.table_columns import removecols  # noqa: E402

NROW = 2000


def datamanager_files(path):
    return sorted(f for f in os.listdir(path) if f.startswith('table.f'))


class RemoveColsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, 'test.tab')
        variable = dict(shape=[8, 4])  # no FixedShape option: stored as indirect arrays (table.fNi)
        td = maketabdesc([
            makescacoldesc('KEEP', 0, datamanagergroup='keep'),
            makearrcoldesc('SSM_A', 0j, datamanagergroup='ssm', datamanagertype='StandardStMan', **variable),
            makearrcoldesc('SSM_B', 0j, datamanagergroup='ssm', datamanagertype='StandardStMan', **variable),
            makearrcoldesc('ISM', 0j, datamanagergroup='ism', datamanagertype='IncrementalStMan', **variable),
            makearrcoldesc('TILED', 0j, datamanagergroup='tiled', datamanagertype='TiledColumnStMan',
                           shape=[8, 4], options=4),
        ])
        with table(self.path, td, nrow=NROW, ack=False) as t:
            t.putcol('KEEP', np.arange(NROW))
            for col in ('SSM_A', 'SSM_B', 'ISM', 'TILED'):
                t.putcol(col, np.full((NROW, 8, 4), 1 + 2j))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def seqnr(self, column):
        with table(self.path, ack=False) as t:
            return [dm['SEQNR'] for dm in t.getdminfo().values() if column in dm['COLUMNS']][0]

    def test_casacore_keeps_indirect_file(self):
        """The casacore behaviour that removecols works around (skipped once casacore deletes the file)."""
        seq = self.seqnr('ISM')
        with table(self.path, readonly=False, ack=False) as t:
            t.removecols(['ISM'])
        if 'table.f%di' % seq not in datamanager_files(self.path):
            self.skipTest('this casacore deletes the indirect-array file of a removed data manager')

    def test_removes_files_of_removed_managers(self):
        seqs = [self.seqnr(c) for c in ('SSM_A', 'ISM', 'TILED')]
        with table(self.path, readonly=False, ack=False) as t:
            removecols(t, ['SSM_A', 'SSM_B', 'ISM', 'TILED'])
            self.assertEqual(t.colnames(), ['KEEP'])
        left = datamanager_files(self.path)
        for seq in seqs:
            self.assertFalse([f for f in left if f == 'table.f%d' % seq or f.startswith('table.f%di' % seq)
                              or f.startswith('table.f%d_' % seq)], left)
        with table(self.path, ack=False) as t:
            np.testing.assert_array_equal(t.getcol('KEEP'), np.arange(NROW))

    def test_keeps_files_of_managers_in_use(self):
        """Removing one of two columns of a data manager leaves its files: the other column uses them."""
        seq = self.seqnr('SSM_A')
        before = datamanager_files(self.path)
        with table(self.path, readonly=False, ack=False) as t:
            removecols(t, 'SSM_A')
        self.assertEqual(datamanager_files(self.path), before)
        with table(self.path, ack=False) as t:
            self.assertIn(seq, [dm['SEQNR'] for dm in t.getdminfo().values()])
            np.testing.assert_array_equal(t.getcol('SSM_B'), np.full((NROW, 8, 4), 1 + 2j))

    def test_seqnr_prefix_not_confused(self):
        """Removing data manager 1 must not delete the files of data managers 10, 11, ..."""
        with table(self.path, readonly=False, ack=False) as t:
            for i in range(12):
                t.addcols(makescacoldesc('EXTRA%d' % i, 0.), {'TYPE': 'StandardStMan', 'NAME': 'extra%d' % i,
                                                               'SPEC': {}})
                t.putcol('EXTRA%d' % i, np.ones(NROW))
            by_seq = {dm['SEQNR']: dm['COLUMNS'] for dm in t.getdminfo().values()}
        self.assertIn(1, by_seq)
        higher = [f for f in datamanager_files(self.path) if re.fullmatch(r'table\.f1\d\D?.*', f)]
        self.assertTrue(higher)
        with table(self.path, readonly=False, ack=False) as t:
            removecols(t, by_seq[1])
        left = datamanager_files(self.path)
        self.assertTrue(set(higher) <= set(left), (higher, left))
        self.assertFalse([f for f in left if re.fullmatch(r'table\.f1(\D.*)?', f)], left)


if __name__ == '__main__':
    unittest.main()
