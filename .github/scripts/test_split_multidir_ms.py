import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from casacore.tables import table

from submods import ms_operations


class SplitMultidirMSTest(unittest.TestCase):
    def test_averages_and_compresses_target_in_one_dp3_pass(self):
        fixture = Path(__file__).resolve().parents[1] / 'data' / 'test.ms'
        with tempfile.TemporaryDirectory() as workdir:
            ms = str(Path(workdir) / 'multi.ms')
            with table(str(fixture), ack=False) as original:
                times = np.unique(original.getcol('TIME'))
                with original.query(f'TIME <= {times[4]}') as subset:
                    subset.copy(ms, deep=True).close()
            with table(ms + '::FIELD', readonly=False, ack=False) as fields:
                fields.addrows()
                for column in fields.colnames():
                    if fields.iscelldefined(column, 0):
                        fields.putcell(column, 1, fields.getcell(column, 0))
                fields.putcol('NAME', ['target', 'calibrator'])
            with table(ms, readonly=False, ack=False) as observations:
                observations.putcol('FIELD_ID', (observations.getcol('TIME') >= times[3]).astype(np.int32))

            output_path = patch.object(ms_operations, 'work_path', side_effect=lambda name: str(Path(workdir) / name))
            record_commands = patch.object(ms_operations, 'run', wraps=ms_operations.run)
            with output_path, record_commands as run:
                outputs = ms_operations.split_multidir_ms(ms, avgfreqstep=2, compressed=True)

            self.assertEqual([Path(path).name for path in outputs],
                             ['multi.ms.avg2.dysco.target', 'multi.ms.avg2.calibrator'])
            commands = [call.args[0] for call in run.call_args_list if call.args[0].startswith('DP3 ')]
            self.assertEqual(len(commands), 2)
            self.assertIn(f'msin={Path(workdir) / "multi.ms.target"}', commands[0])
            self.assertFalse((Path(workdir) / 'multi.ms.avg2.target').exists())
            for path, compressed in zip(outputs, [True, False]):
                with table(path, ack=False) as output:
                    storage = output.getdminfo('DATA')['TYPE']
                    self.assertEqual(storage == 'DyscoStMan', compressed)
                with table(path + '::SPECTRAL_WINDOW', ack=False) as spectral_window:
                    self.assertEqual(spectral_window.getcell('NUM_CHAN', 0), 1)


if __name__ == '__main__':
    unittest.main()
