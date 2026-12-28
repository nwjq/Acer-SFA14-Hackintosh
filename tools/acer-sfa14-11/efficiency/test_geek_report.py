import csv
import tempfile
import unittest
from pathlib import Path

from geek_report import read_run


class GeekTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'test.csv'
        self.log = self.path.with_suffix('.log')
        self.log.write_text('0.000 GPU\n' + ''.join(
            f'{n}.500 Running Task {n}\n' for n in range(11)
        ) + '11.500 Uploading results\n12.000 GPU Score 1000\nexit 0\n')
        with self.path.open('w') as f:
            w = csv.writer(f)
            w.writerow('time,head,system_cw,target_khz,gpu_mhz,peak_mc'.split(','))
            for n in range(13):
                for half in (0, .5):
                    w.writerow([n+half, n, 500 if n % 2 else 1500, 800000, 800, 40000])

    def test_fractional_boundaries(self):
        summary, *tasks = read_run(self.path)
        self.assertEqual(len(tasks), 11)
        self.assertEqual(summary['watts'], 10)
        self.assertEqual(summary['points_per_watt'], 100)
        self.assertEqual(summary['joules'], 110)
        self.assertTrue(all(t['joules'] == 10 and t['score'] is None for t in tasks))

    def test_failure_does_not_score(self):
        self.log.write_text(self.log.read_text().replace('exit 0', 'exit 255'))
        with self.assertRaises(ValueError):
            list(read_run(self.path))

    def test_drift(self):
        self.path.write_text(self.path.read_text().replace(',800,', ',390,'))
        with self.assertRaises(ValueError):
            list(read_run(self.path))

    def test_automatic_ceiling(self):
        text = self.path.read_text().replace('target_khz', 'target_khz,ceiling_khz').replace(',800000,', ',0,800000,')
        self.path.write_text(text.replace(',800,', ',390,', 10))
        summary = next(read_run(self.path))
        self.assertEqual(summary['target_mhz'], 0)
        self.assertEqual(summary['ceiling_mhz'], 800)
        self.assertEqual((summary['min_mhz'], summary['max_mhz']), (390, 800))
        self.path.write_text(text.replace(',800,', ',925,'))
        with self.assertRaisesRegex(ValueError, 'exceeded'):
            list(read_run(self.path))

    def test_missing_record(self):
        self.path.write_text(self.path.read_text().replace(',7,500,', ',8,500,'))
        with self.assertRaises(ValueError):
            list(read_run(self.path))
