"""Run with python3 -B -m unittest in this directory. No device needed."""
import unittest

from report import summarize, validate


def sample(i, elapsed, work, watts):
    return dict(workers=12, round=1, level=6, khz=1920000, min_khz=1920000,
                max_khz=1920000, head=20+i, second=i, seconds=elapsed, cores=11.9,
                gflop=work, system_w=watts, peak_c=50)


class CurveTest(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(0, 1.1, 330, 15), sample(1, .9, 180, 10)]

    def test_interval_jitter(self):
        self.assertIsNone(validate(self.rows, 2))
        result = summarize(self.rows)
        self.assertEqual(result['gflops'], 255)
        self.assertEqual(result['watts'], 12.5)
        self.assertEqual(result['efficiency'], 20.4)

    def test_bad_windows(self):
        self.assertIsNotNone(validate(self.rows, 3))
        for k, v in [('head', 22), ('level', 2), ('min_khz', 0), ('cores', 4),
                     ('system_w', 0), ('gflop', 0), ('seconds', 2)]:
            with self.subTest(k):
                self.assertIsNotNone(validate([self.rows[0], dict(self.rows[1], **{k: v})], 2))

    def test_gpu_floor(self):
        rows = [dict(r, workers=-1, khz=300000, min_khz=390000, max_khz=390000)
                for r in self.rows]
        self.assertEqual(validate(rows, 2), 'frequency drift')
        self.assertIsNone(validate([dict(r, khz=390000) for r in rows], 2))
