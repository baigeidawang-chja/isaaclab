"""synthetic_offline，F 组。预期值由本文件的显式接收时刻、上一拍包和拍号计算。"""
import math
import unittest

from flow4h.history import FIELDS, History


SCOPE = ("v", "outbound", "run-1")
ZERO = (0.,) * 4
UNIT = 2 * math.pi / 600


def sample(k):
    t = k / 20
    return (9.81, k) + sum(((v, t, t, 1, 1) for v in (1, 2, 3, 4)), ())


def prefix(n):
    h = History(SCOPE)
    for k in range(n):
        # 以上一拍拍号作为协议档值，便于检查错拍和窗口边界。
        packet = None if k == 0 else ((k - 1) * UNIT,) * 4
        h.append(SCOPE, k, sample(k), packet)
    return h


class FHistory(unittest.TestCase):
    def test_layout_and_age(self):
        h = prefix(1)
        self.assertEqual(h.rows[0][23:], (0.,) * 8)
        rx = (19.62, -.25,
              4, .01, .025, 1, 1,
              2, 0., 0., 1, 0,
              99, 0., 0., 0, 0,
              -8, .04, .05, 1, 1)
        row = h.append(SCOPE, 1, rx, tuple(v * UNIT for v in (128, -256, 64, -32)))
        expected = (2, -.25,
                    .5, .20, .125, 1, 1,
                    .25, .25, .25, 1, 0,
                    0, 0, 0, 0, 0,
                    -1, .05, 0, 1, 1,
                    1, 16 * UNIT, -32 * UNIT, 8 * UNIT, -4 * UNIT, 1, 1, 1, 1)
        self.assertEqual(len(row), 31)
        self.assertEqual(len(FIELDS), 31)
        self.assertEqual(FIELDS[12], "rear_left_encoder/8")
        self.assertEqual(FIELDS[26], "rear_right_prev_sent/8")
        self.assertEqual(FIELDS[29], "rear_left_prev_valid")
        for name, actual, target in zip(FIELDS, row, expected):
            self.assertAlmostEqual(actual, target, msg=name)

    def test_gap_duplicate_and_foreign_scope(self):
        h = prefix(2)
        for scope in (("other", SCOPE[1], SCOPE[2]), ("v", "other", SCOPE[2]),
                      ("v", "outbound", "other")):
            with self.assertRaises(ValueError):
                h.append(scope, 2, sample(2), ZERO)
        for k in (3, 1, 0, 2.0):
            with self.assertRaises(ValueError):
                h.append(SCOPE, k, sample(2), ZERO)
        with self.assertRaises(ValueError):
            h.append(SCOPE, 2, None, ZERO)
        self.assertEqual(len(h.rows), 2)

    def test_bad_inputs_are_atomic(self):
        h = prefix(1)
        rx = sample(1)
        malformed = (rx[:-1], rx + (0,), (math.nan,) + rx[1:],
                     rx[:-1] + (2,), rx[:-5] + (4, .04, .06, 1, 1),
                     rx[:-5] + (4, .05, .04, 1, 1), rx[:-5] + (4, -.01, 0, 1, 1))
        for bad in malformed:
            with self.assertRaises(ValueError):
                h.append(SCOPE, 1, bad, ZERO)
        for bad in ((1, 2, 3), (0, 0, 0, math.inf), (0, 0, 0, True)):
            with self.assertRaises(ValueError):
                h.append(SCOPE, 1, rx, bad)
        # RR 出错时，FL 的更新也不得提交。
        self.assertEqual(h.append(SCOPE, 1, rx, ZERO)[23:], ZERO + (1.,) * 4)
        self.assertEqual(len(h.rows), 2)

    def test_cache_and_watermarks(self):
        h = prefix(1)
        h.append(SCOPE, 1, sample(1)[:-5] + (4, .01, .05, 1, 1), ZERO)
        for wheel in ((4, .01, .05, 1, 1), (4, .005, .08, 1, 1),
                      (4, .02, .04, 1, 1), (5, .01, .05, 1, 0)):
            with self.assertRaises(ValueError):
                h.append(SCOPE, 2, sample(2)[:-5] + wheel, ZERO)
        h.append(SCOPE, 2, sample(2)[:-5] + (0,) * 5, ZERO)
        with self.assertRaises(ValueError):
            h.append(SCOPE, 3, sample(3)[:-5] + (4, .01, .05, 1, 1), ZERO)

    def test_cache_age_limit(self):
        h = prefix(1)
        for k in range(1, 5):
            row = h.append(SCOPE, k, sample(k)[:-5] + (4, 0., 0., 1, 0), ZERO)
            self.assertAlmostEqual(row[18], k / 4)
            self.assertEqual(row[20:23], (1, 0, 1))
        with self.assertRaises(ValueError):
            h.append(SCOPE, 5, sample(5)[:-5] + (4, 0., 0., 1, 0), ZERO)

    def test_unknown_is_not_a_zero_packet(self):
        h = History(SCOPE)
        with self.assertRaises(ValueError):
            h.append(SCOPE, 0, sample(0), ZERO)
        for k in range(100):
            h.append(SCOPE, k, sample(k), None if k in (0, 78) else ZERO)
        self.assertEqual(h.rows[78][23:], (0,) * 8)
        self.assertEqual(h.rows[79][23:], ZERO + (1,) * 4)
        self.assertFalse(h.ready(40))
        with self.assertRaises(ValueError):
            h.call(40, True)

    def test_early_boundary(self):
        h = prefix(99)
        self.assertFalse(h.ready(40))
        with self.assertRaises(ValueError):
            h.early(40)
        h.append(SCOPE, 99, sample(99), ZERO)
        self.assertFalse(h.ready(39))
        self.assertTrue(h.ready(40))
        self.assertEqual(h.early(40)[0][27], .9)
        self.assertEqual(h.call(40, True)[0][0][1], 60)

    def test_context_and_long_wait(self):
        h = prefix(160)
        self.assertFalse(h.ready(101))
        with self.assertRaises(ValueError):
            h.call(101, True)
        h.append(SCOPE, 160, sample(160), (159 * UNIT,) * 4)
        early = h.early(101)
        self.assertEqual(len(early), 10)
        for j, row in enumerate(early):
            self.assertEqual(len(row), 31)
            self.assertEqual(row[1], 65.5 + 10 * j)
            self.assertAlmostEqual(row[23], (64.5 + 10 * j) * UNIT / 8)
        for k in range(161, 801):
            h.append(SCOPE, k, sample(k), ZERO)
        self.assertEqual(early, h.early(101))
        x, full, anchor = h.call(101, True)
        self.assertEqual((len(x), len(full), anchor), (40, 801, 101))
        self.assertEqual(x, full[-40:])
        self.assertEqual([r[1] for r in x], list(range(761, 801)))
        row = h.append(SCOPE, 801, sample(801), ZERO)
        self.assertEqual(h.call(101, False), ((row,), None, 101))
        self.assertEqual(len(full), 801)
