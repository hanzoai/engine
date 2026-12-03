"""CPU reference for merging independent attention stripes."""
import math
import random
import unittest


def stripe(scores, values):
    if not scores or len(scores) != len(values):
        raise ValueError("invalid stripe")
    width = len(values[0])
    if not width or any(len(row) != width for row in values):
        raise ValueError("invalid value shape")
    maximum = max(scores)
    weights = [math.exp(s - maximum) for s in scores]
    return maximum, math.fsum(weights), [
        math.fsum(w * v[j] for w, v in zip(weights, values)) for j in range(width)]


def merge(parts):
    if not parts:
        raise ValueError("no visible keys")
    maximum = max(p[0] for p in parts)
    scales = [math.exp(p[0] - maximum) for p in parts]
    denom = math.fsum(s * p[1] for s, p in zip(scales, parts))
    return [math.fsum(s * p[2][j] for s, p in zip(scales, parts)) / denom
            for j in range(len(parts[0][2]))]


def reference(scores, values):
    m = max(scores)
    w = [math.exp(x - m) for x in scores]
    return [math.fsum(a * v[j] for a, v in zip(w, values)) / math.fsum(w)
            for j in range(len(values[0]))]


class OracleTests(unittest.TestCase):
    def test_stripes(self):
        rng = random.Random(17)
        for n in (1, 31, 32, 33, 1023, 1024, 1025, 8193):
            scores = [rng.uniform(-1000, 1000) for _ in range(n)]
            values = [[rng.uniform(-2, 2) for _ in range(8)] for _ in scores]
            expected = reference(scores, values)
            for size in (16, 32, 128, 512):
                got = merge([stripe(scores[i:i+size], values[i:i+size])
                             for i in range(0, n, size)])
                for a, b in zip(expected, got):
                    self.assertAlmostEqual(a, b, places=12)

    def test_large_logits(self):
        self.assertEqual(merge([stripe([10000], [[2]]), stripe([-10000], [[9]])]), [2.0])


if __name__ == "__main__":
    unittest.main()
