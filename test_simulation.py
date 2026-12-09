"""标准库自检。从本目录运行 python test_simulation.py -v，约一秒。"""
import csv
import math
import random
import tempfile
import unittest
from pathlib import Path

import simulate as sim


class ModelChecks(unittest.TestCase):
    def test_random_pairing_and_policy_order(self):
        """同种子抽样一致，策略调用顺序不改外生量、抽样器状态或各策略结果。"""
        seq1, seq2 = random.Random(42), random.Random(42)
        items1 = [sim.make_item(seq1) for _ in range(50)]
        self.assertEqual(items1, [sim.make_item(seq2) for _ in range(50)])
        self.assertNotEqual(items1[0], sim.make_item(random.Random(43)))
        before = seq1.getstate()
        for x in items1:
            saved = x.copy()
            times = sim.link_times(x, True, False)
            outcomes = {p: sim.evaluate(x, times, p) for p in sim.MAIN + sim.ABLATE}
            reversed_outcomes = {p: sim.evaluate(x, times, p) for p in reversed(sim.MAIN + sim.ABLATE)}
            self.assertEqual(outcomes, reversed_outcomes)
            self.assertEqual(x, saved)
        self.assertEqual(seq1.getstate(), before)

    def test_backhaul_isolation_and_monotone_deadlines(self):
        """转星使远端候选更晚，并保留既有超时。厂内分支的时间和结果逐件保持一致。"""
        rng = random.Random(106)
        for _ in range(400):
            x = sim.make_item(rng)
            for congested in (False, True):
                base = sim.link_times(x, congested, False)
                backup = sim.link_times(x, congested, True)
                self.assertGreater(backup[0], base[0])
                self.assertEqual(base[1:], backup[1:])
                if sim.evaluate(x, base, sim.MAIN[0])[0] == "放行":
                    self.assertEqual(sim.evaluate(x, backup, sim.MAIN[0])[0], "放行")
                for p in sim.MAIN[1:] + sim.ABLATE:
                    self.assertEqual(sim.evaluate(x, base, p), sim.evaluate(x, backup, p))
            for satellite in (False, True):
                base = sim.link_times(x, False, satellite)
                busy = sim.link_times(x, True, satellite)
                self.assertGreater(busy[0], base[0])
                self.assertGreater(busy[1], base[1])
                self.assertEqual(busy[2], base[2])

    def test_wrist_refresh_and_ablations(self):
        """显式构造等候超时、低质量、窗口到期条件，核对腕端重测、拒抓和两种消融。"""
        x = sim.make_item(random.Random(42))
        x.update(hard=False, arm=0., dv=0., acc=0., vis_edge=0., vis_wrist=0.)
        times = (100., 100., 30.)
        self.assertEqual(sim.evaluate(x, times, sim.MAIN[2]), ("成功", True, 75.))
        self.assertEqual(sim.evaluate(x, times, sim.ABLATE[0]), ("放行", False, None))
        x["hard"] = True
        self.assertEqual(sim.evaluate(x, times, sim.MAIN[2]), ("放行", True, None))
        self.assertEqual(sim.evaluate(x, times, sim.ABLATE[1]), ("成功", True, 75.))
        self.assertEqual(sim.evaluate(x, (100., 100., 150.), sim.ABLATE[1]), ("放行", True, None))
        cutoff = sim.DEADLINE_MS - sim.ARM_MS
        self.assertEqual(sim.evaluate(x, (cutoff, 100., 30.), sim.MAIN[0])[0], "成功")
        self.assertEqual(sim.evaluate(x, (cutoff + .001, 100., 30.), sim.MAIN[0])[0], "放行")

    def test_motion_residual_and_uncertainty(self):
        """用多项式两时刻位置差单独重算残差。门限不读取实际误差。"""
        x = sim.make_item(random.Random(67))
        x.update(hard=False, dv=11., acc=3., vis_wrist=.5, arm=.2)
        t0, h = .085, .075
        pos = lambda t: (320. + 11.) * t + .5 * 3. * t ** 2
        expected_error = .5 * 1.6 + .2 + 320. * h - (pos(t0+h) - pos(t0))
        error, half = sim.error_model(x, 75., 85., True)
        self.assertAlmostEqual(error, expected_error, places=11)
        x.update(dv=-120., acc=300., arm=-8., vis_wrist=-7.)
        changed_error, unchanged_half = sim.error_model(x, 75., 85., True)
        self.assertNotAlmostEqual(changed_error, error)
        self.assertEqual(unchanged_half, half)
        self.assertGreater(sim.error_model(x, 150., 85., True)[1], half)

    def test_gaussian_predictive_coverage(self):
        """独立种子实抽两组误差，检验普通顶视与难件腕视两种情形的区间覆盖率。"""
        cases = [(123, 110., 0., False, False), (124, 80., 85., True, True)]
        n = 20000
        # 95% 覆盖率的四倍二项抽样标准误约为 0.0062。仅校验所设随机模型。
        margin = 4 * math.sqrt(.95 * .05 / n)
        for seed, age, stamp, wrist, hard in cases:
            rng, inside = random.Random(seed), 0
            for _ in range(n):
                x = sim.make_item(rng)
                x["hard"] = hard
                error, half = sim.error_model(x, age, stamp, wrist)
                inside += abs(error) <= half
            with self.subTest(wrist=wrist):
                self.assertLess(abs(inside/n - .95), margin)

    def test_default_outputs_and_conservation(self):
        """复算默认参数，逐行核对交付 CSV、三个互斥计数、共同分母与关键输出行数。"""
        def read_rows(path):
            with path.open(encoding="utf-8-sig", newline="") as src:
                return list(csv.DictReader(src))
        reference = Path(__file__).resolve().parent / "results"
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            sim.simulate(20261103, 40, 250, out)
            sizes = {"main.csv": 12, "ablation.csv": 12, "sensitivity.csv": 20, "paired_difference.csv": 4}
            for filename, expected_n in sizes.items():
                actual = read_rows(out / filename)
                self.assertEqual(len(actual), expected_n)
                self.assertEqual(actual, read_rows(reference / filename))
                if filename == "paired_difference.csv":
                    continue
                for row in actual:
                    total = int(row["总工件"])
                    self.assertEqual(total, 10000)
                    self.assertEqual(sum(int(row[k]) for k in ("成功", "抓偏", "放行")), total)
                    for k in ("成功", "抓偏", "放行"):
                        self.assertAlmostEqual(float(row["每千件" + k]), 1000 * int(row[k]) / total)


if __name__ == "__main__":
    unittest.main()
