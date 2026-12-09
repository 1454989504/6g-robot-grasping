"""输送带上箱装件抓取的任务级模拟。仅使用 Python 标准库。

运行 python simulate.py；运行 python simulate.py --help 查看重复次数和输出路径。
距离用 mm，速度用 mm/s，通信和计算时间用 ms。参数是课程设计假设。
"""
import argparse
import csv
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


# 四类条件等权用于压力测试。枚举四类场景不会推断真实车间的故障率。
SCENARIOS = {"正常": (False, False), "仅厂内拥塞": (True, False),
             "仅外联转星": (False, True), "厂内拥塞且外联转星": (True, True)}
MAIN = ("A 远端", "B 边缘", "C 边缘与本体")
ABLATE = ("C 去掉腕端复测", "C 去掉置信门限")
SWITCH_MS = 85.0
TOL_MM = 7.0
DEADLINE_MS = 240.0      # 初始图像到接触的最迟时刻，三种方案一律适用
ARM_MS = 45.0            # 本地执行耗时，本体闭环对三种策略相同
ARM_SD = 0.8             # 执行残差标准差
SPEED_MM_S = 320.0       # 编码器提供的名义带速，所有策略都外推其确定性位移
VELOCITY_SD = 24.0       # 带速误差或工件滑动产生的残余速度标准差
ACCEL_SD = 75.0          # 短时残余加速度标准差
Z95 = 1.96               # 正态模型下的双侧 95% 区间，工程现场需要重新校准


def make_item(rng):
    """预抽一个工件所需的全部外部随机量。策略分支绝不单独抽样。"""
    return dict(hard=rng.random() < 0.20, local_link=rng.random(),
                backhaul=rng.random(), edge_compute=rng.random(),
                cloud_compute=rng.random(), wrist_compute=rng.random(),
                vis_edge=rng.gauss(0, 1), vis_wrist=rng.gauss(0, 1),
                dv=rng.gauss(0, VELOCITY_SD), acc=rng.gauss(0, ACCEL_SD),
                arm=rng.gauss(0, ARM_SD))


def span(u, lo, hi):
    """相同均匀分位数映射到不同工况的往返时延区间。"""
    return lo + u * (hi - lo)


def link_times(x, congested, satellite):
    """输出从工位首次曝光到完整候选到达的时间，不含最后抓取动作。

    厂内无线包含上送与返回；A 还要穿过厂外网络，B 与 C 的边缘分支共用厂内链路。
    场景中的备链已切通，未计首次卫星链路获取时间。
    """
    lan = span(x["local_link"], 65, 155) if congested else span(x["local_link"], 5, 20)
    wan = span(x["backhaul"], 70, 135) if satellite else span(x["backhaul"], 22, 42)
    return (lan + wan + span(x["cloud_compute"], 12, 25),
            lan + span(x["edge_compute"], 16, 30),
            span(x["wrist_compute"], 22, 38))


def error_model(x, age_ms, stamp_ms, wrist):
    """从最新图像时间戳到接触时刻按名义带速作恒速外推。

    设真位置 p(t)=p0+(v0+dv)t+0.5*a*t²。最新图像来自 t0=stamp，
    往后 h 秒的残差位移为 dv*h + a*(t0*h + h²/2)。
    名义速度项 v0*h 在预测与真实位置中相消。定位和执行误差为独立零均值项。
    置信半宽依赖可观测的图像质量类别、年龄和预设方差，不读取真实残差。
    """
    age, stamp = age_ms / 1000, stamp_ms / 1000
    acceleration_weight = stamp * age + age * age / 2
    sigma_vision = (3.5 if x["hard"] else 1.6) if wrist else (2.2 if x["hard"] else 0.9)
    vis = x["vis_wrist"] if wrist else x["vis_edge"]
    predicted_displacement = SPEED_MM_S * age
    true_displacement = predicted_displacement + x["dv"] * age + x["acc"] * acceleration_weight
    error = vis * sigma_vision + x["arm"] + predicted_displacement - true_displacement
    sd = math.sqrt(sigma_vision ** 2 + ARM_SD ** 2 + (VELOCITY_SD * age) ** 2
                   + (ACCEL_SD * acceleration_weight) ** 2)
    return error, Z95 * sd


def evaluate(x, times, policy, wait_ms=SWITCH_MS):
    """返回分类、是否腕端复测、实际发起动作的观测年龄。

    A/B 设统一的绝对截止期。C 满足时效和置信门限才用边缘结果，必要时补拍一次。
    初图、腕部复测均依据估计姿态的一维投影决定抓取，分类时才读取实际误差。
    """
    cloud, edge, wrist_inference = times
    def judge(error, age, wrist):
        return ("成功" if abs(error) <= TOL_MM else "抓偏", wrist, age)
    if policy in MAIN[:2]:
        age = (cloud if policy == MAIN[0] else edge) + ARM_MS
        if age > DEADLINE_MS:
            return "放行", False, None
        err, _ = error_model(x, age, 0, False)
        return judge(err, age, False)
    quality_gate = policy != ABLATE[1]
    if edge <= wait_ms:
        age = edge + ARM_MS
        err, radius = error_model(x, age, 0, False)
        if age <= DEADLINE_MS and (not quality_gate or radius <= TOL_MM):
            return judge(err, age, False)
    if policy == ABLATE[0]:
        return "放行", False, None
    # 边缘早到而质量不够时立即补拍。未及时返回时在等待预算到期的一刻补拍。
    stamp = min(edge, wait_ms)
    age = wrist_inference + ARM_MS
    err, radius = error_model(x, age, stamp, True)
    if stamp + age > DEADLINE_MS or (quality_gate and radius > TOL_MM):
        return "放行", True, None
    return judge(err, age, True)


class Totals:
    """保留成功/抓偏/放行三个互斥计数；年龄分位数仅针对已发起动作。"""
    def __init__(self):
        self.counts = Counter()
        self.ages = []
        self.rechecks = 0

    def add(self, result):
        outcome, wrist, age = result
        self.counts[outcome] += 1
        self.rechecks += wrist
        if age is not None:
            self.ages.append(age)

    def row(self):
        total = sum(self.counts.values())
        assert len(self.ages) == self.counts["成功"] + self.counts["抓偏"]
        age = sorted(self.ages)
        return [total, *(self.counts[k] for k in ("成功", "抓偏", "放行")),
                *(round(1000 * self.counts[k] / total, 3) for k in ("成功", "抓偏", "放行")),
                self.rechecks, round(age[math.ceil(0.95 * len(age)) - 1], 3) if age else ""]


FIELDS = ["场景", "策略", "等待预算_ms", "总工件", "成功", "抓偏", "放行",
          "每千件成功", "每千件抓偏", "每千件放行", "腕端复测数", "执行样本年龄P95_ms"]


def write_csv(path, fields, rows):
    """UTF-8 BOM 便于直接用中文 Excel 查看。"""
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def simulate(seed, repeats, count, output):
    """在每次独立重复内对工况、策略与敏感性扫描使用共同随机数。"""
    output.mkdir(parents=True, exist_ok=True)
    totals = defaultdict(Totals)
    paired = defaultdict(list)
    for repetition in range(repeats):
        rng = random.Random(seed + repetition)
        differences = Counter()
        for _ in range(count):
            x = make_item(rng)
            for scene, conditions in SCENARIOS.items():
                times = link_times(x, *conditions)
                main_success = {}
                for policy in MAIN + ABLATE:
                    outcome = evaluate(x, times, policy)
                    totals[scene, policy, SWITCH_MS].add(outcome)
                    main_success[policy] = int(outcome[0] == "成功")
                differences[scene] += main_success[MAIN[2]] - main_success[MAIN[1]]
                for wait in (45, 65, 105, 125):
                    totals[scene, MAIN[2], wait].add(evaluate(x, times, MAIN[2], wait))
        for scene in SCENARIOS:
            paired[scene].append(1000 * differences[scene] / count)
    files = {"main.csv": [], "ablation.csv": [], "sensitivity.csv": []}
    for (scene, policy, wait), data in totals.items():
        row = [scene, policy, wait if policy not in MAIN[:2] else "", *data.row()]
        if policy in MAIN and wait == SWITCH_MS:
            files["main.csv"].append(row)
        if policy in ABLATE or (policy == MAIN[2] and wait == SWITCH_MS):
            files["ablation.csv"].append(row)
        if policy == MAIN[2]:
            files["sensitivity.csv"].append(row)
    for name, rows in files.items():
        write_csv(output / name, FIELDS, rows)
    # 配对差均值、标准误差均针对独立重复。1.96 为正态近似而非小样本 t 临界值。
    ci = []
    for scene, values in paired.items():
        mean = statistics.mean(values)
        half_width = 1.96 * statistics.stdev(values) / math.sqrt(repeats)
        ci.append([scene, round(mean, 3), round(mean-half_width, 3), round(mean+half_width, 3)])
    write_csv(output / "paired_difference.csv", ["场景", "C减B每千件成功差", "近似95%区间下界",
                                                "近似95%区间上界"], ci)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261103, help="第一组重复随机种子")
    parser.add_argument("--repeats", type=int, default=40, help="独立重复数，至少 2")
    parser.add_argument("--items", type=int, default=250, help="每次重复每工况的工件数")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/"results",
                        help="CSV 结果目录，默认脚本同目录下的 results")
    args = parser.parse_args()
    if args.repeats < 2 or args.items < 1:
        parser.error("repeats 须至少为 2，items 须为正数")
    simulate(args.seed, args.repeats, args.items, args.out)
    print(f"已写入四份 CSV，各工况各策略共 {args.repeats * args.items} 件。")
