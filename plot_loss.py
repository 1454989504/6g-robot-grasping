"""从已有消融 CSV 生成成本阈值图。此可选脚本需要 matplotlib 和中文字体。"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator


def plot_loss(results):
    with (results / "ablation.csv").open(encoding="utf-8-sig") as stream:
        rows = {r["策略"]: r for r in csv.DictReader(stream) if r["场景"] == "仅厂内拥塞"}
    # 一次放行损失取 1，每次抓偏损失 r；每千件损失是二者的线性组合。
    gated, plain = rows["C 边缘与本体"], rows["C 去掉置信门限"]
    rejects, misses = [float(gated[k]) for k in ("每千件放行", "每千件抓偏")]
    unguarded_rejects, unguarded_misses = [float(plain[k]) for k in ("每千件放行", "每千件抓偏")]
    threshold = (rejects - unguarded_rejects) / (unguarded_misses - misses)
    labels = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                                   "Source Han Sans SC", "SimSun") if name in labels), None)
    if font is None:
        raise SystemExit("请安装 Noto Sans CJK SC 或系统中文字体，重新运行此绘图脚本。")
    plt.rcParams.update({"font.family": font, "font.size": 10.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .8, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(6.1, 2.95))
    fig.subplots_adjust(left=.135, right=.96, bottom=.235, top=.93)
    x = [0, 18]
    ax.plot(x, [rejects + misses * r for r in x], color="#131313", lw=1.9,
            label="启用置信门限")
    ax.plot(x, [unguarded_rejects + unguarded_misses * r for r in x],
            linestyle=(0, (5, 3)), color="#4b4b4b", lw=1.9, label="关闭置信门限")
    y = rejects + misses * threshold
    ax.vlines(threshold, 0, y, color="#858585", lw=1.0, ls=":")
    ax.scatter([threshold], [y], s=27, c="white", edgecolor="black", zorder=5, linewidth=.9)
    ax.annotate(f"损失相等  r = {threshold:.2f}", xy=(threshold, y),
                xytext=(8.2, 331), ha="center", va="center", fontsize=9.2,
                arrowprops=dict(arrowstyle="-", color="#333333", lw=.7, shrinkB=4.3))
    ax.set(xlabel="单次抓偏损失 / 单次放行损失（r）", ylabel="每千件折合损失",
           xlim=(0, 18), ylim=(0, 425))
    ax.xaxis.set_major_locator(MultipleLocator(3))
    ax.yaxis.set_major_locator(MultipleLocator(100))
    ax.tick_params(length=3.5, pad=4, labelsize=9.5)
    ax.legend(loc="upper left", fontsize=9.4, frameon=False, handlelength=2.1,
              bbox_to_anchor=(0, 1.015))
    fig.savefig(results / "loss_tradeoff.png", dpi=330, facecolor="white")
    fig.savefig(results / "loss_tradeoff.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent/"results")
    plot_loss(parser.parse_args().results)
