"""Typeset figure 7 using sealed scores; no inference, fit or model selection."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def render():
    folder = Path(__file__).resolve().parent / "case_data"
    source = pd.read_csv(folder / "figures" / "07_ablation.csv")
    scores = pd.read_csv(folder / "ledger" / "shadow_groups.csv")
    models = source.model.unique()
    groups = ["A", "V", "H", "H7", "HD"]
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "pdf.fonttype": 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.25), layout="constrained")
    for model in models:
        series = source[(source.model == model) & source.step.notna()]
        assert len(series) == 300
        ax.semilogy(series.step, series.loss, label=model)
    ax.set(title="开发组 A 固定训练预算", xlabel="参数更新次数", ylabel="训练目标（对数轴）")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    rows = scores.set_index(["model", "group"]).loc[pd.MultiIndex.from_product([models, groups])]
    values = rows.false_positive / rows.passable
    bx.imshow(values.to_numpy().reshape(len(models), len(groups)), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, m in enumerate(models):
        for j, g in enumerate(groups):
            cell = rows.loc[m, g]
            bx.text(j, i, f"{cell.false_positive}/{cell.passable}", ha="center", va="center",
                    color="white" if values.loc[m, g] > 0.55 else "black")
    bx.set(xticks=range(len(groups)), xticklabels=groups, yticks=range(len(models)), yticklabels=models,
           title="B1 实际驶出车辆中曾经误报的车数 / 驶出车数", xlabel="整车分组，非独立外场样本")
    fig.suptitle("4G-0 | 学习消融与冻结影子评估（不下发动作）")
    for ext in ["pdf", "png"]:
        fig.savefig(folder / "figures" / f"07_ablation_print.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    render()
