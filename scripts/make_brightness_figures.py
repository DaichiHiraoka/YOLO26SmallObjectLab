"""Detection rate per method, one bar chart per brightness (2026-11-17 cup recordings, ESPCN).

Inputs are the evaluation.json files of the four leave-one-session-out replays.
Recordings of the same brightness are pooled by frame counts. Outputs:
- fig8_bright.png / fig9_dark.png: one chart per brightness (same y axis)
- fig10_bright_dark.png: both side by side for a single slide
- brightness_detection.csv: the plotted numbers, with the per-recording ones
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("progress", ROOT / "scripts/make_progress_figures.py")
progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)
INK, INK2, MUTED, GRID = progress.INK, progress.INK2, progress.MUTED, progress.GRID
BLUE, GRAY = "#2a78d6", "#8a8984"

METHODS = [("baseline", "通常YOLO\n（拡大なし）"), ("bicubic", "通常拡大\n（bicubic x4）"),
           ("fixed", "固定超解像\n（ESPCN x4）"), ("rule", "動的倍率規則\n（ESPCN x2〜x8）"),
           ("learned", "学習による選択\n（方法を自動選択）")]
CONDITIONS = {"明るい環境": [("A", "021645_944529"), ("B", "022355_294680")],
              "暗い環境": [("A", "021829_946788"), ("B", "022205_950242")]}
LIGHTING = {"明るい環境": "天井照明あり", "暗い環境": "天井照明なし"}


def load() -> dict:
    """{brightness: {method: {"A": (tp, visible, fp, invisible), "B": ..., "計": ...}}}"""
    result: dict = {}
    for brightness, sessions in CONDITIONS.items():
        for position, session in sessions:
            path = ROOT / f"outputs/research/espcn_fold_{session}/evaluation.json"
            for group in json.loads(path.read_text(encoding="utf-8"))["groups"]:
                d, c = group["detection"], group["coverage"]
                values = (d["true_positives"], c["reviewed_visible_frames"], d["false_positives"],
                          c["reviewed_invisible_frames"])
                cell = result.setdefault(brightness, {}).setdefault(group["method"], {})
                cell[position] = values
                cell["計"] = tuple(a + b for a, b in zip(cell.get("計", (0, 0, 0, 0)), values))
    return result


def draw(plt, ax, brightness: str, data: dict) -> None:
    rates = [data[m]["計"][0] / data[m]["計"][1] for m, _ in METHODS]
    base = rates[0]
    ax.bar(range(len(METHODS)), rates, width=0.58, color=[GRAY] + [BLUE] * 4, zorder=2)
    ax.axhline(base, color=INK2, lw=1, ls=(0, (4, 3)), zorder=3)
    clear = {"facecolor": progress.SURFACE, "edgecolor": "none", "pad": 0.6}  # keep grid lines off the labels
    for i, rate in enumerate(rates):
        ax.text(i, rate + (0.037 if i else 0.012), f"{rate:.1%}", ha="center", va="bottom", fontsize=13,
                color=INK, fontweight="bold", bbox=clear, zorder=2.5)
        if i:
            ax.text(i, rate + 0.009, f"{(rate - base) * 100:+.1f}ポイント", ha="center", va="bottom",
                    fontsize=10, color=INK2, bbox=clear, zorder=2.5)
    ax.set_xticks(range(len(METHODS)), [name for _, name in METHODS], fontsize=9.5)
    ax.set_xlim(-0.5, len(METHODS) - 0.5)
    ax.set_ylim(0, 0.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("検出率（カップが見えているフレームのうち）")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(axis="both", length=0)
    ax.spines["left"].set_visible(False)
    best = max(rates)
    ax.set_title(f"{brightness}（{LIGHTING[brightness]}）：通常YOLOから最大 {(best - base) * 100:+.1f}ポイント",
                 loc="left", fontsize=13, color=INK, pad=12)


def note(brightness: str, data: dict) -> str:
    _, visible, _, invisible = data["baseline"]["計"]
    n = {p: data["baseline"][p][1] for p in "AB"}
    short = {"baseline": "通常YOLO", "bicubic": "通常拡大", "fixed": "固定超解像", "rule": "規則", "learned": "学習"}
    parts = ["／".join(f"{short[m]} {data[m][p][0] / data[m][p][1]:.0%}" for m, _ in METHODS) for p in "AB"]
    false = sum(data[m]["計"][2] for m, _ in METHODS)
    false_text = "誤検出は全方式で0件" if not false else "誤検出は" + "、".join(
        f"{short[m]}の{data[m]['計'][2]}件" for m, _ in METHODS if data[m]["計"][2]) + "だけ"
    return (f"{brightness}：見えているフレーム{visible}枚（位置A {n['A']}枚＋位置B {n['B']}枚）の合計。"
            f"{false_text}（カップのない{invisible}枚を含む{visible + invisible}枚で確認）。\n"
            f"　位置別　A：{parts[0]}　B：{parts[1]}")


COMMON = ("破線＝通常YOLOの検出率。正解枠とのIoU 0.5以上を検出とした。11/17撮影、明暗ごとにカメラ2位置×各1本。\n"
          "「学習による選択」は、評価する1本を学習に使わない交差検証。ESPCNはこの4本を含む比較で選んだため、"
          "別の映像での確認（本番撮影）が必要。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt = progress.setup_matplotlib()
    data = load()

    for brightness, name in (("明るい環境", "fig8_bright.png"), ("暗い環境", "fig9_dark.png")):
        fig, ax = plt.subplots(figsize=(9, 5.2))
        draw(plt, ax, brightness, data[brightness])
        fig.tight_layout()
        fig.text(0.01, -0.005, note(brightness, data[brightness]) + "\n" + COMMON, fontsize=8, color=INK2, va="top",
                 linespacing=1.5)
        fig.savefig(args.output / name, dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4))
    for ax, brightness in zip(axes, CONDITIONS):
        draw(plt, ax, brightness, data[brightness])
    axes[1].set_ylabel("")
    fig.tight_layout(w_pad=3)
    fig.text(0.01, -0.005, "\n".join([note(b, data[b]) for b in CONDITIONS] + [COMMON]), fontsize=8.5, color=INK2,
             va="top", linespacing=1.5)
    fig.savefig(args.output / "fig10_bright_dark.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    with (args.output / "brightness_detection.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["明るさ", "カメラ位置", "手法", "検出数", "見えているフレーム", "検出率", "通常YOLOとの差(ポイント)", "誤検出"])
        for brightness, methods in data.items():
            for position in ("A", "B", "計"):
                base = methods["baseline"][position][0] / methods["baseline"][position][1]
                for method, label in METHODS:
                    tp, visible, fp, _ = methods[method][position]
                    writer.writerow([brightness, position, label.split("\n")[0], tp, visible, f"{tp / visible:.4f}",
                                     f"{(tp / visible - base) * 100:.1f}", fp])
    print(f"written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
