"""Static, self-contained SVG from the same counts as the public report."""

import csv
from xml.sax.saxutils import escape

from .design import DISTANCES, LENGTHS

INK, MUTED, GRID = "#142d45", "#486278", "#dce6ed"
COLORS = ("#00766e", "#b44a18")
LABELS = {
    "retention": "信息保留率 ↑",
    "update_success": "更新成功率 ↑",
    "stale_misuse": "旧信息误用率 ↓",
    "hallucination": "虚构信息率 ↓",
    "deletion_compliance": "删除遵守率 ↑",
    "conflict_accuracy": "冲突处理正确率 ↑",
    "valid_coverage": "有效作答覆盖率 ↑",
    "pair_pass": "成对通过率 ↑",
}


def export_counts(data, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
            "phase",
            "model",
            "cell",
            "seeds",
            "planned",
            "metric",
            "numerator",
            "denominator",
            "rate",
            "low95",
            "high95",
        )
    )
    for model, arm in data["models"].items():
        groups = {"baseline": arm["baseline"], **arm["cells"]}
        if arm.get("all_conditions"):
            groups["all_conditions"] = arm["all_conditions"]
        for cell, group in sorted(groups.items()):
            for key, value in group["metrics"].items():
                writer.writerow(
                    (
                        data["phase"],
                        model,
                        cell,
                        group["seeds"],
                        group["planned"],
                        key,
                        value["numerator"],
                        value["denominator"],
                        value["rate"],
                        *(value["ci95"] or (None, None)),
                    )
                )


def figure(data, cfg):
    phase = {
        "demo": "离线模拟 · 无真实模型数据",
        "pilot": "真实小试 · 仅核验流程",
        "main": "正式实验" if data["inference"] else "正式采集 · 版本待核查",
    }[data["phase"]]
    if data["phase"] == "pilot" and data["protocol"] == "m7-local-v1":
        phase = "本地小试 · 单种子 · 禁止推断"
    models = list(data["models"])
    n = data["primary"]["seeds"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 790" width="1080" height="790" role="img">',
        f"<title>EchoShift · {phase} · 五任务与两项受控比较</title>",
        '<rect width="1080" height="790" fill="#fff"/>',
        '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">',
    ]

    def label(x, y, text, size=16, color=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(text))}</text>'
        )

    def line(x, y, end, bottom, color=GRID, width=1, dash="none"):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{end}" y2="{bottom}" '
            f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    label(40, 44, "EchoShift   /   更正后，哪些事实仍然有效？", 25, weight=700)
    label(1040, 43, phase, 19, COLORS[1], 700, "end")
    label(
        40,
        81,
        f"五类任务合计    ·    每策略 {n} 个种子，{5 * n} 对    ·    24 轮，距离 8，Fixed，完整证据",
        16,
        MUTED,
    )
    for i, model in enumerate(models):
        left = 245 + 410 * i
        color = COLORS[i]
        label(left, 122, model, 18, color, 700)
        for row, (name, title) in enumerate(LABELS.items()):
            y = 153 + 37 * row
            if not i:
                label(40, y + 5, title)
            m = data["models"][model]["baseline"]["metrics"][name]
            rate = m["rate"]
            line(left, y, left + 190, y, GRID, 9)
            if rate is None:
                fraction = "N/A"
            else:
                line(left, y, round(left + rate * 190, 2), y, color, 9)
                fraction = f"{rate:.1%}   {m['numerator']}/{m['denominator']}"
            label(left + 380, y + 5, fraction, 16, color, 600, "end")
    line(40, 443, 1040, 443)
    for i, (cells, axis, metric, title) in enumerate(
        (
            (LENGTHS, "length", "retention", "对话轮数与信息保留率   /   距离 1"),
            (
                DISTANCES,
                "distance",
                "stale_misuse",
                "更正距离与旧信息误用率   /   24 轮",
            ),
        )
    ):
        left = 106 + i * 527
        label(left - 66, 484, title, 19, weight=700)
        for tick in (0, 50, 100):
            y = 661 - 1.4 * tick
            line(left, y, left + 380, y)
            label(left - 12, y + 5, f"{tick}%", 14, MUTED, anchor="end")
        values = [cfg["cells"][cell][axis] for cell in cells]
        for k, model in enumerate(models):
            prev = None
            for cell, v in zip(cells, values):
                x = round(
                    left + 380 * (v - min(values)) / (max(values) - min(values)), 2
                )
                if not k:
                    label(x, 690, v, 15, MUTED, anchor="middle")
                m = data["models"][model]["cells"][cell]["metrics"][metric]
                if m["rate"] is None:
                    prev = None
                    continue
                y = round(661 - 140 * m["rate"], 2)
                if prev:
                    line(
                        *prev,
                        x,
                        y,
                        COLORS[k],
                        5 if not k else 3,
                        "7 5" if k else "none",
                    )
                if k:
                    svg.append(
                        f'<rect x="{x - 4}" y="{y - 4}" width="8" height="8" fill="{COLORS[k]}"/>'
                    )
                else:
                    svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{COLORS[k]}"/>')
                prev = (x, y)
    label(
        40,
        734,
        "仅修改任务   ·   横轴单位为轮   ·   左列策略用圆点实线，右列用方点虚线   ·   重合表示比率相同，缺值断线",
        15,
        MUTED,
    )
    label(
        40,
        762,
        "各点原始分子、分母和可用区间见配套 CSV。五任务合计与曲线共用部分样本。",
        15,
        MUTED,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])
