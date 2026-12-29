"""Render API ratios as returned, including true zeros and undefined values."""

import plotly.graph_objects as graph
import streamlit as st

from .common import go, overview, pick, section, table
from .labels import (
    METRICS,
    OUTCOME,
    badge,
    direction,
    fraction,
    group_name,
    percent,
)

CORE = list(METRICS)[:4]
DEFAULT_SERIES = ["retention", "pair_pass", "stale_misuse"]
COLORS = [
    "#5656de",
    "#119b91",
    "#e58439",
    "#dc5975",
    "#3087c9",
    "#9764c6",
    "#6390af",
    "#39447a",
]
PALETTE = dict(zip(METRICS, COLORS))
OUTCOME_COLORS = dict(
    zip(
        OUTCOME,
        [
            "#5758df",
            "#fa9962",
            "#26b8ac",
            "#bf6ed3",
            "#ec6478",
            "#5c8da8",
            "#cc9653",
            "#8a96b1",
            "#7e58af",
        ],
    )
)
FONT = 'Inter, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif'
DIMENSIONS = {
    "task": "任务类型",
    "length": "对话长度",
    "checkpoint": "检查点",
    "evidence": "证据可见性",
}


def cards(metrics):
    main, aux = [], []
    for name, (label, _) in METRICS.items():
        metric = metrics.get(name)
        value, counts = percent(metric), fraction(metric)
        title = f"<b>{label}</b>"
        key = f'<div class="name">{name}</div>'
        result = f'<div class="spread"><span class="big">{value}</span><span class="muted">{counts}</span></div>'
        if name in CORE:
            color = PALETTE[name]
            width = (metric.get("rate") or 0) * 100 if metric else 0
            trend = (
                f'<span class="trend" style="color:{color}">{direction(name)}</span>'
            )
            main.append(f"""<div class="metric"><div class="spread">{title}{trend}</div>{key}{result}
                <div class="bar"><div style="background:{color};width:{width}%"></div></div></div>""")
        else:
            aux.append(f"<div>{title} ↑{key}{result}</div>")
    st.html('<div class="grid">' + "".join(main) + "</div>")
    st.html('<div class="aux">' + "".join(aux) + "</div>")


def definitions():
    with st.expander("指标说明与统计范围"):
        st.write(
            "上排为四项核心指标，下排为辅助指标。↑ 越高越好，↓ 越低越好。分母为零显示 N/A，缺失值不按零处理。"
        )
        table(
            ["指标", "方向", "分子 / 分母"],
            [
                [f"{label}<small>{key}</small>", direction(key), expr]
                for key, (label, expr) in METRICS.items()
            ],
        )
        st.caption(
            "前六项只统计有效作答，先汇总分子与分母再相除。虚构信息按断言计，其余五项按检查点 × 受检字段计。"
            "格式错误、拒答、输出截断、请求失败或受阻均保留在覆盖率与配对分母。"
        )


def groups_chart(key, groups, names):
    figure = graph.Figure()
    labels = [group_name(key, k) for k in groups]
    for name in names:
        metrics = [report["metrics"].get(name) for report in groups.values()]
        values = [metric.get("rate") if metric else None for metric in metrics]
        # A zero can be hovered and remains distinct from an undefined bar.
        figure.add_bar(
            name=METRICS[name][0],
            x=labels,
            y=values,
            marker_color=PALETTE[name],
            marker_cornerradius=4,
            customdata=[
                [percent(m), fraction(m), report["planned"]]
                for m, report in zip(metrics, groups.values())
            ],
            hovertemplate=(
                "%{x} · " + METRICS[name][0] + "<br>%{customdata[0]}　%{customdata[1]}"
                "<br>%{customdata[2]} 次计划检查<extra></extra>"
            ),
            text=[percent(m) if v == 0 else "" for m, v in zip(metrics, values)],
            textposition="outside",
            textfont_size=11,
        )
    figure.update_layout(
        height=245,
        margin={"t": 10, "b": 0, "l": 44, "r": 4},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": FONT, "color": "#677690", "size": 12},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.16, "x": 0, "font_size": 12},
        bargap=0.35,
        bargroupgap=0.12,
        yaxis={
            "range": [0, 1.03],
            "tickformat": ".0%",
            "dtick": 0.25,
            "ticks": "outside",
            "tickcolor": "white",
            "automargin": True,
            "gridcolor": "#e8ecf4",
            "zerolinecolor": "#e1e6f0",
            "fixedrange": True,
        },
        xaxis={
            "type": "category",
            "showgrid": False,
            "fixedrange": True,
            "automargin": True,
        },
    )
    return figure


def distribution(summary, run_id):
    section("作答分布", extra=badge(f"{summary['planned']} 次检查", "gray"))
    outcomes = summary["outcomes"]
    labels = [OUTCOME[k] for k in outcomes]
    colors = [OUTCOME_COLORS[k] for k in outcomes]
    figure = graph.Figure(
        graph.Pie(
            labels=labels,
            values=list(outcomes.values()),
            hole=0.76,
            sort=False,
            direction="clockwise",
            textinfo="none",
            marker={"colors": colors, "line": {"color": "white", "width": 2}},
            hovertemplate="%{label} %{value} 次 · %{percent}<extra></extra>",
        )
    )
    errors = summary["planned"] - outcomes.get("correct", 0)
    figure.update_layout(
        annotations=[
            {
                "text": f"<b>{errors}</b>",
                "font_size": 26,
                "y": 0.56,
                "showarrow": False,
            },
            {
                "text": "未通过",
                "font_size": 12,
                "font_color": "#65738e",
                "y": 0.34,
                "showarrow": False,
            },
        ],
        font={"family": FONT, "color": "#1c2842"},
        showlegend=False,
        height=194,
        margin={"l": 0, "r": 0, "t": 3, "b": 3},
        paper_bgcolor="white",
    )
    st.plotly_chart(figure, theme=None, config={"displayModeBar": False})
    legend = "".join(
        f'<div class="legend"><i style="background:{color}"></i>{label}<b>{count}</b></div>'
        for color, label, count in zip(colors, labels, outcomes.values())
    )
    invalid = summary["planned"] - summary["valid"]
    note = (
        f"无效作答 {invalid} 次，已计入未通过" if invalid else "所有检查均获得有效作答"
    )
    st.html(legend + f'<div class="muted">{note}</div>')
    if st.button(
        "回放错误" if errors else "查看 Trace",
        width="stretch",
        icon=":material/arrow_forward:",
        icon_position="right",
    ):
        go("trace", run_id)


def breakdown(analysis, summary):
    section("分组表现")
    key = (
        st.segmented_control(
            "分组维度",
            list(DIMENSIONS),
            format_func=DIMENSIONS.get,
            default="task",
            label_visibility="collapsed",
            width="stretch",
        )
        or "task"
    )
    groups = summary["by_evidence"] if key == "evidence" else analysis["groups"][key]
    if key == "length":
        groups = dict(sorted(groups.items(), key=lambda p: int(p[0])))
    names = st.session_state.get("series", DEFAULT_SERIES)
    ratios = [
        (group["metrics"].get(m) or {}).get("rate")
        for group in groups.values()
        for m in names
    ]
    if not names:
        st.info("展开下方明细，至少选择一项指标。")
    elif all(v is None for v in ratios):
        st.info("当前所选指标均无可用比率，请查看分组明细中的分母与缺失情况。")
    else:
        st.plotly_chart(
            groups_chart(key, groups, names),
            theme=None,
            config={"displayModeBar": False, "scrollZoom": False},
        )
        if None in ratios:
            st.caption(
                "空柱位表示 N/A 或数据缺失，零值单独标出。展开下方明细可核对计数。"
            )
    if key == "evidence":
        st.caption(
            "按对分组。一侧检查受阻时整对归为受阻，否则任一侧有标注证据被截去即归为截断。"
        )
    with st.expander("选择图表指标与查看分组明细"):
        st.multiselect(
            "图表指标（最多四项）",
            list(METRICS),
            format_func=lambda k: METRICS[k][0],
            max_selections=4,
            default=DEFAULT_SERIES,
            key="series",
        )
        table(
            ["分组", "检查次数", *[METRICS[m][0] for m in METRICS]],
            [
                [
                    group_name(key, k),
                    str(report["planned"]),
                    *[
                        f"{percent(report['metrics'].get(m))}<small>{fraction(report['metrics'].get(m))}</small>"
                        for m in METRICS
                    ],
                ]
                for k, report in groups.items()
            ],
        )
        st.caption("点击图例切换显示，悬停可查看计数。")


def dashboard(api, runs):
    job = pick(runs, "board")
    key = job["run_id"]
    report = api.request(f"/runs/{key}/summary")
    analysis = api.request(f"/runs/{key}/analysis")
    summary = report["summary"]
    overview(job, summary)
    cards(summary["metrics"])
    left, right = st.columns([2.1, 1])
    with left, st.container(key="box_groups"):
        breakdown(analysis, summary)
    with right, st.container(key="box_donut"):
        distribution(summary, key)
    definitions()
    with st.expander("运行信息与调用异常"):
        st.json(
            {
                "conditions_id": report["conditions_id"],
                "plan": job["plan"],
                **{
                    k: summary[k]
                    for k in (
                        "eval_version",
                        "usage",
                        "calls",
                        "retries",
                        "call_errors",
                        "outcomes",
                    )
                },
            }
        )
