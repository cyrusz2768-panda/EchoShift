"""Session history, condition-aware comparisons and private exports."""

import streamlit as st

from .client import ServiceError
from .common import ACTIVE, empty, go, origin, section, state_badge, table
from .labels import (
    CHECKS,
    LOWER,
    METRICS,
    STATUS,
    TASKS,
    badge,
    direction,
    fraction,
    percent,
    safe,
    source,
    title,
)
from .workbench import watch

# Keep exports on this session's WebSocket. A shared Streamlit media URL would
# allow downloads without consulting M5. The component code is always static.
_send_file = st.components.v2.component(
    "private_export",
    js="""
export default function({data, parentElement}) {
    const link = document.createElement("a");
    const url = URL.createObjectURL(new Blob([data.body], {type:"application/json"}));
    link.href = url;
    link.download = data.name;
    link.textContent = "下载未开始？点击保存 " + data.name;
    link.style.cssText = "font-size:13px;color:#4546ce;overflow-wrap:anywhere";
    parentElement.replaceChildren(link);
    link.click();
    return () => URL.revokeObjectURL(url);
}
""",
)


def dismiss_delete():
    st.session_state.pop("delete_target", None)


@st.dialog("删除实验", on_dismiss=dismiss_delete)
def confirm_delete(api, job):
    key = job["run_id"]
    st.write("将永久删除该实验的配置、结果、逐轮回答和 Trace。已下载的副本仍会保留。")
    st.code(key, language=None)
    st.caption(title(job))
    if job["status"] in ACTIVE:
        st.warning("任务尚未结束，删除无法撤回已发出的请求。")
    left, right = st.columns(2)
    if left.button("保留实验", width="stretch"):
        dismiss_delete()
        st.rerun()
    if right.button(
        "确认永久删除", key="confirm_" + key, type="primary", width="stretch"
    ):
        try:
            api.request("/runs/" + key, method="DELETE")
        except ServiceError as exc:
            st.error(str(exc))
            return
        dismiss_delete()
        st.session_state.notice = f"已删除实验 {key[:8]}"
        st.rerun()


def plan_info(job):
    plan = job["plan"]
    return {
        "模型": source(job),
        "模式": plan["mode"].title(),
        "任务": "、".join(TASKS[t] for t in plan["tasks"]),
        "种子": ", ".join(map(str, plan["seeds"])),
        "长度": ", ".join(map(str, plan["lengths"])),
        "距离": ", ".join(map(str, plan["distances"])),
        "检查点": "、".join(CHECKS[c] for c in plan["checkpoints"]),
        "上下文": str(plan["context_turns"] or "完整"),
    }


def details(api, job):
    key = job["run_id"]
    with st.container(key="box_details"):
        section("实验详情", extra=origin(job))
        if job["status"] in ACTIVE:
            watch(api, key)
        elif job["status"] == "failed":
            st.error(
                "服务重启中断实验（interrupted）"
                if job["error"] == "interrupted"
                else "执行或存储失败（execution_failed）"
            )
        elif job["status"] == "cancelled":
            st.caption("任务已取消，部分结果已清理。")
        plan = plan_info(job)
        st.html(
            '<div class="runline">'
            + "".join(
                f"<span>{k} <strong>{safe(v)}</strong></span>"
                for k, v in plan.items()
                if k != "模型"
            )
            + "</div>"
        )
        report = {}
        if job["status"] == "succeeded":
            report = api.request(f"/runs/{key}/summary")
            summary = report["summary"]
            st.html(f"""<div class="runline"><span>实际调用 / 预算 <strong>{summary["calls"]} / {job["call_budget"]}</strong></span>
                <span>有效作答 <strong>{summary["valid"]} / {summary["planned"]}</strong></span>
                <span>成对通过率 <strong>{percent(summary["metrics"]["pair_pass"])}</strong></span></div>""")
        with st.expander("完整计划与运行信息"):
            st.json(
                {
                    **job,
                    **(
                        {
                            "conditions_id": report["conditions_id"],
                            "usage": summary["usage"],
                            "call_errors": summary["call_errors"],
                        }
                        if report
                        else {}
                    ),
                }
            )
        kind = None
        with st.container(horizontal=True, vertical_alignment="center"):
            if report:
                if st.button("查看结果", icon=":material/monitoring:", type="primary"):
                    go("board", key)
                if st.button("回放 Trace", icon=":material/account_tree:"):
                    go("trace", key)
                if st.button("下载结果", icon=":material/download:"):
                    kind = "results"
                if st.button("下载 Trace", icon=":material/download:"):
                    kind = "trace"
            if st.button("删除实验", key="delete_" + key, icon=":material/delete:"):
                st.session_state.delete_target = key
        if st.session_state.get("delete_target") == key:
            confirm_delete(api, job)
        if kind:
            with st.spinner("正在向服务请求导出文件…"):
                _send_file(
                    data={"body": api.export(key, kind), "name": f"{key}.{kind}.json"},
                    key=f"file_{key}_{kind}",
                )


def input_match(a, b):
    """Check request alignment AND actual message equality, including blocked calls."""
    left, right = [{p["request_id"]: p["input_id"] for p in group} for group in (a, b)]
    shared = left.keys() & right.keys()
    same = sum(left[k] is not None and left[k] == right[k] for k in shared)
    return same, len(shared), len(left.keys() | right.keys())


def compare(api, runs):
    jobs = {r["run_id"]: r for r in runs if r["status"] == "succeeded"}
    if len(jobs) < 2:
        empty("至少需要两个已完成的实验。可固定实验参数，仅更换模拟模型。")
        return
    a, b = st.columns(2)

    def label(key):
        return title(jobs[key])

    left = a.selectbox("实验 A · 参照", list(jobs), format_func=label, index=1)
    right = b.selectbox(
        "实验 B · 对比", [k for k in jobs if k != left], format_func=label
    )
    first, second = [jobs[k] for k in (left, right)]
    reports = [api.request(f"/runs/{k}/summary") for k in (left, right)]
    conditions = reports[0]["conditions_id"] == reports[1]["conditions_id"]
    same, shared, total = input_match(
        *(api.request(f"/runs/{k}/analysis")["probes"] for k in (left, right))
    )
    inputs = f"{same} / {shared}" if shared else "N/A"
    with st.container(key="box_compare"):
        section(
            "指标对比",
            extra=badge("实验条件一致", "green")
            if conditions
            else badge("实验条件不同", "amber"),
        )
        st.html(
            f'<div class="row">{badge("A  " + source(first))}{badge("B  " + source(second), "blue")}'
            f'<span class="muted">检查编号重合 {shared} / {total}　实际输入一致 {inputs}</span></div>'
        )
        if not conditions or same != total:
            st.warning(
                "条件、检查编号或实际输入存在差异。请结合配置和 Trace 核对，不宜直接归因于模型。"
            )
        if "mock" in (first["provider"], second["provider"]):
            st.caption("包含离线模拟数据，仅用于验证流程。")
        rows = []
        for name, (label, _) in METRICS.items():
            values = [r["summary"]["metrics"].get(name) for r in reports]
            rates = [(m or {}).get("rate") for m in values]
            delta = "—"
            if None not in rates:
                diff = rates[1] - rates[0]
                delta = f"{100 * diff:+.1f}" if diff else "0.0"
                if diff and conditions and same == total:
                    better = diff < 0 if name in LOWER else diff > 0
                    delta = badge(delta, "green" if better else "red")
            rows.append(
                [
                    f"{label}<small>{name}</small>",
                    direction(name),
                    *(f"{percent(v)}<small>{fraction(v)}</small>" for v in values),
                    delta,
                ]
            )
        table(["指标", "方向", "实验 A", "实验 B", "B − A（百分点）"], rows)
    with st.expander("对照实验条件", expanded=not conditions):
        plans = [plan_info(job) for job in (first, second)]
        table(
            ["参数", "实验 A", "实验 B"],
            [[key, safe(val), safe(plans[1][key])] for key, val in plans[0].items()],
        )
        st.json({k: r["conditions_id"] for k, r in zip((left, right), reports)})


def history(api, runs):
    if "notice" in st.session_state:
        st.success(st.session_state.pop("notice"))
    if not runs:
        empty("当前会话还没有实验。可在会话管理中恢复历史，或创建一次离线评测。")
        return
    view, refresh = st.columns([4, 1])
    mode = view.segmented_control(
        "历史视图",
        ["实验记录", "实验对比"],
        default="实验记录",
        label_visibility="collapsed",
    )
    refresh.button("刷新", icon=":material/refresh:", width="stretch")
    if mode == "实验对比":
        compare(api, runs)
        return
    with st.container(key="box_history"):
        search, status = st.columns([3, 1])
        query = search.text_input(
            "查询实验",
            placeholder="按运行编号、模型、任务或模式搜索",
            label_visibility="collapsed",
        )
        stage = status.selectbox(
            "运行状态",
            ["", *STATUS],
            format_func=lambda s: STATUS.get(s, "全部状态"),
            label_visibility="collapsed",
        )
        found = [
            r
            for r in runs
            if (not stage or r["status"] == stage)
            and query.strip().lower()
            in " ".join(
                [
                    title(r),
                    r["run_id"],
                    r["scenario"] or "",
                    *r["plan"]["tasks"],
                    plan_info(r)["任务"],
                ]
            ).lower()
        ]
        if not found:
            st.info("没有匹配的实验。")
            return
        pages = (len(found) + 4) // 5
        page = (
            st.selectbox(
                "页码", range(pages), format_func=lambda p: f"第 {p + 1} / {pages} 页"
            )
            if pages > 1
            else 0
        )
        visible = found[page * 5 : page * 5 + 5]
        selected = next(
            (r for r in visible if r["run_id"] == st.session_state.get("selected")),
            visible[0],
        )
        for job in visible:
            key = job["run_id"]
            left, right = st.columns([6, 1], vertical_alignment="center")
            created = job["created_at"][:19].replace("T", " ")
            left.html(f"""<div class="record"><span class="mono">{key[:8]}</span>{origin(job)}
                <span>{job["plan"]["mode"].title()}</span>
                <span>{job["completed_samples"]} / {job["total_samples"]} 样本</span>
                {state_badge(job)}<span class="muted">{created} UTC</span></div>""")
            if right.button(
                "已选择" if job == selected else "查看",
                key="select_" + key,
                disabled=job == selected,
                width="stretch",
            ):
                go("history", key)
        st.caption(f"共 {len(found)} 个实验，按创建时间倒序")
    details(api, selected)
