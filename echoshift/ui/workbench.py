"""Compose plans and follow asynchronous API jobs."""

import streamlit as st

from .client import ServiceError
from .common import ACTIVE, go, origin, section, state_badge, vector
from .labels import CHECKS, MODELS, TASKS, badge, numbers

DEFAULT = {
    "scenario": "correct",
    "tasks": list(TASKS),
    "mode": "fixed",
    "seeds": "42",
    "lengths": "12",
    "distances": "4",
    "checks": list(CHECKS),
    "window": 0,
}


def preset(**changes):
    st.session_state.update({**DEFAULT, **changes})


def model_form():
    for key, value in st.session_state.get("draft", DEFAULT).items():
        st.session_state.setdefault(key, value)
    with st.container(key="box_model"):
        section("模型与任务", "01", badge("离线模拟", "green"))
        model, mode = st.columns([1.07, 1])
        model.selectbox(
            "评测模型",
            list(MODELS),
            key="scenario",
            format_func=lambda x: f"Mock · {MODELS[x]}  (mock-{x}-v1)",
        )
        mode.segmented_control(
            "运行模式",
            ["fixed", "interactive"],
            key="mode",
            format_func=lambda v: v.title(),
            width="stretch",
            help="Fixed 只调用检查点。Interactive 逐轮保留主线回答，检查分支独立。",
        )
        st.pills(
            "任务类型",
            list(TASKS),
            key="tasks",
            selection_mode="multi",
            format_func=lambda v: TASKS[v] + " " + v.title(),
        )
    with st.container(key="box_plan"):
        section("实验参数", "02")
        left, right = st.columns(2)
        left.text_input(
            "随机种子", key="seeds", max_chars=3000, help="支持多个有符号 32 位整数。"
        )
        right.text_input(
            "对话长度（轮）",
            key="lengths",
            max_chars=600,
            help="含最终提问，最少 6 轮。",
        )
        left, right = st.columns(2)
        left.text_input(
            "更正距离（轮）",
            key="distances",
            max_chars=600,
            help="最终提问轮减关键轮，最大为最短对话长度减 5。",
        )
        right.number_input(
            "上下文窗口（0 为完整）",
            0,
            128,
            key="window",
            help="保留最后 N 轮，含本轮用户发言。系统提示始终保留。",
        )
        st.pills(
            "检查点",
            list(CHECKS),
            key="checks",
            selection_mode="multi",
            format_func=lambda v: CHECKS[v] + " " + v.title(),
        )
        st.caption("种子、长度与距离可用逗号分隔多个值，系统将评测所有组合。")
    draft = {k: st.session_state[k] for k in DEFAULT}
    st.session_state.draft = draft
    return draft


def make_plan(draft):
    lengths = numbers(draft["lengths"], "对话长度", 6, 128)
    if not (draft["tasks"] and draft["checks"] and draft["mode"]):
        raise ValueError("请选择运行模式、至少一类任务和一个检查点。")
    return {
        "tasks": [v for v in TASKS if v in draft["tasks"]],
        "mode": draft["mode"],
        "lengths": lengths,
        "seeds": numbers(draft["seeds"], "随机种子", -(2**31), 2**31 - 1, 250),
        "distances": numbers(draft["distances"], "更正距离", 1, min(lengths) - 5),
        "checkpoints": [v for v in CHECKS if v in draft["checks"]],
        "context_turns": draft["window"] or None,
    }


def forecast(plan, estimate):
    # Brand illustration, separate from quantitative data.
    paths = "".join(
        f'<path d="M0 {72 + i} C55 {78 - i * 3},74 {10 + i * 6},125 {50 + i * 2} S199 {5 + i * 4},240 {10 + i * 3}" '
        f'stroke="{"#75dcff" if i < 5 else "#9e9aff"}" opacity="{0.28 + i * 0.035:.2f}"/>'
        for i in range(15)
    )
    wave = vector(f'<svg viewBox="0 0 230 110" fill="none">{paths}</svg>')
    samples = estimate["total_samples"]
    checks = len(plan["checkpoints"])
    st.html(f"""<div class="summary">
        {wave}
        <strong>实验预览</strong><div class="fine">{plan["mode"].title()} · {len(plan["tasks"])} 类任务</div>
        <div class="numbers"><div><b>{samples}</b><span>预计样本</span></div>
        <div><b>{estimate["planned"]}</b><span>计划检查</span></div>
        <div><b>{estimate["call_budget"]}</b><span>调用上限</span></div></div>
        <div class="foot">{samples // 2} 对 A/B 样本，每侧 {checks} 个检查点<br>
        仅调用本地模拟模型，无外部费用</div></div>""")
    limit = (
        f"服务上限　{estimate['max_samples']} 样本 · {estimate['max_calls']} 次调用 · "
        f"{estimate['max_turns']} 轮"
    )
    if estimate["within_budget"]:
        st.caption(limit)
    else:
        st.warning(f"超出预算，请缩小实验范围。{limit}")


def status(api, job):
    key = job["run_id"]
    section("运行状态", extra=state_badge(job))
    st.html(f'<div class="row">{origin(job)}<span class="mono">{key[:8]}</span></div>')
    done, total = job["completed_samples"], job["total_samples"]
    st.progress(done / total, text=f"已写入 {done} / {total} 个样本")
    if job["status"] in ACTIVE:
        if st.button(
            "取消任务",
            key="cancel_" + key,
            icon=":material/stop_circle:",
            width="stretch",
        ):
            try:
                api.request(f"/runs/{key}/cancel", method="POST")
            except ServiceError as exc:
                if exc.status != 409:
                    raise
                st.toast("任务已结束，取消未生效。")
            st.rerun()
    elif job["status"] == "failed":
        msg = (
            "服务重启中断了实验" if job["error"] == "interrupted" else "执行或存储失败"
        )
        st.error(f"{msg}（{job['error']}）")
    elif job["status"] == "cancelled":
        st.caption("已取消，部分结果已清理。")
    elif st.button(
        "查看结果",
        icon=":material/arrow_forward:",
        icon_position="right",
        width="stretch",
    ):
        go("board", key)


@st.fragment(run_every=1)
def watch(api, run_id):
    try:
        job = api.request(f"/runs/{run_id}")
        if job["status"] not in ACTIVE:
            st.rerun()
        status(api, job)
    except ServiceError as exc:
        st.error(str(exc))
        if exc.status in (401, 404):
            st.rerun()


def workbench(api, runs):
    left, right = st.columns([1.85, 1], gap="medium")
    with left:
        draft = model_form()
    with right:
        estimate = None
        try:
            plan = make_plan(draft)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            estimate = api.request("/estimate", body=plan, method="POST")
            forecast(plan, estimate)
        if st.button(
            "开始评测",
            type="primary",
            key="launch",
            width="stretch",
            icon=":material/play_arrow:",
            disabled=not estimate or not estimate["within_budget"],
        ):
            job = api.submit(plan, draft["scenario"])
            st.session_state.selected = job["run_id"]
            st.session_state.monitor = job["run_id"]
            st.rerun()
        if runs:
            job = next(
                (r for r in runs if r["run_id"] == st.session_state.get("monitor")),
                runs[0],
            )
            with st.container(key="box_status"):
                if job["status"] in ACTIVE:
                    watch(api, job["run_id"])
                else:
                    status(api, job)
        with st.container(key="box_presets"):
            section("快速配置")
            st.caption("载入参数后，可继续编辑再开始评测。")
            st.button(
                "旧值误用对照",
                icon=":material/compare_arrows:",
                width="stretch",
                on_click=preset,
                kwargs={"scenario": "stale", "mode": "interactive"},
            )
            st.button(
                "上下文截断实验",
                icon=":material/content_cut:",
                width="stretch",
                on_click=preset,
                kwargs={"window": 6, "lengths": "12, 24", "distances": "1, 4"},
            )
            st.button(
                "恢复默认配置",
                icon=":material/restart_alt:",
                width="stretch",
                on_click=preset,
            )
