"""Small reusable presentation and navigation primitives."""

from base64 import b64encode

import streamlit as st

from .labels import STATUS, badge, source, title

PAGES = {
    "work": ("评测工作台", "science", "配置多轮对话实验，评估模型的记忆与纠错能力。"),
    "board": ("结果仪表盘", "space_dashboard", "查看整体指标，按实验条件拆分结果。"),
    "trace": (
        "Trace 回放",
        "account_tree",
        "对照 A/B 样本，从回答中的错误追溯用户原文。",
    ),
    "history": ("历史实验", "history", "管理当前会话的实验，核对运行条件与指标差异。"),
}


def vector(markup):
    image = markup.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ')
    return (
        '<img alt="" src="data:image/svg+xml;base64,'
        + b64encode(image.encode()).decode()
        + '">'
    )


LOGO = vector("""<svg viewBox="0 0 40 40" aria-hidden="true">
<rect width="40" height="40" rx="12" fill="#4f50dd"/>
<path d="M8 18v5 M14 12v16 M20 8v24 M26 15v10" fill="none" stroke="#fff"
stroke-width="3.4" stroke-linecap="round"/>
<circle cx="32" cy="20" r="2.2" fill="#7ff3dd"/></svg>""")
BRAND = f'<div class="brand">{LOGO}EchoShift</div>'
ACTIVE = ("queued", "running")


def go(page, run_id=None):
    st.session_state.page = page
    if run_id:
        st.session_state.selected = run_id
    st.rerun()


def heading(page):
    name, _, intro = PAGES[page]
    st.html(
        f'<div class="titlebar"><div><h1>{name}</h1><div class="sub">{intro}</div></div>'
        '<div class="server"><i class="dot"></i> API 已连接</div></div>'
    )


def section(label, step="", extra=""):
    number = f'<span class="step">{step}</span>' if step else ""
    st.html(
        f'<div class="spread"><div class="section">{number}{label}</div>{extra}</div>'
    )


def table(head, rows):
    # The caller escapes API data before combining with controlled markup.
    fields = "".join(f"<th>{v}</th>" for v in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
    )
    st.html(
        f'<div class="scroll"><table><thead><tr>{fields}</tr></thead><tbody>{body}</tbody></table></div>'
    )


def state_badge(job):
    status = job["status"]
    colors = {
        "succeeded": "green",
        "failed": "red",
        "running": "blue",
        "queued": "amber",
    }
    return badge(STATUS[status], colors.get(status, "gray"))


def pick(runs, name, label="选择实验"):
    by_id = {r["run_id"]: r for r in runs}
    ids = list(by_id)
    current = st.session_state.get("selected")
    key = "picker_" + name
    if st.session_state.get(key) not in ids:
        st.session_state[key] = current if current in ids else ids[0]
    selected = st.selectbox(
        label,
        ids,
        format_func=lambda v: title(by_id[v]),
        key=key,
        label_visibility="collapsed",
    )
    st.session_state.selected = selected
    return by_id[selected]


def origin(job):
    return badge(source(job), "indigo" if job["provider"] == "mock" else "amber")


def overview(job, summary):
    window = job["plan"]["context_turns"]
    limit = f"最近 {window} 轮" if window else "完整上下文"
    info = "仅用于验证流程" if job["provider"] == "mock" else "真实模型记录"
    st.html(f"""<div class="runline">{origin(job)}<span>{info}</span>
        <span>样本 <strong>{job["total_samples"]}</strong></span>
        <span>有效作答 <strong>{summary["valid"]} / {summary["planned"]}</strong></span>
        <span>实际调用 <strong>{summary["calls"]}</strong></span>
        <span>{limit}</span></div>""")


def empty(text):
    with st.container(key="box_empty"):
        st.write(text)
        if st.button("前往评测工作台", type="primary", icon=":material/science:"):
            go("work")
