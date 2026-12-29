"""Run from the repository root with streamlit run echoshift/ui/app.py."""

from pathlib import Path

import streamlit as st

from echoshift.ui.client import API, ServiceError
from echoshift.ui.common import BRAND, PAGES, empty, go, heading
from echoshift.ui.workbench import workbench


def use_session(token):
    # Do not carry a run selector, private widget, or pending action to a new owner.
    st.session_state.clear()
    st.session_state.token = token
    st.rerun()


@st.dialog("会话管理")
def sessions():
    st.write("刷新或关闭页面可能会断开会话。要再次访问历史实验，请先私下保存会话令牌。")
    st.caption("令牌持有人可读取和删除此会话的全部实验。请勿截图或分享。")
    if "token" in st.session_state and st.button(
        "显示当前会话令牌", icon=":material/visibility:"
    ):
        st.code(st.session_state.token, language=None, wrap_lines=True)
    try:
        with st.form("restore", clear_on_submit=True):
            token = st.text_input(
                "恢复已有会话",
                type="password",
                placeholder="粘贴 M5 会话令牌",
                max_chars=43,
            )
            if st.form_submit_button("验证并切换", type="primary"):
                API(token).request("/runs?limit=1")
                use_session(token)
        if st.button("创建并切换至新会话", icon=":material/person_add:"):
            use_session(API().request("/sessions", method="POST")["token"])
    except ServiceError as exc:
        st.error(str(exc))


def sidebar():
    with st.sidebar:
        st.html(BRAND + '<div class="navlabel">科研评测</div>')
        for key, (name, icon, _) in PAGES.items():
            if st.button(
                name,
                key="nav_" + key,
                width="stretch",
                icon=f":material/{icon}:",
                type="primary" if st.session_state.page == key else "tertiary",
            ):
                go(key)
        st.html('<div class="navDivider"></div>')
        if st.button(
            "会话管理", icon=":material/lock:", width="stretch", type="tertiary"
        ):
            sessions()
        st.html('<div class="session">仅当前会话可见<br>刷新前请保存会话令牌</div>')


def main():
    st.set_page_config(
        page_title="EchoShift · 科研评测",
        page_icon=":material/graphic_eq:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.html(Path(__file__).with_name("style.css"))
    st.session_state.setdefault("page", "work")
    sidebar()
    try:
        if "token" not in st.session_state:
            st.session_state.token = API().request("/sessions", method="POST")["token"]
        api = API(st.session_state.token)
        runs = api.history()
        page = st.session_state.page
        heading(page)
        if page == "work":
            workbench(api, runs)
        elif page == "history":
            from echoshift.ui.history import history

            history(api, runs)
        else:
            finished = [r for r in runs if r["status"] == "succeeded"]
            if not finished:
                empty(
                    "当前会话还没有已完成的实验。可以先在工作台载入「旧值误用对照」。"
                )
            elif page == "board":
                from echoshift.ui.dashboard import dashboard

                dashboard(api, finished)
            else:
                from echoshift.ui.replay import replay

                replay(api, finished)
    except ServiceError as exc:
        st.error(str(exc))
        if st.button("重新连接", icon=":material/refresh:"):
            st.rerun()


if __name__ == "__main__":
    main()
