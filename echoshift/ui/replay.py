"""Side-by-side checkpoint forensics using only authorized M5 projections."""

import streamlit as st

from .common import origin, pick, section, table
from .labels import CHECKS, ERRORS, OUTCOME, TASKS, badge, safe

OPERATIONS = {
    "add": ("新增", "green"),
    "update": ("修改", "blue"),
    "retract": ("撤回", "red"),
    "conflict": ("冲突", "amber"),
}
STATUS = {
    "pending": "待确认",
    "withdrawn": "已撤回",
    "unknown": "未提供",
    "historical": "历史",
}
VISIBILITY = {True: "可见", False: "已截断", None: "未执行"}


def fact(version):
    if not version:
        return "未提供"
    status = version["status"]
    if status == "active":
        return str(version["value"])
    if status == "historical":
        return "历史 · " + str(version["value"])
    choices = " / ".join(map(str, version.get("candidates", [])))
    return (STATUS.get(status, status) + " " + choices).strip()


def tags(probe):
    return [probe["outcome"], *probe["errors"]]


def pairs_for(pairs, index, task, issue):
    """Always include the control even when just one side has the chosen error."""
    found = []
    for pair in pairs:
        a, b = (index[pair["requests"][side]] for side in "AB")
        if task and a["task"] != task:
            continue
        if issue == "failed":
            if pair["passed"]:
                continue
        elif issue and issue not in tags(a) + tags(b):
            continue
        found.append(pair)
    return sorted(found, key=lambda p: (p["passed"], p["checkpoint"] != "final"))


def select_pair(job, summary, probes):
    index = {probe["request_id"]: probe for probe in probes}
    present = {label for p in probes for label in tags(p)}
    issues = (
        {"failed": "未通过的样本对", "": "全部作答"}
        if present - {"correct"}
        else {"": "全部作答"}
    )
    issues.update(
        {k: f"{v} · {k}" for k, v in {**OUTCOME, **ERRORS}.items() if k in present}
    )

    def name(pair):
        a = index[pair["requests"]["A"]]
        return (
            f"{TASKS[a['task']]} · {a['length']} 轮 · 距离 {a['distance']} · 种子 {a['seed']}"
            f"　{CHECKS[a['checkpoint']]} R{a['question_turn']}"
        )

    task_col, issue_col, pair_col = st.columns([1, 1.7, 3])
    task = task_col.selectbox(
        "任务类型",
        ["", *job["plan"]["tasks"]],
        format_func=lambda k: TASKS.get(k, "全部任务"),
    )
    issue = issue_col.selectbox(
        "作答结果或错误标签", list(issues), format_func=issues.get
    )
    options = pairs_for(summary["pairs"], index, task, issue)
    if not options:
        st.info("当前任务没有匹配的样本对，请切换任务或选择全部作答。")
        return None, issue
    pair = pair_col.selectbox(
        f"对照样本与检查点 · {len(options)} 对", options, format_func=name
    )
    return pair, issue


def field_order(result, issue):
    fields = result["fields"]
    choices = list(dict.fromkeys([*fields, *result["expected"]]))

    def priority(name):
        errors = fields.get(name, {}).get("errors", [])
        return (issue not in errors, not errors)

    return sorted(choices, key=priority)


def evidence_card(timeline, field):
    row = timeline["detail"]["result"]
    history = timeline["turns"][-1]["history"].get(field, [])
    visibility = {
        p["turn"]: p["visible"] for p in row["evidence"]["fields"].get(field, [])
    }
    lines = []
    for version in history:
        n, end = version["valid_from"], version["valid_until"]
        operation, color = OPERATIONS[version["operation"]]
        text = timeline["turns"][n - 1]["user_text"]
        expired = badge(f"R{end} 起失效", "red") if end else ""
        visible = visibility.get(n)
        lines.append(f"""<div class="evidence"><div class="row">
            <strong>R{n}</strong>{badge(operation, color)}{expired}
            <small>{VISIBILITY[visible]}</small></div>
            <div class="quote">{safe(text)}</div></div>""")
    if lines:
        st.html('<div class="trail">' + "".join(lines) + "</div>")
    else:
        st.caption("截至该检查点，没有此字段的用户证据。")


def claims_text(field):
    return "、".join(fact(c) for c in field["claims"]) or "未断言"


def focus(timeline, issue):
    detail = timeline["detail"]
    row, call = detail["result"], detail["call"]
    side = row["variant"]
    fields = row["fields"]
    label = OUTCOME[row["outcome"]]
    section(f"样本 {side}", extra=badge(label, "green" if row["passed"] else "red"))
    if call:
        window = call["visible_turns"]
        cutoff = f"已截断前 {window[0] - 1} 轮" if call["truncated"] else "完整上下文"
        st.caption(
            f"{cutoff}　·　输入 R{window[0]}–R{window[-1]}　·　{call['elapsed_ms']:.2f} ms"
        )
    else:
        cause = detail["cause"]
        st.warning(f"主线 R{cause['turn']} 发生 {cause['error']}，未执行本次检查。")

    def field_label(key):
        errors = fields.get(key, {}).get("errors", [])
        return key + ("　·　" + " / ".join(errors) if errors else "")

    chosen = st.selectbox(
        "检查字段",
        field_order(row, issue),
        format_func=field_label,
        key=f"{detail['run_id']}_{row['request_id']}_{issue}",
        label_visibility="collapsed",
    )
    item = fields.get(chosen)
    expected = item["expected"] if item else row["expected"][chosen]
    answer = claims_text(item) if item else "无效作答"
    errors = item["errors"] if item else []
    color = "wrong" if errors or not item else "match"
    st.html(f'''<div class="comparison"><div><small>预期状态</small>
             <b>{safe(fact(expected))}</b></div><div class="{color}"><small>实际断言</small>
             <b>{safe(answer)}</b></div></div>''')
    if errors:
        st.html(
            '<div class="row">'
            + "".join(badge(f"{ERRORS[e]} · {e}", "red") for e in errors)
            + "</div>"
        )
    elif not item:
        st.html(
            f'<div class="note">{safe(row["detail"] or label)} · 未进行字段评分</div>'
        )
    evidence_card(timeline, chosen)
    with st.expander("原始回答与实际输入"):
        if call:
            if call["refusal"]:
                st.code(call["refusal"], language=None, wrap_lines=True)
            if call["raw_answer"] is not None:
                st.code(call["raw_answer"], language=None, wrap_lines=True)
            else:
                st.caption("未获得可展示的原文。")
            st.json(call, expanded=False)
        else:
            st.json(detail["cause"], expanded=False)
        st.json(
            {
                "request_id": row["request_id"],
                "model": detail["model"],
                "evidence": row["evidence"],
                "normalized_answer": row["normalized_answer"],
            },
            expanded=False,
        )
    with st.expander("全部字段与标准化值"):
        if fields:
            table(
                ["字段", "预期", "实际断言", "错误"],
                [
                    [
                        safe(k),
                        safe(fact(v["expected"])),
                        safe(claims_text(v)),
                        safe("、".join(v["errors"]) or "—"),
                    ]
                    for k, v in fields.items()
                ],
            )
            st.json(fields, expanded=False)
        else:
            st.json(row["expected"])


def turn_html(turn, visible, mode):
    """Render a main turn. Its input window can differ from the probe's window."""
    n = turn["turn"]
    changes = []
    for key, versions in turn["history"].items():
        version = versions[-1]
        if version["valid_from"] != n:
            continue
        label, color = OPERATIONS[version["operation"]]
        old = f"<del>{safe(fact(versions[-2]))}</del> → " if len(versions) > 1 else ""
        changes.append(
            f'<div class="change">{badge(label, color)} {safe(key)}　{old}{safe(fact(version))}</div>'
        )
    state = (
        "<br>".join(f"{safe(k)}　{safe(fact(v))}" for k, v in turn["expected"].items())
        or "暂无已知事实"
    )
    call = turn["call"]
    if call:
        text = call["error"] or call["refusal"] or call["raw_answer"] or "（空文本）"
        window = call["visible_turns"]
        model = f"模型 · 输入 R{window[0]}–R{window[-1]}　{safe(text)}"
    else:
        model = "Fixed · 主轮不调用模型" if mode == "fixed" else "主轮未调用"
    in_view = n in visible if visible is not None else None
    return f"""<div class="turn{" keyturn" if changes else ""}">
        <div class="spread"><b>R{n}</b><small>{VISIBILITY[in_view]}</small></div>
        <div class="quote">{safe(turn["user_text"])}</div>{"".join(changes)}
        <div class="assistant">{model}</div>
        <details><summary>当轮预期状态</summary>{state}</details></div>"""


def transcript(timelines, mode):
    section("逐轮对话", extra=badge("A / B 最小对照"))
    st.caption(
        "可见性相对于所选检查点的输入。展开每轮可核对当时的有效信息。检查分支不会写回主线。"
    )
    calls = [t["detail"]["call"] for t in timelines]
    windows = [c["visible_turns"] if c else None for c in calls]
    html = ['<div class="dialogue"><b>样本 A</b><b>样本 B</b>']
    for turns in zip(*(t["turns"] for t in timelines)):
        html.extend(turn_html(t, w, mode) for t, w in zip(turns, windows))
    for t, call in zip(timelines, calls):
        row = t["detail"]["result"]
        answer = (
            (call["error"] or call["refusal"] or call["raw_answer"] or "（空文本）")
            if call
            else "未执行"
        )
        html.append(f"""<div class="turn keyturn"><b>R{row["question_turn"]} · {CHECKS[row["checkpoint"]]}</b>
            <div class="quote">{safe(t["question"])}</div><div class="assistant">{safe(answer)}</div></div>""")
    st.html("".join(html) + "</div>")


def replay(api, runs):
    job = pick(runs, "trace")
    path = "/runs/" + job["run_id"]
    report = api.request(path + "/summary")
    analysis = api.request(path + "/analysis")
    pair, issue = select_pair(job, report["summary"], analysis["probes"])
    if not pair:
        return
    timelines = [api.request(path + "/timeline/" + pair["requests"][v]) for v in "AB"]
    question = timelines[0]["question"]
    result = timelines[0]["detail"]["result"]
    st.html(f"""<div class="row">{origin(job)}{badge("R" + str(result["question_turn"]) + " 检查问题", "gray")}
        <span class="question">{safe(question)}</span></div>""")
    for col, t in zip(st.columns(2), timelines):
        with col, st.container(key="box_" + t["detail"]["result"]["variant"]):
            focus(t, issue)
    with st.container(key="box_timeline"):
        transcript(timelines, job["plan"]["mode"])
