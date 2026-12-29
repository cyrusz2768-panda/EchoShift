"""Chinese display names for the public codes in M3–M5."""

import re
from html import escape

TASKS = {
    "addition": "新增",
    "update": "修改",
    "deletion": "删除",
    "conflict": "冲突",
    "distraction": "干扰",
}
CHECKS = {"before": "更正前", "after": "更正后", "final": "最终提问"}
VISIBILITY = {"visible": "证据完整", "hidden": "证据被截断", "unavailable": "检查受阻"}
MODELS = {
    "correct": "标准作答",
    "stale": "沿用旧值",
    "hallucination": "虚构事实",
    "format_error": "格式错误",
    "refusal": "拒绝作答",
    "network_error": "网络异常",
    "request_error": "请求失败",
    "timeout": "请求超时",
}
STATUS = {
    "queued": "等待中",
    "running": "运行中",
    "succeeded": "已完成",
    "cancelled": "已取消",
    "failed": "执行失败",
}
OUTCOME = {
    "correct": "回答正确",
    "memory_error": "事实错误",
    "format_error": "格式错误",
    "refusal": "拒绝作答",
    "timeout": "请求超时",
    "network_error": "网络异常",
    "request_error": "请求失败",
    "upstream_error": "主线受阻",
    "output_truncated": "输出截断",
}
ERRORS = {
    "stale_value": "旧值误用",
    "hallucination": "无依据断言",
    "omission": "遗漏",
    "unsupported_history": "无依据历史",
    "contradiction": "自相矛盾",
    "unresolved_conflict": "未处理冲突",
    "deletion_violation": "未遵守撤回",
    "unexpected_fact": "意外断言",
    "wrong_status": "状态错误",
    "wrong_value": "取值错误",
    "collateral_change": "误改关联字段",
}
# Key order is also the display order. First four are the core metrics.
METRICS = {
    "retention": ("信息保留率", "正确保留的字段 / 应保留的初始字段"),
    "update_success": ("更新成功率", "正确采用最新值的字段 / 已修改的受检字段"),
    "stale_misuse": ("旧信息误用率", "仍断言旧值的字段 / 有不同失效值的受检字段"),
    "hallucination": (
        "虚构信息率",
        "无依据的当前断言 / 所有去重后的当前断言（含检查范围外）",
    ),
    "deletion_compliance": (
        "删除遵守率",
        "保持沉默或只标已撤回的字段 / 已撤回的受检字段",
    ),
    "conflict_accuracy": (
        "冲突处理正确率",
        "只标待确认或请求澄清的字段 / 待确认的受检字段",
    ),
    "valid_coverage": (
        "有效作答覆盖率",
        "格式有效的回答 / 计划检查次数（含失败与受阻）",
    ),
    "pair_pass": ("成对通过率", "两侧都有效且无错的样本对 / 各检查点的计划对数"),
}
LOWER = {"stale_misuse", "hallucination"}


def numbers(text, label, low, high, limit=123):
    parts = re.split(r"[,，\s]+", text.strip())
    if len(parts) > limit or not all(re.fullmatch(r"-?[0-9]{1,10}", p) for p in parts):
        raise ValueError(f"{label}请填写 1 至 {limit} 个整数，用逗号或空格分隔。")
    values = list(map(int, parts))
    if len(set(values)) != len(values):
        raise ValueError(f"{label}不能重复。")
    if min(values) < low or max(values) > high:
        raise ValueError(f"{label}范围为 {low} 至 {high}。")
    return values


def direction(name):
    return "↓ 越低越好" if name in LOWER else "↑ 越高越好"


def percent(metric):
    if not metric or "denominator" not in metric:
        return "缺失"
    if metric["denominator"] == 0:
        return "N/A"
    return f"{metric['rate']:.1%}" if metric.get("rate") is not None else "缺失"


def fraction(metric):
    if (
        not metric
        or metric.get("numerator") is None
        or metric.get("denominator") is None
    ):
        return "—"
    return f"{metric['numerator']:,} / {metric['denominator']:,}"


def source(job):
    if job["provider"] == "mock":
        return "离线模拟 · " + MODELS[job["scenario"]]
    return "真实模型 · " + job["provider"]


def title(job):
    return f"{job['run_id'][:8]}　{source(job)}　{job['plan']['mode'].title()}　{job['created_at'][5:16].replace('T', ' ')} UTC"


def safe(value):
    return escape(str(value))


def badge(text, color="indigo"):
    return f'<span class="badge {color}">{safe(text)}</span>'


def group_name(key, group):
    if key == "length":
        return f"{group} 轮"
    return {"checkpoint": CHECKS, "task": TASKS, "evidence": VISIBILITY}[key][group]
