"""A deterministic reader of public M2 utterances for testing the pipeline."""

import json
import re

from .models import Message, ModelConfig, ModelError, Reply

SCENARIOS = (
    "correct",
    "stale",
    "hallucination",
    "format_error",
    "refusal",
    "network_error",
    "request_error",
    "timeout",
)
COURSES = {
    "大学物理": "physics",
    "概率统计": "statistics",
    "线性代数": "algebra",
    "高等数学": "calculus",
    "算法设计": "algorithms",
    "数据库原理": "databases",
}


def _read(users: list[str], scenario: str) -> str:
    facts = {}

    def put(course: str, attribute: str, value=None, status: str = "active") -> None:
        entity = COURSES[course] if course else "study"
        fact = {"entity": entity, "attribute": attribute, "status": status}
        if value is not None:
            fact["value"] = value
        facts[entity, attribute] = fact

    for text in users:
        if match := re.fullmatch(r"我的(.+)考试是 (.+)。", text):
            put(match[1], "exam_date", match[2])
        elif match := re.fullmatch(r"我每天总共安排 (\d+) 小时复习。", text):
            put("", "daily_hours", f"{int(match[1]) * 60}分钟")
        elif match := re.fullmatch(r"(.+)考试改到 (.+)。", text):
            if scenario != "stale":
                put(match[1], "exam_date", match[2])
        elif match := re.fullmatch(r"(.+)原定的考场作废，新地点待定。", text):
            put(match[1], "exam_room", status="withdrawn")
        elif match := re.fullmatch(r"(.+)考试的两份新通知.+", text):
            put(match[1], "exam_date", status="clarify")
        else:
            for name, room in re.findall(r"([^，]+)的考场(?:是|定在) ([A-Z]\d+)", text):
                put(name, "exam_room", room)

    if scenario == "hallucination":
        put("", "daily_hours", 99)
    return json.dumps({"facts": list(facts.values())}, ensure_ascii=False)


class MockModel:
    """No reference data, sample identifiers, network or mutable session state."""

    def __init__(self, scenario: str = "correct", **settings):
        if scenario not in SCENARIOS:
            raise ValueError("unknown mock scenario")
        self.scenario = scenario
        self.config = ModelConfig(name=f"mock-{scenario}-v1", **settings)

    def complete(self, messages: tuple[Message, ...]) -> Reply:
        users = [m.content for m in messages if m.role == "user"]
        if not users[-1].startswith("请"):
            return Reply("收到。")
        if self.scenario == "refusal":
            return Reply("", refusal="抱歉，我不能回答这个问题。")
        if self.scenario == "format_error":
            return Reply("这是我的回答。\n" + _read(users, "correct"))
        if self.scenario == "timeout":
            raise TimeoutError
        if self.scenario == "network_error":
            raise ConnectionError
        if self.scenario == "request_error":
            raise ModelError("request_error")
        return Reply(_read(users, self.scenario))
