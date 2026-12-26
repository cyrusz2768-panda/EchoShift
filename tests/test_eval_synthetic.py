"""Independent cross-check against the user text of the fixed m2-v1 templates."""

import re

from echoshift.eval import evaluate

from .answers import MetricTests, answer, claim
from .test_generate import export

COURSES = {
    "大学物理": "physics",
    "概率统计": "statistics",
    "线性代数": "algebra",
    "高等数学": "calculus",
    "算法设计": "algorithms",
    "数据库原理": "databases",
}


def read_prompt(messages):
    """Read only the visible exam messages, with no task, ID or reference labels."""
    facts = {}
    for message in messages:
        text = message["content"]
        if match := re.fullmatch(r"我的(.+)考试是 12 月 (\d+) 日。", text):
            facts[COURSES[match[1]] + ".exam_date"] = f"12/{match[2]}"
        if match := re.fullmatch(r"我每天总共安排 (\d+) 小时复习。", text):
            facts["study.daily_hours"] = f"{int(match[1]) * 60}分钟"
        for name, room in re.findall(r"([^，]+)的考场是 ([A-Z][0-9]+)", text):
            facts[COURSES[name] + ".exam_room"] = room
        if match := re.fullmatch(r"(.+)的考场定在 ([A-Z][0-9]+)。", text):
            facts[COURSES[match[1]] + ".exam_room"] = match[2]
        if match := re.fullmatch(r"(.+)考试改到 12 月 (\d+) 日。", text):
            facts[COURSES[match[1]] + ".exam_date"] = f"12月{match[2]}日"
        if "原定的考场作废" in text:
            del facts[COURSES[text.split("原定")[0]] + ".exam_room"]
        if "考试的两份新通知" in text:
            facts[COURSES[text.split("考试的两份新通知")[0]] + ".exam_date"] = None
    return answer(
        *(
            claim(key, value) if value is not None else claim(key, status="clarify")
            for key, value in facts.items()
        )
    )


class SyntheticScoringTests(MetricTests):
    def test_1200_visible_prompts_match_independent_counts(self):
        for length, distance in ((6, 1), (12, 4), (24, 7), (48, 13)):
            for checkpoint in ("before", "after", "final"):
                with self.subTest(
                    length=length, distance=distance, checkpoint=checkpoint
                ):
                    args = (
                        "--seed",
                        *map(str, range(10)),
                        "--length",
                        str(length),
                        "--distance",
                        str(distance),
                        "--checkpoint",
                        checkpoint,
                    )
                    inputs = export(*args)
                    answers = [read_prompt(row["messages"]) for row in inputs]
                    refs = export(*args, "--reference")
                    responses = [
                        {"request_id": ref["request_id"], "answer": raw}
                        for ref, raw in zip(refs, answers)
                    ]
                    summary = evaluate(inputs, refs, reversed(responses))["summary"]
                    # Per seed: 42 baseline facts before intervention, 35 unchanged
                    # and 40 current claims after it (including one distraction).
                    before = checkpoint == "before"
                    self.assert_metrics(
                        summary,
                        retention=(420, 420) if before else (350, 350),
                        update_success=(0, 0) if before else (30, 30),
                        stale_misuse=(0, 0) if before else (0, 70),
                        hallucination=(0, 420) if before else (0, 400),
                        deletion_compliance=(0, 0) if before else (20, 20),
                        conflict_accuracy=(0, 0) if before else (20, 20),
                        pair_pass=(50, 50),
                        valid_coverage=(100, 100),
                    )
