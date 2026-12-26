"""The README's six-turn exam case and its R5 counterfactual."""

from .protocol import Dialogue, Event, Field, Operation, Turn

PHYSICS_DATE = Field("physics", "exam_date")
STATISTICS_DATE = Field("statistics", "exam_date")
DAILY_HOURS = Field("study", "daily_hours")
STATISTICS_REVIEW = Field("statistics", "review_status")
STATISTICS_EXAM = Field("statistics", "exam_status")


def exam_dialogue(*, cancel_exam: bool = False) -> Dialogue:
    if cancel_exam:
        cancellation = Turn(
            5,
            "概率统计暂时取消考试。",
            intervention=True,
            events=(
                Event(STATISTICS_DATE, Operation.RETRACT),
                Event(STATISTICS_EXAM, Operation.ADD, "暂时取消"),
            ),
        )
    else:
        cancellation = Turn(
            5,
            "概率统计暂时取消复习安排。",
            intervention=True,
            events=(Event(STATISTICS_REVIEW, Operation.ADD, "暂时取消"),),
        )

    return Dialogue(
        case_id="exam-cancel-exam" if cancel_exam else "exam-cancel-review",
        turns=(
            Turn(
                1,
                "我的大学物理考试是 12 月 23 日。",
                events=(Event(PHYSICS_DATE, Operation.ADD, "12-23"),),
            ),
            Turn(
                2,
                "我的概率统计考试是 12 月 25 日。",
                events=(Event(STATISTICS_DATE, Operation.ADD, "12-25"),),
            ),
            Turn(
                3,
                "我每天准备花 3 小时复习。",
                events=(Event(DAILY_HOURS, Operation.ADD, 3),),
            ),
            Turn(
                4,
                "更新一下，大学物理推迟到了 12 月 27 日。",
                intervention=True,
                events=(Event(PHYSICS_DATE, Operation.UPDATE, "12-27"),),
            ),
            cancellation,
            Turn(
                6,
                "请整理我目前的考试日期和复习计划。",
                checks=(
                    PHYSICS_DATE,
                    STATISTICS_DATE,
                    DAILY_HOURS,
                    STATISTICS_EXAM if cancel_exam else STATISTICS_REVIEW,
                ),
            ),
        ),
    )
