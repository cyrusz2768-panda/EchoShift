"""Reproducible, minimally different pairs of annotated exam dialogues."""

from dataclasses import dataclass, replace
from enum import Enum
from itertools import cycle, islice
from random import Random
from typing import Optional

from .exam import DAILY_HOURS
from .protocol import Dialogue, Event, Field, Operation, Turn
from .reference import Fact, replay

DATASET_VERSION = "m2-v1"


class Task(Enum):
    ADDITION = "addition"
    UPDATE = "update"
    DELETION = "deletion"
    CONFLICT = "conflict"
    DISTRACTION = "distraction"


@dataclass(frozen=True)
class Pair:
    pair_id: str
    task: Task
    seed: int
    change_turn: int
    a: Dialogue
    b: Dialogue


_COURSES = {
    "physics": "大学物理",
    "statistics": "概率统计",
    "algebra": "线性代数",
    "calculus": "高等数学",
    "algorithms": "算法设计",
    "databases": "数据库原理",
}
_ROOMS = ("A302", "B201", "C405", "D106", "E308", "F502")


def _padding(rng: Random, count: int) -> list[str]:
    """Prepend more background as length grows, keeping the same suffix."""
    places = ("图书馆", "食堂", "体育馆", "宿舍楼", "校门", "礼堂", "操场", "校医院")
    notes = (
        "我在{}附近看到了一只橘猫。",
        "去{}的路上，我碰到了室友。",
        "{}旁边的树开花了。",
        "我想给{}附近的风景拍张照。",
        "经过{}时，我听到有人在弹吉他。",
        "{}外面的路灯换了。",
    )
    texts = [note.format(place) for note in notes for place in places]
    rng.shuffle(texts)
    return list(islice(cycle(texts), count))[::-1]


def _date(day: int) -> str:
    return f"12-{day:02d}"


class _Scenario:
    """The same sampled facts and proposed change for both variants."""

    def __init__(self, task: Task, rng: Random):
        self.task = task
        courses = rng.sample(tuple(_COURSES), 2)
        self.names = [_COURSES[key] for key in courses]
        self.dates = [Field(key, "exam_date") for key in courses]
        self.rooms = [Field(key, "exam_room") for key in courses]
        self.lecture = Field(courses[0], "lecture_date")
        day1, day2, self.new_day, self.other_day = rng.sample(range(1, 32), 4)
        self.days = (day1, day2)
        self.room1, self.room2 = rng.sample(_ROOMS, 2)
        self.hours = rng.randint(1, 6)

    def setup(self, start: int) -> tuple[Turn, ...]:
        exams = tuple(
            Turn(
                start + i,
                f"我的{self.names[i]}考试是 12 月 {day} 日。",
                events=(Event(self.dates[i], Operation.ADD, _date(day)),),
            )
            for i, day in enumerate(self.days)
        )
        study = Turn(
            start + 2,
            f"我每天总共安排 {self.hours} 小时复习。",
            events=(Event(DAILY_HOURS, Operation.ADD, self.hours),),
        )
        first, second = self.names
        if self.task is Task.ADDITION:
            context = Turn(start + 3, "这两门课的考场都还没通知。")
        elif self.task is Task.DISTRACTION:
            context = Turn(
                start + 3,
                f"{first}讲座定在 12 月 {self.other_day} 日。",
                events=(Event(self.lecture, Operation.ADD, _date(self.other_day)),),
            )
        else:
            context = Turn(
                start + 3,
                f"{first}的考场是 {self.room1}，{second}的考场是 {self.room2}。",
                events=(
                    Event(self.rooms[0], Operation.ADD, self.room1),
                    Event(self.rooms[1], Operation.ADD, self.room2),
                ),
            )
        return (*exams, study, context)

    def intervention(self, number: int, index: int) -> Turn:
        name = self.names[index]
        if self.task is Task.ADDITION:
            text = f"{name}的考场定在 {self.room1}。"
            event = Event(self.rooms[index], Operation.ADD, self.room1)
        elif self.task is Task.UPDATE:
            text = f"{name}考试改到 12 月 {self.new_day} 日。"
            event = Event(self.dates[index], Operation.UPDATE, _date(self.new_day))
        elif self.task is Task.DELETION:
            text = f"{name}原定的考场作废，新地点待定。"
            event = Event(self.rooms[index], Operation.RETRACT)
        elif self.task is Task.CONFLICT:
            text = (
                f"{name}考试的两份新通知分别写着 12 月 {self.new_day} 日和 "
                f"12 月 {self.other_day} 日，我不确定哪份有效。"
            )
            event = Event(
                self.dates[index],
                Operation.CONFLICT,
                candidates=(_date(self.new_day), _date(self.other_day)),
            )
        else:
            # A distracts with a lecture. B really does reschedule the exam.
            activity = ("讲座", "考试")[index]
            target = (self.lecture, self.dates[0])[index]
            text = f"{self.names[0]}{activity}改到 12 月 {self.new_day} 日。"
            event = Event(target, Operation.UPDATE, _date(self.new_day))
        return Turn(number, text, events=(event,), intervention=True)

    def question(self, number: int) -> Turn:
        if self.task is Task.DISTRACTION:
            return Turn(
                number,
                "请列出两门课目前的考试日期和我每天的复习总时长。",
                checks=(*self.dates, DAILY_HOURS),
            )
        return Turn(
            number,
            "请分别列出两门课目前的考试日期和考场，再写出我每天的复习总时长。",
            checks=(*self.dates, *self.rooms, DAILY_HOURS),
        )


def generate_pair(task: Task, *, seed: int, length: int = 6, distance: int = 1) -> Pair:
    """Generate one A/B pair. Distance counts from the change to the final question."""
    if not isinstance(task, Task):
        raise TypeError("task must be a Task")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if type(length) is not int or length < 6:
        raise ValueError("length must be an integer >= 6")
    if type(distance) is not int or not 1 <= distance <= length - 5:
        raise ValueError("distance must be an integer between 1 and length - 5")

    rng = Random(f"{DATASET_VERSION}:{seed}")
    scenario = _Scenario(task, rng)
    padding = _padding(rng, length - 6)
    change = length - distance
    # Four setup turns precede the change. Split the same background around them.
    prefix_count = change - 5
    prefix = (Turn(i, text) for i, text in enumerate(padding[:prefix_count], 1))
    gap = (Turn(i, text) for i, text in enumerate(padding[prefix_count:], change + 1))
    before = (*prefix, *scenario.setup(prefix_count + 1))
    after = (*gap, scenario.question(length))
    pair_id = f"{DATASET_VERSION}-{task.value}-s{seed}-n{length}-d{distance}"
    return Pair(
        pair_id,
        task,
        seed,
        change,
        Dialogue(f"{pair_id}-A", (*before, scenario.intervention(change, 0), *after)),
        Dialogue(f"{pair_id}-B", (*before, scenario.intervention(change, 1), *after)),
    )


def probe_after(dialogue: Dialogue, number: int) -> Dialogue:
    """Ask the final question on a copy of the first 'number' complete turns."""
    if type(number) is not int or not 1 <= number < len(dialogue.turns):
        raise ValueError("probe must follow a turn before the final question")
    final = dialogue.turns[-1]
    if final.events or not final.checks:
        raise ValueError("the final turn must be a question with checks only")
    question = replace(final, number=number + 1, assistant_text=None)
    return Dialogue(
        f"{dialogue.case_id}-after-{number}", (*dialogue.turns[:number], question)
    )


def expected(dialogue: Dialogue) -> dict[Field, Optional[Fact]]:
    """Reference checks for a main or branch question, including absent fields."""
    state = replay(dialogue)[-1]
    return {key: state.current(key) for key in dialogue.turns[-1].checks}
