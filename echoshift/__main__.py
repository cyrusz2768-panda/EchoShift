"""Print the exam case's annotated changes and final reference checks."""

import argparse
from typing import Optional

from .exam import exam_dialogue
from .protocol import Dialogue
from .reference import Fact, Status, replay


def _describe(fact: Fact) -> str:
    if fact.status is Status.WITHDRAWN:
        return "已撤回"
    if fact.status is Status.PENDING:
        return "待确认（" + "、".join(map(str, fact.candidates)) + "）"
    return str(fact.value)


def print_replay(dialogue: Dialogue) -> None:
    for turn, state in zip(dialogue.turns, replay(dialogue)):
        print(f"R{turn.number}  {turn.user_text}")
        for event in turn.events:
            versions = state.history[event.field]
            change = _describe(versions[-1])
            if len(versions) > 1:
                change = f"{_describe(versions[-2])} → {change}"
            print(f"    {event.field} = {change}")
        for key in turn.checks:
            fact = state.current(key)
            expected = _describe(fact) if fact is not None else "未提供"
            print(f"    {key} = {expected}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python3 -m echoshift", description="逐轮回放 EchoShift 考试示例"
    )
    parser.add_argument("--cancel-exam", action="store_true", help="R5 改为取消考试")
    print_replay(exam_dialogue(cancel_exam=parser.parse_args(argv).cancel_exam))


if __name__ == "__main__":
    main()
