"""One job is one independent M4 run for a complete A/B pair."""

from dataclasses import dataclass
from pathlib import Path
from random import Random

from ..answer import strict_json
from ..models import ModelConfig, sensitive
from ..ollama import SCHEMA, TAGS, VERSION, profile, validate_profile
from ..runner import PROMPTS, RunPlan, digest
from ..scoring import EVAL_VERSION
from ..synthetic import DATASET_VERSION

CONFIG = Path("experiments/m7.json")
LOCAL_CONFIG = Path("experiments/m7-local.json")
MOCKS = ("mock-correct-v1", "mock-stale-v1")
MODELS = ("gpt-5.4-mini-2026-03-17", "gpt-5.4-2026-03-05")
TASKS = ("anchor", "addition", "deletion", "conflict", "distraction")
LENGTHS = ("short", "medium", "near", "long")
DISTANCES = ("near", "gap4", "anchor", "gap16")
CELLS = set(TASKS + LENGTHS + DISTANCES) | {
    "partial",
    "hidden",
    "check",
    "interactive",
    "repeat2",
    "repeat3",
}


@dataclass(frozen=True)
class Job:
    phase: str
    model: str
    cell: str
    seed: int
    plan: RunPlan

    @property
    def key(self):
        return f"{self.model}/{self.cell}/{self.seed}"


def load_config(path=CONFIG):
    raw = path.read_text(encoding="utf-8")
    if sensitive(raw):
        raise ValueError("unexpected credential")
    cfg = strict_json(raw)
    local = cfg["version"] == VERSION
    if local:
        if (
            models_for(cfg, "pilot") != TAGS
            or "models_usd_per_million" in cfg
            or cfg["pilot_seeds"] != [901]
            or cfg["compat_seeds"] != [900]
        ):
            raise ValueError("unexpected local study")
        for tag in TAGS:
            validate_profile(
                ModelConfig(name=tag, **cfg["settings"]), profile(cfg, tag)
            )
    elif cfg["version"] != "m7-v1" or set(cfg["models_usd_per_million"]) != set(MODELS):
        raise ValueError("unexpected protocol")
    if set(cfg["cells"]) != CELLS:
        raise ValueError("unexpected conditions")
    settings = ModelConfig(name=models_for(cfg, "pilot")[0], **cfg["settings"])
    if settings.retries or settings.endpoint:
        raise ValueError("unexpected transport settings")
    pools = [
        seeds(cfg, phase) for phase in ("pilot", "main", "compat" if local else "demo")
    ]
    if not all(pools) or sum(map(len, pools)) != len(set().union(*pools)):
        raise ValueError("empty or overlapping seeds")
    if not 0 < cfg["subset_count"] <= cfg["main_count"]:
        raise ValueError("invalid subset")
    seen = set()
    for name, cell in cfg["cells"].items():
        if set(cell) - {
            "length",
            "distance",
            "task",
            "mode",
            "prompt_version",
            "context_turns",
            "repeat",
            "subset",
        }:
            raise ValueError("unexpected cell parameter")
        plan = pair_plan(cell, 0)
        if cell.get("subset", False) != (name in ("interactive", "repeat2", "repeat3")):
            raise ValueError("unexpected seed subset")
        if cell.get("repeat", 1) != {"repeat2": 2, "repeat3": 3}.get(name, 1):
            raise ValueError("invalid replicate")
        key = (plan, cell.get("repeat", 1))
        if key in seen or (
            "repeat" in cell and plan != pair_plan(cfg["cells"]["anchor"], 0)
        ):
            raise ValueError("duplicate condition or unpaired repeat")
        seen.add(key)
    return cfg


def study_id(cfg):
    if cfg["version"] == VERSION:
        return digest([cfg, PROMPTS, DATASET_VERSION, EVAL_VERSION, SCHEMA])
    return digest([cfg, PROMPTS, DATASET_VERSION, EVAL_VERSION, MODELS, MOCKS])


def models_for(cfg, phase):
    if cfg["version"] == VERSION:
        return tuple(item["name"] for item in cfg["models"])
    return MOCKS if phase == "demo" else MODELS


def seeds(cfg, phase):
    if phase == "main":
        start = cfg["main_first_seed"]
        return list(range(start, start + cfg["main_count"]))
    if phase not in ("compat" if cfg["version"] == VERSION else "demo", "pilot"):
        raise ValueError("invalid phase")
    return cfg[phase + "_seeds"]


def pair_plan(cell, seed):
    options = dict(cell)
    options.pop("subset", None)
    options.pop("repeat", None)
    return RunPlan(
        seeds=(seed,),
        lengths=(options.pop("length"),),
        distances=(options.pop("distance"),),
        tasks=(options.pop("task", "update"),),
        **options,
    )


def included(cfg, phase, index, cell):
    if phase == "compat":
        return cell == cfg["cells"]["short"]
    if phase == "pilot":
        return "repeat" not in cell
    return phase != "main" or not cell.get("subset") or index < cfg["subset_count"]


def jobs(cfg, phase):
    """Local inference groups by model so only one set of weights is resident."""
    if cfg["version"] == VERSION:
        queue = list(_schedule(cfg, phase))
        for name in models_for(cfg, phase):
            yield from (job for job in queue if job.model == name)
    else:
        yield from _schedule(cfg, phase)


def _schedule(cfg, phase):
    rng = Random(cfg["order_seed"])
    pool = seeds(cfg, phase)
    blocks = list(enumerate(pool))
    rng.shuffle(blocks)
    for index, seed in blocks:
        cells = sorted(cfg["cells"])
        rng.shuffle(cells)
        for pos, name in enumerate(cells):
            cell = cfg["cells"][name]
            if not included(cfg, phase, index, cell):
                continue
            models = models_for(cfg, phase)
            plan = pair_plan(cell, seed)
            for model in models[::-1] if (index + pos) % 2 else models:
                yield Job(phase, model, name, seed, plan)
