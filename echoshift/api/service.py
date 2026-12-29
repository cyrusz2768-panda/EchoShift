"""Admission, bounded background execution and publication of complete reports."""

import re
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from itertools import product
from threading import BoundedSemaphore, Condition, Event, Thread

from ..chat import ChatCompletions
from ..models import ModelClient, ModelError, decode_escapes, sensitive
from ..offline import MockModel
from ..runner import RunPlan, iter_cases, summarize_run, trace_header
from .config import Settings
from .schemas import APIError, CreateRun, Estimate, Summary
from .store import Stopped, Store

# Reject an entire observation before scoring or extending history. Redacting
# already graded fields would break M4 checksums and change the replayed grade.
_PRIVATE = re.compile(
    r"""(?ix)
    (?:api[_\s-]?key|authorization|password|passwd|secret|token|cookie|密码|密钥)
    (?:["']|\s*[:=：]) | [\w.+-]{1,64}@[\w.-]+\.[a-z]{2,} | (?<!\d)1[3-9]\d{9}(?!\d)
    | /(?:Users|home|private|tmp|var|etc|root|opt)/ | [a-z]:[\\/] | traceback\s*\(
    """
)


class GuardedModel:
    def __init__(self, adapter, paid_token):
        self.adapter = adapter
        self.config = adapter.config
        self.paid_token = paid_token

    def complete(self, messages):
        reply = self.adapter.complete(messages)
        for text in (reply.text, reply.refusal, reply.response_model):
            if isinstance(text, str):
                decoded = decode_escapes(text)
                if (
                    _PRIVATE.search(decoded)
                    or sensitive(decoded)
                    or (
                        self.paid_token
                        and any(
                            self.paid_token.get_secret_value() in value
                            for value in (text, decoded)
                        )
                    )
                ):
                    raise ModelError("sensitive_response")
        return reply


def cost(plan: RunPlan) -> tuple[int, int]:
    """Worst-case attempts, including main prefixes and every independent probe."""
    sides = 2 * len(plan.seeds) * len(plan.tasks)
    samples = sides * len(plan.lengths) * len(plan.distances)
    calls = samples * len(plan.checkpoints)
    if plan.mode == "interactive":
        for length, distance in product(plan.lengths, plan.distances):
            prefix = {
                "before": length - distance - 1,
                "after": length - distance,
                "final": length - 1,
            }
            calls += sides * prefix[plan.checkpoints[-1]]
    return samples, calls


class RunService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = Store(settings.database)
        self.slots = BoundedSemaphore(settings.workers)
        self.ready = Condition()
        self.stopping = Event()

    @contextmanager
    def lifespan(self):
        with self.store.lifespan():
            self.stopping.clear()
            workers = [
                Thread(target=self._worker, daemon=True)
                for _ in range(self.settings.workers)
            ]
            for worker in workers:
                worker.start()
            try:
                yield
            finally:
                with self.ready:
                    self.stopping.set()
                    self.ready.notify_all()
                for worker in workers:
                    worker.join()

    def estimate(self, plan: RunPlan) -> Estimate:
        cfg = self.settings
        samples, calls = cost(plan)
        return Estimate(
            total_samples=samples,
            planned=samples * len(plan.checkpoints),
            call_budget=calls,
            max_turns=cfg.max_turns,
            max_samples=cfg.max_samples,
            max_calls=cfg.max_calls,
            within_budget=(
                max(plan.lengths) <= cfg.max_turns
                and (plan.context_turns or 0) <= cfg.max_turns
                and samples <= cfg.max_samples
                and calls <= cfg.max_calls
            ),
        )

    def submit(self, owner, request: CreateRun, authorization: str):
        cfg = self.settings
        plan = request.to_plan()
        estimate = self.estimate(plan)
        if not estimate.within_budget:
            raise APIError(422, "budget_exceeded")
        if request.provider != "mock" and (
            not request.allow_paid
            or not cfg.paid_token
            or request.provider not in cfg.providers
            or not authorization.isascii()
            or not secrets.compare_digest(
                authorization, cfg.paid_token.get_secret_value()
            )
        ):
            raise APIError(403, "provider_denied")
        job = self.store.enqueue(
            owner,
            plan,
            request.provider,
            request.scenario if request.provider == "mock" else None,
            estimate.total_samples,
            estimate.call_budget,
            cfg.max_pending,
        )
        with self.ready:
            self.ready.notify()
        return job

    def _worker(self):
        pending_failure = None
        while not self.stopping.is_set():
            try:
                # Keep the claimed ID across SQLite errors. Only retry the
                # conditional failure write, never the model calls.
                if pending_failure is not None:
                    self.store.fail(pending_failure)
                    pending_failure = None
                with self.ready:
                    if self.stopping.is_set():
                        return
                    job = self.store.claim()
                    if job is None:
                        self.ready.wait()
                        continue
                try:
                    self._evaluate(job)
                except Stopped:
                    pass
                except Exception:  # noqa: BLE001 - isolate each job
                    # Neither third-party errors nor internal paths belong in jobs/logs.
                    pending_failure = job["run_id"]
            except sqlite3.Error:
                # Transient storage failures must not permanently remove a worker.
                self.stopping.wait(1)

    def _evaluate(self, job):
        run_id = job["run_id"]
        plan = RunPlan(**job["plan"])
        if job["provider"] == "mock":
            model = MockModel(job["scenario"])
        else:
            config = self.settings.providers[job["provider"]].config()
            model = ChatCompletions(config, allow_paid=True)
        public = {
            **asdict(model.config),
            "adapter": type(model).__name__,
            "endpoint": None,
        }
        header = trace_header(plan, public, run_id)
        client = ModelClient(
            GuardedModel(model, self.settings.paid_token), slots=self.slots
        )
        remaining = job["call_budget"]

        def invoke(messages):
            nonlocal remaining
            if self.stopping.is_set():
                raise Stopped
            self.store.check_running(run_id)
            if remaining < 1 or model.config.retries:
                raise ValueError("attempt budget exhausted")
            remaining -= 1
            return client.invoke(messages)

        calls, results = [], []
        for case, observations, grades in iter_cases(plan, invoke):
            self.store.append(run_id, case, observations, grades)
            # M3 needs counts and pair identity, never transcripts or field history.
            for row in grades:
                results.append(
                    {
                        k: row[k]
                        for k in (
                            "status",
                            "pair_id",
                            "checkpoint",
                            "variant",
                            "request_id",
                            "passed",
                            "metrics",
                            "outcome",
                        )
                    }
                    | {"evidence": {"all_visible": row["evidence"]["all_visible"]}}
                )
            calls.extend(
                {k: c[k] for k in ("retry_count", "error", "usage")}
                for c in observations
            )
        summary = summarize_run(results, calls)
        Summary.model_validate(summary)
        self.store.succeed(run_id, {**header, "summary": summary})
