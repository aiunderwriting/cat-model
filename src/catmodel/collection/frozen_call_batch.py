"""Collect a caller-supplied batch of frozen calls, one outcome per call.

``collect_frozen_calls`` is the batch form of ``collect_frozen_call``: the
caller freezes whatever plan or instrument binds the batch together, then
hands over the calls, the providers and the execution settings. Each call
carries its own request, parser and response model, so one batch can mix
question kinds. Requests go through one ``CollectionScheduler`` lane per
model and resume from the attempts the run directory stores; nothing is
written beyond what ``collect_frozen_call`` writes for each call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from catmodel.collection.collection_scheduler import CollectionScheduler
from catmodel.collection.frozen_call_collection import (
    ProviderFailed,
    ValidationAttemptsExhausted,
    collect_frozen_call,
)
from catmodel.frozen_calls import PROVIDER_FAILURES_PER_CALL, frozen_call_key
from catmodel.json_io import strict_json_loads
from catmodel.llm.transport import scoped_open_runs, with_open_runs_cancelled

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel

    from catmodel.collection.answer_table import AnswerTable
    from catmodel.config import ExecutionSettings
    from catmodel.llm.transport import LLMProvider


@dataclass(frozen=True)
class FrozenCall:
    """One call of a batch: its frozen request and the parser contract its
    responses are validated against, exactly as ``collect_frozen_call`` takes
    them. Calls of one batch may carry different parsers and response models."""

    request: dict[str, Any]
    parse_answer: Callable[[str], BaseModel]
    response_model: type[BaseModel]


@dataclass(frozen=True)
class FrozenCallOutcome:
    """How one call of a batch ended.

    Exactly one holds: the call was answered (``answer`` is the parsed
    answer), it exhausted its validation attempts (``exhausted``; a rerun
    does not send it again), or it failed transiently at the provider
    (``provider_failed``). ``sendable_again`` then says whether a rerun in
    the same run directory sends the failed call again: it is False once the
    call stored its last allowed failure (``PROVIDER_FAILURES_PER_CALL``),
    when the call needs a new run directory instead."""

    answer: BaseModel | None = None
    exhausted: bool = False
    provider_failed: bool = False
    sendable_again: bool = False


def _first(error: BaseException) -> BaseException:
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


def _stored_provider_failures(run_directory: Path, key: str) -> int:
    """How many stored attempts of one call failed at the provider, counted
    as ``failed_calls`` counts them but reading only that call's records,
    behind the path checks ``collect_frozen_call`` makes."""
    call = run_directory / "calls" / key
    if (
        (run_directory / "calls").is_symlink()
        or call.is_symlink()
        or not call.resolve().is_relative_to(run_directory.resolve())
    ):
        raise ValueError(
            "frozen call paths cannot follow symbolic links or escape their run"
        )
    if not call.is_dir():
        return 0
    rows = sorted(call.glob("attempt-*.json"))
    if any(row.is_symlink() for row in rows):
        raise ValueError("frozen response records cannot follow symbolic links")
    return sum(
        strict_json_loads(row.read_bytes()).get("raw_response") is None for row in rows
    )


async def collect_frozen_calls(
    calls: Sequence[FrozenCall],
    *,
    run_directory: Path,
    providers: Sequence[LLMProvider],
    execution: ExecutionSettings,
    answers: AnswerTable | None = None,
) -> list[FrozenCallOutcome]:
    """Collect a batch of frozen calls; one ``FrozenCallOutcome`` per call,
    in input order.

    The caller supplies the providers and the execution settings: nothing is
    built and no credential is read here. ``providers`` must hold exactly one
    provider per model the batch's calls name, and ``execution`` a
    concurrency ceiling and output budget for each; anything else is an error
    raised before anything is sent, as is a batch that holds one frozen call
    twice. Each call is collected with ``collect_frozen_call``, resuming from
    the attempts ``run_directory`` stores and reading and feeding the answer
    table ``answers`` when one is given; the batch writes nothing of its own.

    Requests go to each model through one scheduler lane, so a batch sends at
    most the model's ceiling at once, and each call takes a turn to prepare
    (``CollectionScheduler.turn``), so a large batch does not hold the event
    loop while exchanges are in flight. A call that exhausts its validation
    attempts gives no answer and stops no other call, and a transient
    provider failure, once the transport's own retries ran out, fails only
    its call: its outcome says whether a rerun sends it again
    (``sendable_again``), and every answer the other calls got still reaches
    the caller. A systematic provider failure, such as a 400 or 401, and any
    defect, such as a parser raising an error replay could not re-derive,
    cancels the batch and is raised as itself. A call of the batch that
    already stored ``PROVIDER_FAILURES_PER_CALL`` provider failures is
    refused before anything is sent and needs a new run directory; what the
    directory stores for other calls is not read.

    However the batch ends, it then asks the provider to cancel every
    server-side run its own calls registered and still hold open
    (``with_open_runs_cancelled`` over the batch's own registry,
    ``scoped_open_runs``). That cleanup is best effort: a run is registered
    only once the provider answered its submission, and a cancellation that
    fails or goes unanswered is logged, not raised (``cancel_open_runs``). A
    batch that shares its process with other collections touches only its
    own runs.

    The batch is read back without a provider one call at a time: replaying a
    call's stored records (``replay_call`` over the run directory's files,
    ``CaptureFiles``) gives its stored outcome, and a call with no records
    stored nothing.
    """
    by_model = {provider.model_id: provider for provider in providers}
    expected = {call.request["respondent"]["model_id"] for call in calls}
    if len(by_model) != len(providers) or set(by_model) != expected:
        raise ValueError("providers must match the exact model roster of the batch")
    if not expected <= set(execution.concurrency_by_model):
        raise ValueError(
            "execution settings must cover every model of the batch's calls"
        )
    keys = [frozen_call_key(call.request) for call in calls]
    if len(set(keys)) != len(keys):
        raise ValueError("a batch cannot collect one frozen call twice")
    final = []
    for key in keys:
        # Reading a call's stored attempts holds the event loop: one call per
        # iteration, with the loop served in between, so exchanges another
        # collection has in flight are read while a large batch resumes.
        await asyncio.sleep(0)
        if _stored_provider_failures(run_directory, key) >= PROVIDER_FAILURES_PER_CALL:
            final.append(key)
    final.sort()
    if final:
        raise ValueError(
            f"{len(final)} calls of the batch failed at the provider "
            f"{PROVIDER_FAILURES_PER_CALL} times, the most one call may store; "
            f"start a new run: {', '.join(final)}"
        )
    scheduler = CollectionScheduler(
        {model: execution.concurrency_by_model[model] for model in expected}
    )

    async def one(index: int, call: FrozenCall) -> FrozenCallOutcome:
        # Replaying and freezing a request hold the event loop: one request
        # at a time, with the loop served in between.
        await scheduler.turn()
        provider = scheduler.provider(
            by_model[call.request["respondent"]["model_id"]], (index,)
        )
        try:
            answer = await collect_frozen_call(
                run_directory=run_directory,
                request=call.request,
                provider=provider,
                config=execution,
                parse_answer=call.parse_answer,
                response_model=call.response_model,
                answers=answers,
            )
        except ValidationAttemptsExhausted:
            return FrozenCallOutcome(exhausted=True)
        except ProviderFailed as failure:
            if not failure.transient:
                raise
            failures = _stored_provider_failures(
                run_directory, frozen_call_key(call.request)
            )
            return FrozenCallOutcome(
                provider_failed=True,
                sendable_again=failures < PROVIDER_FAILURES_PER_CALL,
            )
        return FrozenCallOutcome(answer=answer)

    async def together() -> list[FrozenCallOutcome]:
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(one(index, call))
                    for index, call in enumerate(calls)
                ]
        except BaseExceptionGroup as failure:
            raise _first(failure) from None
        return [task.result() for task in tasks]

    with scoped_open_runs():
        return await with_open_runs_cancelled(together())
