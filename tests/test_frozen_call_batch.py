"""A batch of mixed frozen calls, collected through the real transport on
offline fakes and read back without a provider."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from contextlib import suppress
from typing import Any, cast

import litellm
import pytest
from pydantic import BaseModel

from catmodel.collection.answer_table import AnswerTable
from catmodel.collection.frozen_call_batch import (
    FrozenCall,
    FrozenCallOutcome,
    collect_frozen_calls,
)
from catmodel.collection.frozen_call_collection import ProviderFailed
from catmodel.config import ExecutionSettings
from catmodel.frozen_calls import (
    PARSE_ATTEMPTS,
    PROVIDER_FAILURES_PER_CALL,
    CaptureFiles,
    frozen_call_key,
    replay_call,
)
from catmodel.llm import litellm_provider
from catmodel.llm.litellm_provider import RESENDS, LiteLLMProvider
from catmodel.llm.litellm_provider import http_client as litellm_http_client
from catmodel.llm.transport import LLMProvider
from test_support.llm_fakes import (
    BackgroundRunServer,
    FakeStream,
    answer_chunks,
    chunk,
)


class Count(BaseModel):
    value: int


class Word(BaseModel):
    word: str


def parse_count(text: str) -> Count:
    return Count.model_validate_json(text)


def parse_word(text: str) -> Word:
    return Word.model_validate_json(text)


def _call(
    call_id: str,
    model: str = "model-a",
    *,
    parse: Callable[[str], BaseModel] = parse_count,
    response_model: type[BaseModel] = Count,
) -> FrozenCall:
    """One batch call whose user prompt names ``call_id``."""
    return FrozenCall(
        request={
            "call_id": call_id,
            "respondent": {
                "respondent_id": f"{model}:0",
                "model_id": model,
                "sample_index": 0,
            },
            "prompt_sha256": "a" * 64,
            "system_prompt": "Answer with JSON alone.",
            "user_prompt": f"Answer question {call_id}.",
        },
        parse_answer=parse,
        response_model=response_model,
    )


def _provider(model: str) -> LLMProvider:
    """A real stream-mechanism provider; its requests reach only the fake
    ``acompletion`` a test installs."""
    return cast(
        LLMProvider,
        LiteLLMProvider(
            api_key="fixture-key",
            provider_name="xai",
            model=model,
            max_concurrent=4,
            reasoning_effort="low",
        ),
    )


def _execution(*models: str) -> ExecutionSettings:
    return ExecutionSettings(
        samples_per_question=1,
        max_output_tokens_by_model=dict.fromkeys(models, 100),
        request_timeout_seconds=60,
        concurrency_by_model=dict.fromkeys(models, 2),
    )


type _Outcome = Callable[[int], FakeStream | BaseException]


class _PromptedAPI:
    """``acompletion`` answering each request from the call its user prompt
    names: the call's outcome factory is given how many requests the call made
    before, and returns a stream or an exception raised as the provider's
    failure. A validation retry repeats the call's name inside its feedback
    prompt, so it reaches the same factory."""

    def __init__(self, outcomes: dict[str, _Outcome]) -> None:
        self.outcomes = outcomes
        self.asked: list[str] = []

    async def __call__(self, **kwargs: Any) -> FakeStream:
        user_prompt = kwargs["messages"][-1]["content"]
        call_id = next(name for name in self.outcomes if name in user_prompt)
        turn = self.asked.count(call_id)
        self.asked.append(call_id)
        outcome = self.outcomes[call_id](turn)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _answers(text: str) -> _Outcome:
    """Completes every request with *text*."""
    return lambda _turn: FakeStream(answer_chunks(text))


def _cut_then(text: str | None, *, cuts: int) -> _Outcome:
    """Streams cut before the provider's finish reason *cuts* times, then
    *text*; every request is a cut when *text* is None."""

    def outcome(turn: int) -> FakeStream:
        if text is None or turn < cuts:
            return FakeStream([chunk("a partial answer the cut stream loses")])
        return FakeStream(answer_chunks(text))

    return outcome


def _api(monkeypatch, outcomes: dict[str, _Outcome]) -> _PromptedAPI:
    api = _PromptedAPI(outcomes)
    monkeypatch.setattr(litellm_provider, "acompletion", api)
    return api


def _collect(run, calls, providers, execution, answers=None):
    return asyncio.run(
        collect_frozen_calls(
            calls,
            run_directory=run,
            providers=providers,
            execution=execution,
            answers=answers,
        )
    )


def _files(run) -> CaptureFiles:
    return CaptureFiles(
        {str(path.relative_to(run)): path.read_bytes() for path in run.rglob("*.json")}
    )


def test_one_batch_mixes_question_kinds_across_models_and_resumes(
    tmp_path, monkeypatch
):
    """Each call carries its own parser and response model, outcomes come in
    input order, the batch writes only the calls' own records, and a second
    collection replays the stored attempts without sending."""
    api = _api(
        monkeypatch,
        {
            "call-count": _answers('{"value": 3}'),
            "call-word": _answers('{"word": "yes"}'),
        },
    )
    calls = [
        _call("call-count", "model-a"),
        _call("call-word", "model-b", parse=parse_word, response_model=Word),
    ]
    providers = [_provider("model-a"), _provider("model-b")]
    run = tmp_path / "run"
    outcomes = _collect(run, calls, providers, _execution("model-a", "model-b"))
    assert outcomes == [
        FrozenCallOutcome(answer=Count(value=3)),
        FrozenCallOutcome(answer=Word(word="yes")),
    ]
    assert sorted(api.asked) == ["call-count", "call-word"]
    # Only what collect_frozen_call writes: no plan, instrument or artifact.
    assert sorted(path.name for path in run.iterdir()) == [
        "acquisition",
        "calls",
        "parser-protocols",
    ]
    # A rerun resumes from the stored attempts and sends nothing.
    again = _collect(run, calls, providers, _execution("model-a", "model-b"))
    assert again == outcomes
    assert len(api.asked) == 2


def test_a_batch_its_providers_cannot_serve_is_refused_before_sending(
    tmp_path, monkeypatch
):
    """A call whose model has no provider, a provider roster with a duplicate
    or an extra model, execution settings that skip a model and a call listed
    twice are each refused with nothing sent or written."""
    api = _api(monkeypatch, {"call-count": _answers('{"value": 3}')})
    calls = [_call("call-count", "model-a"), _call("call-other", "model-b")]
    execution = _execution("model-a", "model-b")
    run = tmp_path / "run"
    for providers in (
        [_provider("model-a")],  # no provider for model-b
        [_provider("model-a"), _provider("model-a"), _provider("model-b")],
        [_provider("model-a"), _provider("model-b"), _provider("model-c")],
    ):
        with pytest.raises(ValueError, match="exact model roster"):
            _collect(run, calls, providers, execution)
    providers = [_provider("model-a"), _provider("model-b")]
    with pytest.raises(ValueError, match="must cover every model"):
        _collect(run, calls, providers, _execution("model-a"))
    with pytest.raises(ValueError, match="one frozen call twice"):
        _collect(
            run,
            [*calls, _call("call-count", "model-a")],
            providers,
            execution,
        )
    assert api.asked == [] and not run.exists()


def test_an_exhausted_call_gives_no_answer_and_the_rest_continue(tmp_path, monkeypatch):
    api = _api(
        monkeypatch,
        {
            "call-noise": _answers("never a JSON answer"),
            "call-count": _answers('{"value": 3}'),
        },
    )
    calls = [_call("call-noise"), _call("call-count")]
    providers = [_provider("model-a")]
    run = tmp_path / "run"
    outcomes = _collect(run, calls, providers, _execution("model-a"))
    assert outcomes == [
        FrozenCallOutcome(exhausted=True),
        FrozenCallOutcome(answer=Count(value=3)),
    ]
    assert api.asked.count("call-noise") == PARSE_ATTEMPTS
    assert api.asked.count("call-count") == 1
    # An exhausted call is not sent again: a rerun replays both outcomes.
    assert _collect(run, calls, providers, _execution("model-a")) == outcomes
    assert len(api.asked) == PARSE_ATTEMPTS + 1


def test_a_transient_failure_fails_only_its_call_and_a_rerun_sends_it_again(
    tmp_path, monkeypatch
):
    """A call the transport gives up on transiently (here a stream cut on
    every re-send) is sendable again; the other call's answer still reaches
    the caller."""
    api = _api(
        monkeypatch,
        {
            "call-flaky": _cut_then('{"value": 5}', cuts=RESENDS + 1),
            "call-count": _answers('{"value": 3}'),
        },
    )
    calls = [_call("call-flaky"), _call("call-count")]
    providers = [_provider("model-a")]
    run = tmp_path / "run"
    outcomes = _collect(run, calls, providers, _execution("model-a"))
    assert outcomes == [
        FrozenCallOutcome(provider_failed=True, sendable_again=True),
        FrozenCallOutcome(answer=Count(value=3)),
    ]
    assert api.asked.count("call-flaky") == RESENDS + 1
    # The rerun sends only the failed call, as a new attempt.
    again = _collect(run, calls, providers, _execution("model-a"))
    assert again == [
        FrozenCallOutcome(answer=Count(value=5)),
        FrozenCallOutcome(answer=Count(value=3)),
    ]
    assert api.asked.count("call-flaky") == RESENDS + 2
    assert api.asked.count("call-count") == 1


def test_a_systematic_provider_failure_stops_the_batch(tmp_path, monkeypatch):
    def unauthorized(turn: int) -> FakeStream | BaseException:
        if turn == 0:
            return litellm.AuthenticationError("invalid key", "xai", "model-a")
        return FakeStream(answer_chunks('{"value": 5}'))

    api = _api(
        monkeypatch,
        {"call-count": _answers('{"value": 3}'), "call-denied": unauthorized},
    )
    calls = [_call("call-count"), _call("call-denied")]
    providers = [_provider("model-a")]
    run = tmp_path / "run"
    with pytest.raises(ProviderFailed, match="AuthenticationError") as caught:
        _collect(run, calls, providers, _execution("model-a"))
    assert not caught.value.transient
    # The answer collected before the failure is stored; a rerun sends only
    # the failed call and the batch completes.
    outcomes = _collect(run, calls, providers, _execution("model-a"))
    assert outcomes == [
        FrozenCallOutcome(answer=Count(value=3)),
        FrozenCallOutcome(answer=Count(value=5)),
    ]
    assert api.asked.count("call-count") == 1
    assert api.asked.count("call-denied") == 2


def test_a_call_at_its_stored_failure_limit_is_refused_before_sending(
    tmp_path, monkeypatch
):
    api = _api(monkeypatch, {"call-flaky": _cut_then(None, cuts=0)})
    calls = [_call("call-flaky")]
    providers = [_provider("model-a")]
    run = tmp_path / "run"
    for stored in range(1, PROVIDER_FAILURES_PER_CALL + 1):
        outcomes = _collect(run, calls, providers, _execution("model-a"))
        assert outcomes == [
            FrozenCallOutcome(
                provider_failed=True,
                sendable_again=stored < PROVIDER_FAILURES_PER_CALL,
            )
        ]
    sent = len(api.asked)
    with pytest.raises(ValueError, match="most one call may store"):
        _collect(run, calls, providers, _execution("model-a"))
    assert len(api.asked) == sent


def test_stored_outcomes_read_back_with_no_provider(tmp_path, monkeypatch):
    """The batch's calls read back one by one from the capture's files alone:
    the stored answer, exhaustion, a provider failure a rerun would send
    again, or that nothing is stored."""
    _api(
        monkeypatch,
        {
            "call-count": _answers('{"value": 3}'),
            "call-noise": _answers("never a JSON answer"),
            "call-flaky": _cut_then(None, cuts=0),
        },
    )
    answered, exhausted, flaky = (
        _call("call-count"),
        _call("call-noise"),
        _call("call-flaky"),
    )
    run = tmp_path / "run"
    outcomes = _collect(
        run,
        [answered, exhausted, flaky],
        [_provider("model-a")],
        _execution("model-a"),
    )
    assert [row.answer is not None for row in outcomes] == [True, False, False]

    files = _files(run)
    replayed = replay_call(
        request=answered.request, files=files, parse_answer=answered.parse_answer
    )
    assert replayed.answer == Count(value=3)
    replayed = replay_call(
        request=exhausted.request, files=files, parse_answer=exhausted.parse_answer
    )
    assert replayed.answer is None and replayed.exhausted
    replayed = replay_call(
        request=flaky.request, files=files, parse_answer=flaky.parse_answer
    )
    assert replayed.answer is None and replayed.provider_failures == 1
    assert not replayed.exhausted and not replayed.failed
    # A call the batch never collected stored nothing.
    never_collected = _call("call-never")
    assert files.call_records(frozen_call_key(never_collected.request)) == ()


def test_an_answer_table_answers_a_second_batch_without_sending(tmp_path, monkeypatch):
    api = _api(monkeypatch, {"call-count": _answers('{"value": 3}')})
    table = AnswerTable(tmp_path / "answers")
    calls = [_call("call-count")]
    providers = [_provider("model-a")]
    first = _collect(
        tmp_path / "first", calls, providers, _execution("model-a"), answers=table
    )
    assert first == [FrozenCallOutcome(answer=Count(value=3))]
    assert len(api.asked) == 1
    # A new run directory with the same table reuses the stored response.
    again = _collect(
        tmp_path / "again", calls, providers, _execution("model-a"), answers=table
    )
    assert again == first
    assert len(api.asked) == 1
    row = json.loads(
        next((tmp_path / "again").glob("calls/*/attempt-001.json")).read_bytes()
    )
    assert row["reused_from_answer_table"] is True


def test_only_the_batch_s_own_stored_calls_gate_collection(tmp_path, monkeypatch):
    """The stored-failure refusal reads only the batch's calls: a malformed
    record of some other call in the run directory blocks nothing."""
    api = _api(monkeypatch, {"call-count": _answers('{"value": 3}')})
    run = tmp_path / "run"
    other = run / "calls" / ("f" * 64)
    other.mkdir(parents=True)
    (other / "attempt-001.json").write_bytes(b"not a JSON record {")
    outcomes = _collect(
        run, [_call("call-count")], [_provider("model-a")], _execution("model-a")
    )
    assert outcomes == [FrozenCallOutcome(answer=Count(value=3))]
    assert api.asked == ["call-count"]


def test_a_stopped_batch_cancels_the_server_side_runs_it_opened(tmp_path, monkeypatch):
    """A systematic failure cancels the batch's other calls locally and their
    background runs at the provider, so a stopped batch leaves no billable
    run behind, with no wrapper around the batch."""
    monkeypatch.setattr(litellm_provider, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(litellm_provider, "_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(litellm_provider, "http_client", litellm_http_client)
    for entry_point in ("aresponses", "aget_responses", "acancel_responses"):
        monkeypatch.setattr(
            litellm_provider, entry_point, getattr(litellm, entry_point)
        )
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    # The server holds every submitted run open and refuses the second
    # submission with a 401, half a second late.
    with BackgroundRunServer(
        lambda _instructions, _question: '{"value": 3}', hold=True, reject_after=1
    ) as server:
        provider = cast(
            LLMProvider,
            LiteLLMProvider(
                api_key="sk-offline",
                provider_name="openai",
                model="model-a",
                max_concurrent=4,
                reasoning_effort="low",
                api_base=server.url,
            ),
        )
        calls = [_call("call-held"), _call("call-denied")]
        with pytest.raises(ProviderFailed) as caught:
            _collect(tmp_path / "run", calls, [provider], _execution("model-a"))
        assert not caught.value.transient
        assert len(server.submitted) == 1
        assert server.cancelled == server.submitted


def _background_provider(model: str, api_base: str) -> LLMProvider:
    return cast(
        LLMProvider,
        LiteLLMProvider(
            api_key="sk-offline",
            provider_name="openai",
            model=model,
            max_concurrent=4,
            reasoning_effort="low",
            api_base=api_base,
        ),
    )


def test_a_finished_batch_cancels_only_the_runs_its_own_calls_opened(
    tmp_path, monkeypatch
):
    """Two batches share one event loop: one completing, one still polling a
    held background run. The finished batch's cleanup leaves the other's run
    open; cancelling the waiting batch then cancels its own run."""
    monkeypatch.setattr(litellm_provider, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(litellm_provider, "_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(litellm_provider, "http_client", litellm_http_client)
    for entry_point in ("aresponses", "aget_responses", "acancel_responses"):
        monkeypatch.setattr(
            litellm_provider, entry_point, getattr(litellm, entry_point)
        )
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    answer = '{"value": 3}'
    with (
        BackgroundRunServer(lambda _i, _q: answer, hold=True) as held,
        BackgroundRunServer(lambda _i, _q: answer) as quick,
    ):

        async def scenario() -> None:
            waiting = asyncio.ensure_future(
                collect_frozen_calls(
                    [_call("call-held", "model-a")],
                    run_directory=tmp_path / "a",
                    providers=[_background_provider("model-a", held.url)],
                    execution=_execution("model-a"),
                )
            )
            # The first poll proves the client read the submission reply, so
            # the run is registered in the waiting batch's registry.
            deadline = time.monotonic() + 30
            while not held.polled:
                assert time.monotonic() < deadline, "the held run was never polled"
                await asyncio.sleep(0.01)
            done = await collect_frozen_calls(
                [_call("call-quick", "model-b")],
                run_directory=tmp_path / "b",
                providers=[_background_provider("model-b", quick.url)],
                execution=_execution("model-b"),
            )
            assert done == [FrozenCallOutcome(answer=Count(value=3))]
            # The finished batch cancelled nothing of the waiting batch's.
            assert held.cancelled == [] and not waiting.done()
            waiting.cancel()
            with suppress(asyncio.CancelledError):
                await waiting

        asyncio.run(scenario())
        # The cancelled batch cancelled its own run on its way out.
        assert held.cancelled == held.submitted and len(held.submitted) == 1
