"""The compacted revision passes the same resident admission and publication gates."""

import copy
import json
import socket
import threading

import pytest

from castlearq._prolonged_chat import ProlongedTurn, ProlongedTurnError
from tests.test_generation_diagnostics import runtime
from tests.test_observed_chat_stream import _chunk, _text, _wire
from tests.test_openai_compat import (
    FIXTURE_TOOL, _AUTH, _CHAT, _HTTP, adapter, chunks, client, is_ready, post_body, posts,
    request, upstream_stream, wait_for,
)
from tests.test_openai_resident import resident_finish


_FIELD = "castlearq_compaction"
_COUNT = _CHAT + "/input_tokens"
_ERASE = "/slots/0?action=erase"
_HISTORY = [
    {"role": "system", "content": "Preserve the required output format."},
    {"role": "user", "content": "Old discardable data."},
    {"role": "assistant", "content": "Old result."},
    {"role": "user", "content": "The agreed environment is cobalt."},
    {"role": "assistant", "content": "Cobalt accepted."},
    {"role": "user", "content": "Which environment did we agree on?"},
]


def body(messages=_HISTORY, *, discarded=(0,), **options):
    return post_body(messages=messages, max_tokens=16,
                     **{_FIELD: {"discardable_turns": list(discarded)}}, **options)


@pytest.mark.parametrize("tokens", [20, 16366, 16367])
def test_under_or_at_limit_preserves_the_complete_history(adapter, tokens):
    with adapter(resident=True, count=tokens) as (server, state, _):
        code, result, _ = request(server, "POST", _CHAT, body())
        assert code == 200 and _FIELD not in result
        calls = posts(state)
        assert [route for route, _, _ in calls] == [_COUNT, _CHAT, _ERASE]
        assert calls[0][1] == calls[1][1]
        assert calls[1][1]["messages"] == _HISTORY


@pytest.mark.parametrize("window", [16384, 32768])
def test_overflow_recounts_the_revision_and_balances_the_slot(adapter, window):
    config = {} if window == 16384 else dict(resident_context=window, reported_context=window, model_context=window)
    original = copy.deepcopy(_HISTORY)
    with adapter(resident=True, **config) as (server, state, _):
        state.next_count = iter((window, window - 17)).__next__
        pid = state.processes[0].pid
        code, result, _ = request(server, "POST", _CHAT, body(original))
        assert code == 200
        assert result[_FIELD] == {"initial_input_tokens": window, "compacted_input_tokens": window - 17,
                                  "discarded_turns": [0]}
        assert result["usage"]["prompt_tokens"] == window - 17
        calls = posts(state)
        assert [route for route, _, _ in calls] == [_COUNT, _COUNT, _CHAT, _ERASE]
        assert calls[0][1]["messages"] == original == _HISTORY
        assert calls[1][1] == calls[2][1]
        assert calls[2][1]["messages"] == _HISTORY[:1] + _HISTORY[3:]
        wait_for(lambda: is_ready(server))
        assert state.processes[0].pid == pid and state.tokens == 0


@pytest.mark.parametrize(("recount", "status", "problem"), [
    (16368, 400, "context_length_exceeded"), (None, 502, "generation_failed"),
])
def test_recount_failure_never_generates_or_publishes(adapter, recount, status, problem):
    with adapter(resident=True) as (server, state, _):
        state.next_count = iter((16384, recount)).__next__
        original = copy.deepcopy(_HISTORY)
        code, result, _ = request(server, "POST", _CHAT, body(original))
        assert code == status and result["error"]["code"] == problem and _FIELD not in result
        assert [route for route, _, _ in posts(state)] == [_COUNT, _COUNT]
        assert original == _HISTORY


@pytest.mark.parametrize("resident", [False, True])
def test_compatibility_has_no_implicit_compaction(adapter, resident):
    with adapter(resident=resident, count=16384) as (server, state, _):
        code, result, _ = request(server, "POST", _CHAT, body() if not resident else post_body(messages=_HISTORY))
        assert code == 400 and _FIELD not in result
        assert [route for route, _, _ in posts(state)] == ([_COUNT] if resident else [])


@pytest.mark.parametrize("indexes", [[], [True], [-1], [0, 0], [2]])
def test_only_explicit_completed_rounds_are_eligible(adapter, indexes):
    with adapter(resident=True) as (server, state, _):
        assert request(server, "POST", _CHAT, body(discarded=indexes))[0] == 400
        assert not posts(state)


def tool_history(call_id, user):
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": "get_fixture_value", "arguments": '{"code":"COBALT_17"}'},
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": "VERDE_483"},
    ]


def test_tool_rounds_remain_atomic_and_definitions_are_recounted(adapter):
    current_round = tool_history("RevisionB02", "Current dispatch")
    historical_round = tool_history("RevisionA01", "Discardable dispatch") + [
        {"role": "assistant", "content": "Previous final answer"},
    ]
    messages = _HISTORY[:1] + historical_round + current_round
    with adapter(resident=True, tools=True) as (server, state, _):
        state.next_count = iter((17000, 180)).__next__
        code, result, _ = request(server, "POST", _CHAT, body(messages, tools=[FIXTURE_TOOL]))
        assert code == 200 and result[_FIELD]["compacted_input_tokens"] == 180
        calls = posts(state)
        assert [route for route, _, _ in calls] == [_COUNT, _COUNT, _CHAT, _ERASE]
        assert calls[0][1]["messages"] == messages
        assert calls[1][1] == calls[2][1]
        assert calls[0][1]["tools"] == calls[2][1]["tools"]
        assert calls[2][1]["messages"] == _HISTORY[:1] + current_round


def test_sse_compaction_report_is_only_in_success_terminal(adapter, runtime):
    with adapter(resident=True) as (server, state, _):
        state.next_count = iter((17000, 20)).__next__
        with upstream_stream(runtime, state, _chunk(_text("cobalt"))) as wire:
            conn, response = client(server, "POST", _CHAT, body(stream=True, stream_options={"include_usage": True}))
            try:
                records = chunks(response)
                assert response.status == 200
                assert _FIELD not in next(records) and _FIELD not in next(records)
                wire.sendall(_wire(resident_finish()))
                terminal, usage, done = list(records)
                assert terminal[_FIELD]["discarded_turns"] == [0]
                assert usage["usage"]["prompt_tokens"] == 20 and done == "[DONE]"
            finally:
                response.close()
                conn.close()


def test_disconnect_during_recount_cannot_send_late_generation(adapter):
    entered, release = threading.Event(), threading.Event()
    counts = iter((16384, 20))

    def next_count():
        value = next(counts)
        if value == 20:
            entered.set()
            assert release.wait(3)
        return value

    with adapter(resident=True) as (server, state, _):
        state.next_count = next_count
        conn = _HTTP("127.0.0.1", server.server_port, timeout=4)
        try:
            conn.request("POST", _CHAT, json.dumps(body()), {**_AUTH, "Content-Type": "application/json"})
            assert entered.wait(3)
            conn.sock.shutdown(socket.SHUT_RDWR)
        finally:
            conn.close()
            release.set()
        wait_for(lambda: state.processes[0].poll() is not None)
        assert [route for route, _, _ in posts(state)] == [_COUNT, _COUNT]


def test_recount_shares_the_original_count_deadline():
    now = 1000.0
    operation = ProlongedTurn(now, lambda: None, lambda: None, lambda: False, clock=lambda: now)
    assert operation.begin_count() == 1005.0
    now += 4.0
    assert operation.begin_count() == 1005.0
    now += 1.0
    with pytest.raises(ProlongedTurnError) as error:
        operation.begin_count()
    assert error.value.reason == "count_timeout"
