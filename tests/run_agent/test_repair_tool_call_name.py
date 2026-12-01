"""Tool selection preserves identity; an unavailable spelling cannot pick a neighboring action."""
from types import SimpleNamespace

import pytest

from run_agent import AIAgent


def agent_with(*names):
    agent = SimpleNamespace(valid_tool_names=set(names))
    agent._repair_tool_call = AIAgent._repair_tool_call.__get__(agent, AIAgent)
    return agent


@pytest.mark.parametrize(("proposed", "expected"), [
    ("browser_click", "browser_click"),
    ("BrowserClick", "browser_click"),
    ("BROWSER_CLICK", "browser_click"),
    ("browser-click", "browser_click"),
    ("write file", "write_file"),
    ("HTTPServerStatus", "http_server_status"),
    ("execute_code", "execute_code"),
    ("session_search", "session_search"),
    ("plugin__version.2", "plugin__version.2"),
])
def test_exact_or_unambiguous_format(proposed, expected):
    assert agent_with(expected)._repair_tool_call(proposed) == expected


@pytest.mark.parametrize("proposed", [
    "", None, "work_stop", "work_strat", "schedule_cancel", "work_start_tool",
    '"terminal"', 'terminal"', 'terminal" parameter="command" string="true',
    "terminal<other>", "work/Start", "work\nstart", "wоrk_start",
])
def test_unknown_or_malformed_names_are_not_repaired(proposed):
    agent = agent_with("work_start", "schedule_list", "terminal")
    assert agent._repair_tool_call(proposed) is None


def test_exact_name_wins_and_ambiguous_format_is_rejected():
    agent = agent_with("foo-bar", "foo_bar")
    assert agent._repair_tool_call("foo-bar") == "foo-bar"
    assert agent._repair_tool_call("foo_bar") == "foo_bar"
    assert agent._repair_tool_call("FooBar") is None


@pytest.mark.parametrize("valid_neighbor", [False, True])
def test_validation_keeps_unknown_calls_out_of_dispatch(valid_neighbor):
    from agent.turn_tool_validation import validate_tool_calls

    agent = agent_with("work_start", "schedule_list")
    agent._uniquify_tool_call_ids = lambda _: None
    agent._buffer_vprint = lambda _: None
    agent._build_assistant_message = lambda *_: {"role": "assistant", "content": ""}
    agent._invalid_tool_retries = 0
    agent.log_prefix = ""
    names = ["work_stop", "schedule_cancel"] + (["ScheduleList"] if valid_neighbor else [])
    calls = [SimpleNamespace(id=str(i), function=SimpleNamespace(name=n, arguments="{}")) for i, n in enumerate(names)]
    verdict = validate_tool_calls(agent, SimpleNamespace(tool_calls=calls), "tool_calls",
                                  messages=[], conversation_history=[], api_call_count=1, effective_task_id=None)
    assert [tc.function.name for tc in calls[:2]] == ["work_stop", "schedule_cancel"]
    assert verdict.mixed_invalid_batch is valid_neighbor
    assert verdict.action == ("ok" if valid_neighbor else "continue")
    assert [tc.function.name for tc in calls if tc.function.name in agent.valid_tool_names] == (
        ["schedule_list"] if valid_neighbor else []
    )
