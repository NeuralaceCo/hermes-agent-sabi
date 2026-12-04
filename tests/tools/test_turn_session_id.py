"""Cap (A195): every process a turn spawns carries THAT turn's ``HERMES_SESSION_ID``.

One gateway serves several turns at once. cap-cli stamps what it does with the session it reads
from its env, so a child that reads a sibling turn's id (or the last-writer-wins ``os.environ``
mirror) files its work under the wrong turn. Covered here: an ``execute_code`` child, and the
terminal and ``execute_code`` children of a ``delegate_task`` sub-agent, which carry the id of
the turn that spawned the sub-agent. A context that never bound a session hands a child none.
"""

import contextvars
import json
import os
import sys
import threading
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from agent.delegation_context import delegated_child_context
from gateway.session_context import (
    apply_session_id,
    clear_session_vars,
    get_session_env,
    set_current_session_id,
    set_session_vars,
)

SID = "HERMES_SESSION_ID"


@contextmanager
def _run(session_id):
    """What /v1/runs does for one run: bind, then the agent publishes its own session id."""
    tokens = set_session_vars(platform="api_server", chat_id=session_id, session_id=session_id)
    set_current_session_id(session_id)  # AIAgent init; also overwrites the os.environ mirror
    try:
        yield
    finally:
        clear_session_vars(tokens)


def _concurrently(**bodies):
    """Run each body on its own thread in a brand-new context, all inside their bind at once."""
    barrier, out = threading.Barrier(len(bodies)), {}

    def worker(name, body):
        out[name] = body(lambda: barrier.wait(10))

    threads = [threading.Thread(target=contextvars.Context().run, args=(worker, n, b)) for n, b in bodies.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert set(out) == set(bodies), out
    return out


def _exec_env(tmp_path):
    from tools.code_execution_env import _build_child_env
    return _build_child_env(rpc_endpoint="x", rpc_token="y", tmpdir=str(tmp_path), child_python=sys.executable)


def _terminal_env():
    from tools.environments.local import _make_run_env
    return _make_run_env({})


def _in_run(session_id, read, *, child=None):
    def body(meet):
        with _run(session_id):
            meet()  # every sibling has bound (and overwritten os.environ) before anyone reads
            if child is None:
                return read()
            with delegated_child_context(child):
                set_current_session_id(child)  # the sub-agent's AIAgent publishes its own id
                return read()
    return body


def _unbound(read, *, child=None):
    def body(meet):
        meet()
        if child is None:
            return read()
        with delegated_child_context(child):
            return read()
    return body


@pytest.fixture(autouse=True)
def _mirror():
    # Engaged = the process has served a session, so ContextVars are authoritative.
    with patch.dict(os.environ, {SID: "ambient"}), patch("gateway.session_context._session_context_engaged", True):
        yield


def test_concurrent_runs_execute_code_children_each_get_their_own_session(tmp_path):
    out = _concurrently(
        a=_in_run("run-a", lambda: _exec_env(tmp_path)),
        b=_in_run("run-b", lambda: _exec_env(tmp_path)),
        none=_unbound(lambda: _exec_env(tmp_path)),
    )
    assert out["a"][SID] == "run-a" and out["b"][SID] == "run-b"
    assert SID not in out["none"]  # neither a sibling's id nor the os.environ mirror


def test_a_sub_agents_children_carry_the_session_of_the_turn_that_spawned_it(tmp_path):
    def both():
        # In-process readers still see the sub-agent's own id; only spawned processes differ.
        return _terminal_env().get(SID), _exec_env(tmp_path).get(SID), get_session_env(SID)

    out = _concurrently(
        a=_in_run("run-a", both, child="sub-a"),
        b=_in_run("run-b", both, child="sub-b"),
        none=_unbound(lambda: (_terminal_env().get(SID), _exec_env(tmp_path).get(SID)), child="sub-n"),
    )
    assert out["a"] == ("run-a", "run-a", "sub-a")
    assert out["b"] == ("run-b", "run-b", "sub-b")
    assert out["none"] == (None, None)


def test_a_nested_sub_agent_keeps_the_turns_session_and_leaving_restores_the_own_id():
    def body():
        with _run("run-a"):
            with delegated_child_context("sub-1"):
                with delegated_child_context("sub-2"):
                    nested = apply_session_id({})
                child = apply_session_id({})
            return nested, child, apply_session_id({"HERMES_SESSION_ID": "stale"})

    assert contextvars.Context().run(body) == ({SID: "run-a"}, {SID: "run-a"}, {SID: "run-a"})


def test_a_sub_agent_running_after_its_turn_ended_still_names_that_turn():
    # A background sub-agent runs on a copy of the spawning context; the turn's clear (which
    # empties the id on the turn's own context) and a later turn on that thread do not reach it.
    def body():
        with _run("run-a"):
            detached = contextvars.copy_context()
        with _run("run-b"):
            def child():
                with delegated_child_context("sub-a"):
                    return apply_session_id({})
            return detached.run(child)

    assert contextvars.Context().run(body) == {SID: "run-a"}


def test_an_execute_code_child_never_gets_the_mirror_through_a_passthrough(tmp_path):
    # Whatever let HERMES_SESSION_ID through the scrub, the child's value is the bridge's or none,
    # engaged or not (the session kernel keys on exactly that).
    from tools import code_execution_env as cee

    def build():
        with patch.object(cee, "_scrub_child_env", lambda env: {"PATH": "/bin", SID: env[SID]}):
            return _exec_env(tmp_path).get(SID)

    for engaged in (True, False):
        with patch("gateway.session_context._session_context_engaged", engaged):
            assert contextvars.Context().run(build) is None


def test_an_unengaged_cli_keeps_what_the_env_holds():
    def sub_agent_of_no_turn():
        with delegated_child_context("sub"):
            return _terminal_env().get(SID), apply_session_id({})

    with patch("gateway.session_context._session_context_engaged", False):
        assert contextvars.Context().run(apply_session_id, {SID: "cli"}) == {SID: "cli"}
        # The sub-agent's own id is not written first and then kept: the process mirror stays.
        assert contextvars.Context().run(sub_agent_of_no_turn) == ("ambient", {})


def test_a_session_kernel_tells_no_session_from_an_empty_one():
    # Its env is frozen at spawn: a cell bound to "" and a cell that never bound must not share one.
    from tools.approval_context import reset_current_session_key, set_current_session_key
    from tools.code_execution_tool import execute_code
    from tools.code_kernel import shutdown_all_kernels

    def cell(bind):
        def body():
            key = set_current_session_key("one-owner")
            tokens = set_session_vars(platform="", session_id="") if bind else None
            try:
                return json.loads(execute_code(
                    "import os\nprint('[' + os.environ.get('HERMES_SESSION_ID', 'NONE') + ']')", task_id="t"))["output"]
            finally:
                if tokens:
                    clear_session_vars(tokens)
                reset_current_session_key(key)
        return contextvars.Context().run(body)

    shutdown_all_kernels()
    try:
        with patch.dict(os.environ, {"TERMINAL_ENV": "local"}), patch(
                "tools.code_execution_tool._load_config",
                return_value={"mode": "strict", "kernel_mode": "session", "timeout": 30}):
            seen = [cell(True), cell(False), cell(True)]
            from tools.code_kernel import _KERNELS
            assert len(_KERNELS) == 2  # really the session kernel path, one kernel per kind
    finally:
        shutdown_all_kernels()
    assert ["[]" in seen[0], "[NONE]" in seen[1], "[]" in seen[2]] == [True, True, True], seen


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX local backend")
def test_real_execute_code_processes_of_concurrent_turns_print_their_own_session():
    """End to end through the session kernel: the script's own env and a subprocess it starts
    (how a script calls cap-cli), for a turn, a sub-agent of another turn, and an unbound one."""
    from tools.approval_context import reset_current_session_key, set_current_session_key
    from tools.code_execution_tool import execute_code
    from tools.code_kernel import shutdown_all_kernels

    code = ("import os, subprocess, sys\n"
            "print('[' + os.environ.get('HERMES_SESSION_ID', 'NONE') + '|' + subprocess.run([sys.executable, '-c', "
            "'import os; print(os.environ.get(\"HERMES_SESSION_ID\", \"NONE\"), end=\"\")'], "
            "capture_output=True, text=True).stdout + ']')")

    def cell(owner):
        def read():
            key = set_current_session_key(owner)
            try:
                return json.loads(execute_code(code, task_id=owner))
            finally:
                reset_current_session_key(key)
        return read

    def trusted(session_id, read, child=None):
        # platform "" = a trusted local surface (the api_server approval gate is not under test).
        def body(meet):
            tokens = set_session_vars(platform="", session_id=session_id)
            set_current_session_id(session_id)
            try:
                meet()
                if child is None:
                    return read()
                with delegated_child_context(child):
                    set_current_session_id(child)
                    return read()
            finally:
                clear_session_vars(tokens)
        return body

    config = {"mode": "strict", "kernel_mode": "session", "timeout": 30}
    shutdown_all_kernels()
    try:
        with patch.dict(os.environ, {"TERMINAL_ENV": "local"}), \
                patch("tools.code_execution_tool._load_config", return_value=config):
            out = _concurrently(a=trusted("run-a", cell("owner-a")),
                                b=trusted("run-b", cell("owner-b"), child="sub-b"),
                                none=_unbound(cell("owner-n")))
            # One conversation's kernel outlives a turn; a later turn in another session must
            # not run in the env frozen for the first.
            later = _concurrently(a2=trusted("run-a2", cell("owner-a")))
    finally:
        shutdown_all_kernels()
    for name, want in (("a", "[run-a|run-a]"), ("b", "[run-b|run-b]"), ("none", "[NONE|NONE]")):
        assert out[name]["status"] == "success" and want in out[name]["output"], (name, out[name])
    assert "[run-a2|run-a2]" in later["a2"]["output"], later
