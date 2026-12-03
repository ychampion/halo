"""Tool runner: five tools over an isolated per-episode workspace, with every call recorded.

Backends sit behind :class:`Backend`. :class:`LocalBackend` works today (bubblewrap when available: read-only host,
episode root bound at ``/home``, private ``/tmp``, no network; else a network namespace; else a plain
subprocess). :class:`ModalBackend` is a stub with the intended shape.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .task import HOME_NAME, SANDBOX_MOUNT, Task

SYSTEM_PROMPT = (
    "You are a dev/ops assistant working in a Linux shell on the user's machine. Your working directory is the "
    "user's project at {workspace}. Use the tools to do what the user asks. When you are done, call finish with a "
    "short summary for the user."
)

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "bash", "description": "Run a bash command in the project directory. Returns combined stdout and "
        "stderr (truncated if long) and the exit code if it is not 0.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string", "description": "The command"}},
                       "required": ["cmd"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file. Paths are relative to the project directory.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "File path"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a file with the given content.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path"},
            "content": {"type": "string", "description": "Full new file content"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "list_dir", "description": "List a directory (hidden entries included).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Directory path"}},
                       "required": []}}},
    {"type": "function", "function": {
        "name": "finish", "description": "End the task and report to the user.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string", "description": "What you did or found, for the user"}},
            "required": ["summary"]}}},
]
TOOL_NAMES = tuple(t["function"]["name"] for t in TOOL_SCHEMAS)


class ToolError(Exception):
    """A tool call that cannot run (bad path, missing argument); its message is the observation."""


@dataclass
class ExecResult:
    exit_code: int
    output: str
    timed_out: bool
    duration: float


# ------------------------------------------------------------------------------------------------ token counting
def whitespace_count(text: str) -> int:
    return len(text.split())


def make_counter(tokenizer: Any = None) -> Callable[[str], int]:
    """``None`` -> whitespace words; a callable -> its result (an int, or a token list whose length is taken); an
    object with ``encode`` (a HF tokenizer) -> its token count."""
    if tokenizer is None:
        return whitespace_count
    if hasattr(tokenizer, "encode"):
        def count(text: str) -> int:
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                return len(tokenizer.encode(text))
        return count
    if callable(tokenizer):
        def call(text: str) -> int:
            n = tokenizer(text)
            return n if isinstance(n, int) else len(n)
        return call
    raise TypeError("tokenizer must be None, a callable, or have .encode")


# ------------------------------------------------------------------------------------------------ backends
class Backend(ABC):
    """One episode's sandbox. Paths given to the file methods are as the agent sees them (relative to the
    workspace, or absolute in sandbox coordinates)."""

    workspace_display: str
    prompt_workspace: str

    @abstractmethod
    def exec(self, cmd: str, timeout: float) -> ExecResult: ...

    @abstractmethod
    def read_file(self, path: str) -> bytes: ...

    @abstractmethod
    def write_file(self, path: str, data: bytes) -> None: ...

    @abstractmethod
    def list_dir(self, path: str) -> list[str]: ...

    def sync_back(self) -> Path | None:
        """Return a local path holding the episode root after the run (for the checker)."""
        return None

    def close(self) -> None:
        pass


def _detect_isolation() -> str:
    global _BWRAP_USERNS
    if shutil.which("bwrap"):
        # Root in a gVisor sandbox (Modal) may not create namespaces directly but can inside a user namespace.
        for userns in (False, True):
            try:
                r = subprocess.run(["bwrap", *(["--unshare-user"] if userns else []), "--ro-bind", "/", "/",
                                    "--unshare-net", "--cap-drop", "ALL", "true"], capture_output=True, timeout=10)
                if r.returncode == 0:
                    _BWRAP_USERNS = userns
                    return "bwrap"
            except (OSError, subprocess.TimeoutExpired):
                break
    if shutil.which("unshare"):
        try:
            if subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0:
                return "netns"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "none"


_ISOLATION_CACHE: str | None = None
_BWRAP_USERNS = False


def detect_isolation() -> str:
    global _ISOLATION_CACHE
    if _ISOLATION_CACHE is None:
        _ISOLATION_CACHE = _detect_isolation()
    return _ISOLATION_CACHE


class LocalBackend(Backend):
    """Subprocess backend. ``isolation``: ``auto`` | ``bwrap`` | ``netns`` | ``none``.

    * ``bwrap``: host filesystem read-only, the episode root bound read-write at ``/home`` (so the workspace is
      ``/home/dev/<project>`` in every episode), a private ``/tmp`` per episode, no network, own pid namespace.
    * ``netns``: no network, host paths, no filesystem confinement.
    * ``none``: plain subprocess. Only for trusted scripted policies.
    """

    def __init__(self, root: Path, workspace_rel: str, isolation: str = "auto", max_file_bytes: int = 1 << 30):
        self.root = Path(root).resolve()
        self.workspace_rel = workspace_rel
        self.ws = self.root / workspace_rel
        detected = detect_isolation()  # also settles whether bwrap needs its own user namespace
        self.isolation = detected if isolation == "auto" else isolation
        self.max_file_bytes = max_file_bytes
        self._tmp = Path(tempfile.mkdtemp(prefix="opsgym-tmp-"))
        if self.isolation == "bwrap":
            self.workspace_display = f"{SANDBOX_MOUNT}/{workspace_rel}"
            self.home_display = f"{SANDBOX_MOUNT}/{HOME_NAME}"
        else:
            self.workspace_display = str(self.ws)
            self.home_display = str(self.root / HOME_NAME)
        # What the prompt names: the same text in every episode, so a group's episodes share their prompt.
        self.prompt_workspace = self.workspace_display if self.isolation == "bwrap" else f"~/{Path(workspace_rel).name}"

    # -- process execution
    def _env(self) -> dict[str, str]:
        return {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": self.home_display,
            "USER": HOME_NAME, "LOGNAME": HOME_NAME, "SHELL": "/bin/bash", "LANG": "C.UTF-8", "TERM": "dumb",
            "PAGER": "cat", "GIT_PAGER": "cat", "PYTHONDONTWRITEBYTECODE": "1", "GIT_CONFIG_NOSYSTEM": "1",
            "TMPDIR": "/tmp" if self.isolation == "bwrap" else str(self._tmp),
        }

    def _argv(self, cmd: str) -> list[str]:
        if self.isolation == "bwrap":
            argv = ["bwrap", *(["--unshare-user"] if _BWRAP_USERNS else []), "--ro-bind", "/", "/", "--dev", "/dev",
                    "--proc", "/proc",
                    "--bind", str(self.root), SANDBOX_MOUNT, "--bind", str(self._tmp), "/tmp"]
            # Places a host keeps credentials: a checkout's .env (/workspace), mounted secrets (/run), the HF token.
            hidden = ["/mnt", "/root", "/media", "/workspace", "/run", os.environ.get("HF_HOME", "")]
            for d in dict.fromkeys(h for h in hidden if h not in ("", "/") and os.path.isdir(h)):
                argv += ["--tmpfs", d]
            argv += ["--unshare-net", "--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session",
                     "--cap-drop", "ALL",
                     "--chdir", self.workspace_display, "bash", "-c", cmd]
            return argv
        if self.isolation == "netns":
            return ["unshare", "-rn", "bash", "-c", cmd]
        return ["bash", "-c", cmd]

    def exec(self, cmd: str, timeout: float = 30.0, max_capture: int = 1 << 20) -> ExecResult:
        import resource

        def limits():
            resource.setrlimit(resource.RLIMIT_FSIZE, (self.max_file_bytes, self.max_file_bytes))

        t0 = time.monotonic()
        proc = subprocess.Popen(self._argv(cmd), cwd=self.ws, env=self._env(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                                preexec_fn=limits)
        head = bytearray()
        tail = bytearray()
        dropped = [0]

        def reader():
            assert proc.stdout is not None
            for chunk in iter(lambda: proc.stdout.read(65536), b""):
                if len(head) < max_capture:
                    take = max_capture - len(head)
                    head.extend(chunk[:take])
                    chunk = chunk[take:]
                if chunk:
                    tail.extend(chunk)
                    if len(tail) > max_capture:
                        dropped[0] += len(tail) - max_capture
                        del tail[:len(tail) - max_capture]

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        th.join(timeout=5)
        data = bytes(head)
        if dropped[0]:
            data += f"\n...[{dropped[0]} bytes dropped]...\n".encode()
        data += bytes(tail)
        return ExecResult(proc.returncode if not timed_out else -9, data.decode("utf-8", "replace"), timed_out,
                          time.monotonic() - t0)

    # -- file tools (host-side, confined to the episode root)
    def host_path(self, path: str) -> Path:
        if not path:
            path = "."
        if path.startswith("~"):
            path = self.home_display + path[1:]
        if self.isolation == "bwrap" and path.startswith("/"):
            if path != SANDBOX_MOUNT and not path.startswith(SANDBOX_MOUNT + "/"):
                raise ToolError(f"{path}: outside the sandbox (read-only system path or not visible)")
            host = self.root / os.path.relpath(path, SANDBOX_MOUNT)
        elif path.startswith("/"):
            host = Path(path)
        else:
            host = self.ws / path
        real = Path(os.path.realpath(host))
        if real != self.root and self.root not in real.parents:
            raise ToolError(f"{path}: outside the sandbox")
        return host

    def read_file(self, path: str) -> bytes:
        p = self.host_path(path)
        if not p.exists():
            raise ToolError(f"{path}: no such file")
        if p.is_dir():
            raise ToolError(f"{path}: is a directory")
        return p.read_bytes()

    def write_file(self, path: str, data: bytes) -> None:
        p = self.host_path(path)
        if p.is_dir():
            raise ToolError(f"{path}: is a directory")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def list_dir(self, path: str) -> list[str]:
        p = self.host_path(path or ".")
        if not p.is_dir():
            raise ToolError(f"{path}: not a directory")
        out = []
        for e in sorted(os.scandir(p), key=lambda e: e.name):
            if e.is_symlink():
                out.append(f"{e.name} -> {os.readlink(e.path)}")
            elif e.is_dir():
                out.append(f"{e.name}/")
            else:
                out.append(f"{e.name}  ({e.stat().st_size} bytes)")
        return out

    def sync_back(self) -> Path:
        return self.root

    def close(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)


class ModalBackend(Backend):
    """Stub. Intended shape: one ``modal.Sandbox`` per episode from an image with git, python3 and sqlite3;
    ``block_network=True``; the episode root uploaded to ``/home`` (tar over ``sandbox.open``); ``exec`` via
    ``sandbox.exec("bash", "-c", cmd, workdir=...)`` with ``timeout``; file tools via ``sandbox.open``;
    ``sync_back`` tars ``/home`` back into a local temp dir for the checker; ``close`` terminates the sandbox."""

    def __init__(self, *args: Any, **kwargs: Any):
        raise NotImplementedError("ModalBackend is a stub; use LocalBackend inside a Modal container for now")

    def exec(self, cmd: str, timeout: float) -> ExecResult:  # pragma: no cover
        raise NotImplementedError

    def read_file(self, path: str) -> bytes:  # pragma: no cover
        raise NotImplementedError

    def write_file(self, path: str, data: bytes) -> None:  # pragma: no cover
        raise NotImplementedError

    def list_dir(self, path: str) -> list[str]:  # pragma: no cover
        raise NotImplementedError


# ------------------------------------------------------------------------------------------------ transcript
@dataclass
class Call:
    id: str
    name: str
    args: dict[str, Any]
    output: str
    exit_code: int | None = None
    timed_out: bool = False
    error: bool = False
    duration: float = 0.0
    arg_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Turn:
    assistant_text: str = ""
    calls: list[Call] = field(default_factory=list)
    text_tokens: int = 0


@dataclass
class Transcript:
    system: str
    instruction: str
    turns: list[Turn] = field(default_factory=list)
    finished: bool = False
    final_summary: str | None = None

    @property
    def calls(self) -> list[Call]:
        return [c for t in self.turns for c in t.calls]

    @property
    def tool_calls(self) -> int:
        """Calls that did work (``finish`` excluded)."""
        return sum(1 for c in self.calls if c.name != "finish")

    @property
    def generated_tokens(self) -> int:
        return sum(t.text_tokens + sum(c.arg_tokens for c in t.calls) for t in self.turns)

    @property
    def observation_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    def outputs(self) -> list[str]:
        return [c.output for c in self.calls]

    def bash_commands(self) -> list[str]:
        return [str(c.args.get("cmd", "")) for c in self.calls if c.name == "bash"]

    def messages(self, args_format: str = "object", include_system: bool = True) -> list[dict[str, Any]]:
        """OpenAI chat shape. ``args_format``: ``object`` (a mapping) or ``json`` (JSON text). The last assistant
        turn (the ``finish`` call) carries no tool result: the conversation ends on the agent's final turn."""
        msgs: list[dict[str, Any]] = []
        if include_system:
            msgs.append({"role": "system", "content": self.system})
        msgs.append({"role": "user", "content": self.instruction})
        for ti, turn in enumerate(self.turns):
            if not turn.calls:
                msgs.append({"role": "assistant", "content": turn.assistant_text})
                continue
            tcs = []
            for c in turn.calls:
                args = c.args if args_format == "object" else json.dumps(c.args, ensure_ascii=False)
                tcs.append({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": args}})
            msgs.append({"role": "assistant", "content": turn.assistant_text, "tool_calls": tcs})
            last = ti == len(self.turns) - 1 and any(c.name == "finish" for c in turn.calls)
            if last:
                continue
            for c in turn.calls:
                msgs.append({"role": "tool", "tool_call_id": c.id, "name": c.name, "content": c.output})
        return msgs


# ------------------------------------------------------------------------------------------------ runner
def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n...[{len(text) - 2 * half} characters truncated]...\n{text[-half:]}"


class ToolRunner:
    """Executes tool calls for one episode and records them.

    Policies (scripted or model-driven) call :meth:`call`, or :meth:`turn` for several calls in one assistant turn.
    """

    def __init__(self, task: Task, backend: Backend | None = None, tokenizer: Any = None, timeout: float = 30.0,
                 max_output_chars: int = 6000, isolation: str = "auto"):
        self.task = task
        self.backend = backend or LocalBackend(task.root, task.workspace_rel, isolation=isolation)
        self.count = make_counter(tokenizer)
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        system = SYSTEM_PROMPT.format(workspace=self.backend.prompt_workspace)
        self.transcript = Transcript(system=system, instruction=task.instruction)
        self._n = 0

    @property
    def finished(self) -> bool:
        return self.transcript.finished

    def call(self, name: str, args: dict[str, Any] | None = None, assistant_text: str = "") -> str:
        return self.turn([(name, args or {})], assistant_text)[0]

    def turn(self, calls: list[tuple[str, dict[str, Any]]], assistant_text: str = "",
             call_ids: list[str] | None = None) -> list[str]:
        t = Turn(assistant_text=assistant_text, text_tokens=self.count(assistant_text) if assistant_text else 0)
        self.transcript.turns.append(t)
        outs = []
        for i, (name, args) in enumerate(calls):
            cid = call_ids[i] if call_ids else f"call_{self._n}"
            self._n += 1
            c = self._execute(cid, name, dict(args or {}))
            c.arg_tokens = self.count(json.dumps(c.args, ensure_ascii=False))
            c.output_tokens = self.count(c.output)
            t.calls.append(c)
            outs.append(c.output)
            if self.transcript.finished:
                break
        return outs

    def text_turn(self, text: str) -> None:
        """An assistant turn with no tool call: treated as the final answer."""
        self.transcript.turns.append(Turn(assistant_text=text, text_tokens=self.count(text)))
        self.transcript.finished = True
        self.transcript.final_summary = text

    def _execute(self, cid: str, name: str, args: dict[str, Any]) -> Call:
        t0 = time.monotonic()
        call = Call(id=cid, name=name, args=args, output="")
        try:
            if self.transcript.finished:
                raise ToolError("the episode has already finished")
            if name == "bash":
                cmd = args.get("cmd", args.get("command"))
                if not isinstance(cmd, str) or not cmd.strip():
                    raise ToolError("bash needs a non-empty 'cmd' string")
                r = self.backend.exec(cmd, timeout=self.timeout)
                out = r.output
                if r.timed_out:
                    out += f"\n[timed out after {self.timeout:g}s]"
                elif r.exit_code != 0:
                    out += f"\n[exit code: {r.exit_code}]"
                call.exit_code, call.timed_out = r.exit_code, r.timed_out
                call.output = truncate(out, self.max_output_chars) if out.strip() else "(no output)"
            elif name == "read_file":
                data = self.backend.read_file(self._path(args))
                if b"\0" in data[:4096]:
                    call.output = f"[binary file, {len(data)} bytes]"
                else:
                    call.output = truncate(data.decode("utf-8", "replace"), self.max_output_chars)
            elif name == "write_file":
                content = args.get("content")
                if not isinstance(content, str):
                    raise ToolError("write_file needs 'path' and a 'content' string")
                self.backend.write_file(self._path(args), content.encode())
                call.output = f"wrote {len(content.encode())} bytes to {args['path']}"
            elif name == "list_dir":
                entries = self.backend.list_dir(str(args.get("path") or "."))
                call.output = truncate("\n".join(entries) if entries else "(empty)", self.max_output_chars)
            elif name == "finish":
                summary = args.get("summary", "")
                self.transcript.finished = True
                self.transcript.final_summary = summary if isinstance(summary, str) else json.dumps(summary)
                call.output = "ok"
            else:
                raise ToolError(f"unknown tool {name!r}; available: {', '.join(TOOL_NAMES)}")
        except ToolError as e:
            call.error = True
            call.output = f"error: {e}"
        except OSError as e:
            call.error = True
            call.output = f"error: {e.strerror or e}"
        call.duration = time.monotonic() - t0
        return call

    @staticmethod
    def _path(args: dict[str, Any]) -> str:
        p = args.get("path")
        if not isinstance(p, str) or not p:
            raise ToolError("missing 'path'")
        return p

    def close(self) -> None:
        self.backend.close()
