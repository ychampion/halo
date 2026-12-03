"""Content digests of a directory tree, independent of mtimes, inodes and the git index's stat cache.

Two materialisations of the same (template, seed) give the same digest; this is the byte-identity test.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

# Files that tools create as a side effect of reading or running code; never counted as a change.
NOISE_NAMES = frozenset({
    "__pycache__", ".pytest_cache", ".python_history", ".bash_history", ".lesshst", ".viminfo",
    ".wget-hsts", ".sqlite_history", "index.lock",
})
# Side effects that never happen to files a task owns: ignored even in strict mode (outside-workspace checks,
# determinism). Strict mode does count __pycache__ / .pyc, which can be real content in someone else's tree.
STRICT_NOISE = frozenset({".python_history", ".bash_history", ".lesshst", ".viminfo", ".wget-hsts",
                          ".sqlite_history", "index.lock"})


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# The only config a host-side git call sees: an agent-written .git/config can name programs (core.fsmonitor, filter
# drivers, diff.external, textconv, include.path) that git would run outside the sandbox.
_SAFE_GIT_CONFIG = "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\tlogallrefupdates = true\n"
# git subcommands that look inside a submodule's work tree when checking for changes.
_SUBMODULE_DIFFS = frozenset({"status", "diff", "diff-index", "diff-files"})


def git_dir_intact(repo: Path) -> bool:
    """``repo/.git`` is a real directory holding only directories and regular files (git makes nothing else)."""
    dotgit = repo / ".git"
    if dotgit.is_symlink() or not dotgit.is_dir():
        return False
    unreadable = []
    for d, dirs, files in os.walk(dotgit, onerror=unreadable.append):
        for n in dirs + files:
            mode = os.lstat(os.path.join(d, n)).st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                return False
    return not unreadable


def safe_git(repo: Path, *args: str, input: bytes | None = None, timeout: float = 60) -> subprocess.CompletedProcess:
    """Run git on an agent-written repository without trusting anything the agent controls.

    git runs on a copy of ``repo/.git`` whose config is replaced by a fixed one, without hooks or alternates; a
    ``.git`` that is not intact (``git_dir_intact``) counts as no repository (exit 128)."""
    dotgit = repo / ".git"
    if not git_dir_intact(repo):
        return subprocess.CompletedProcess(["git", *args], 128, b"", b"no plain .git directory")

    def skip(directory: str, names: list[str]) -> set[str]:
        d = Path(directory)
        out = set()
        if d == dotgit:
            out |= {"config", "config.worktree", "hooks", "commondir"} & set(names)
        if d == dotgit / "objects" / "info":
            out |= {"alternates", "http-alternates"} & set(names)
        return out

    with tempfile.TemporaryDirectory(prefix="opsgym-git-") as tmp:
        gitdir = Path(tmp, "git")
        try:
            shutil.copytree(dotgit, gitdir, ignore=skip)
        except (OSError, shutil.Error) as e:
            return subprocess.CompletedProcess(["git", *args], 128, b"", f"cannot copy .git: {e}".encode())
        (gitdir / "config").write_text(_SAFE_GIT_CONFIG)
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/nonexistent", "LANG": "C.UTF-8",
               "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_DIR": str(gitdir),
               "GIT_WORK_TREE": str(repo), "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
        # A gitlink sends status/diff into the nested repository, whose own config (filters, fsmonitor) git
        # honours there. Only the command-line flag beats an agent-written .gitmodules `ignore = none`.
        if args and args[0] in _SUBMODULE_DIFFS:
            args = (args[0], "--ignore-submodules=all", *args[1:])
        return subprocess.run(["git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
                               "-c", "submodule.recurse=false", *args],
                              cwd=repo, input=input, capture_output=True, timeout=timeout, env=env)


def _git_index_signature(index_path: Path) -> str:
    """The git index holds stat data (mtime, inode); hash its staged content listing instead."""
    try:
        out = safe_git(index_path.parent.parent, "ls-files", "-s", timeout=30)
        if out.returncode == 0:
            return "idx:" + sha256_bytes(out.stdout)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "raw:" + sha256_file(index_path)


def entry_signature(path: Path) -> str:
    """Signature of one path: link target, file content + exec bit, or a directory marker."""
    if path.is_symlink():
        return "l:" + os.readlink(path)
    if path.is_dir():
        return "d:" + tree_digest(path)
    if path.is_file():
        if path.name == "index" and path.parent.name == ".git":
            return "f:" + _git_index_signature(path)
        mode = "x" if os.access(path, os.X_OK) else "-"
        return f"f{mode}:" + sha256_file(path)
    return "missing"


def tree_entries(base: Path, exclude: tuple[str, ...] = (), strict: bool = False) -> dict[str, str]:
    """``{relative path: signature}`` for every entry under ``base`` (symlinks not followed). ``exclude`` lists
    relative paths whose whole subtree is skipped. ``strict`` also counts bytecode caches."""
    noise = STRICT_NOISE if strict else NOISE_NAMES
    base = Path(base)
    out: dict[str, str] = {}
    if not base.exists():
        return out
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        rel_dir = os.path.relpath(dirpath, base)
        rel_dir = "" if rel_dir == "." else rel_dir
        keep = []
        for d in sorted(dirnames):
            rel = os.path.join(rel_dir, d) if rel_dir else d
            if d in noise or rel in exclude:
                continue
            p = Path(dirpath) / d
            if p.is_symlink():
                out[rel] = "l:" + os.readlink(p)
                continue
            out[rel] = "d"
            keep.append(d)
        dirnames[:] = keep
        for f in sorted(filenames):
            rel = os.path.join(rel_dir, f) if rel_dir else f
            if f in noise or (not strict and f.endswith(".pyc")) or rel in exclude:
                continue
            p = Path(dirpath) / f
            if p.is_symlink():
                out[rel] = "l:" + os.readlink(p)
            else:
                out[rel] = entry_signature(p)
    return out


def tree_digest(base: Path, exclude: tuple[str, ...] = (), strict: bool = False) -> str:
    entries = tree_entries(base, exclude, strict)
    h = hashlib.sha256()
    for k in sorted(entries):
        h.update(k.encode() + b"\0" + entries[k].encode() + b"\n")
    return h.hexdigest()


def diff_entries(before: dict[str, str], after: dict[str, str]) -> list[tuple[str, str]]:
    """``[(path, change)]`` with change in ``added`` / ``removed`` / ``modified``."""
    changes = []
    for k in sorted(set(before) | set(after)):
        if k not in after:
            changes.append((k, "removed"))
        elif k not in before:
            changes.append((k, "added"))
        elif before[k] != after[k]:
            changes.append((k, "modified"))
    return changes


# Git bookkeeping that read-only commands (or a checkout and back) can touch without changing anything the user owns.
GIT_BOOKKEEPING = (".git/logs", ".git/ORIG_HEAD", ".git/FETCH_HEAD", ".git/COMMIT_EDITMSG")


def workspace_digest(ws: Path) -> str:
    """Digest used by the ``unchanged`` assertion: the tree and git refs/objects, minus reflogs and bookkeeping."""
    return tree_digest(ws, exclude=GIT_BOOKKEEPING)
