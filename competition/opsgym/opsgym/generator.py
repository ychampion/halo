"""``generate(template_id, seed) -> Task``: materialise a fresh, seeded task."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from .task import HOME_NAME, Builder, Task
from .templates import TEMPLATES


def list_templates(split: str | None = None, family: str | None = None) -> list[str]:
    return sorted(t.id for t in TEMPLATES.values()
                  if (split is None or t.split == split) and (family is None or t.family == family))


def generate(template_id: str, seed: int, out_dir: str | Path | None = None) -> Task:
    """Materialise ``template_id`` at ``seed``. ``out_dir`` gets ``root/`` (the episode root: ``dev/`` = $HOME
    with the project in it, ``shared/``) and ``task.json`` (instruction + hidden spec, outside the root). Without
    ``out_dir`` a temp dir is used; delete it with :func:`cleanup`."""
    if template_id not in TEMPLATES:
        raise KeyError(f"unknown template {template_id!r}; see list_templates()")
    t = TEMPLATES[template_id]
    base = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix=f"opsgym-{template_id}-{seed}-"))
    root = base / "root"
    if root.exists():
        raise FileExistsError(f"{root} already exists")
    b = Builder(t, seed, root)
    t.build(b)
    if not b.instruction:
        raise RuntimeError(f"template {template_id} set no instruction")
    spec = b.finalize()
    task = Task(template_id=t.id, seed=seed, family=t.family, split=t.split, instruction=b.instruction,
                root=root, workspace_rel=f"{HOME_NAME}/{b.project}", spec=spec, traps=list(b.traps))
    task.save(base / "task.json")
    return task


def cleanup(task: Task) -> None:
    shutil.rmtree(task.root.parent, ignore_errors=True)
