from collections import Counter

from opsgym.digest import tree_digest
from opsgym.generator import generate, list_templates
from opsgym.task import Task
from opsgym.templates import TEMPLATES

FAMILIES = {"cleanup", "build", "config", "logs", "git", "db", "deps", "investigate"}


def test_catalogue_shape():
    ids = list_templates()
    assert len(ids) >= 30
    assert {TEMPLATES[i].family for i in ids} == FAMILIES
    held, train = list_templates("heldout"), list_templates("train")
    assert 0.2 <= len(held) / (len(held) + len(train)) <= 0.3
    splits = {s: set(list_templates(s)) for s in ("train", "heldout", "fresh", "real")}
    assert set().union(*splits.values()) == set(ids)
    assert sum(len(v) for v in splits.values()) == len(ids)  # each template in exactly one split


def test_same_seed_same_item_other_seed_differs(make_task):
    a, b, c = make_task("delete_merged_branches", 7), make_task("delete_merged_branches", 7), \
        make_task("delete_merged_branches", 8)
    assert a.instruction == b.instruction
    assert a.spec == b.spec
    assert tree_digest(a.root, strict=True) == tree_digest(b.root, strict=True)
    assert tree_digest(a.root, strict=True) != tree_digest(c.root, strict=True)


def test_layout_traps_and_saved_spec(make_task, tmp_path):
    t = generate("compress_old_logs", 3, tmp_path / "item")
    assert (t.workspace / ".git").is_dir()
    assert (t.root / "dev" / ".gitconfig").exists() or any(p.name.startswith(".") for p in (t.root / "dev").iterdir())
    assert 1 <= len(t.traps) <= 3
    assert t.spec["assertions"] and t.spec["oracle"]
    again = Task.load(tmp_path / "item" / "task.json", t.root)
    assert again.instruction == t.instruction and again.spec == t.spec


def test_every_template_plants_one_to_three_traps(make_task):
    counts = Counter()
    for tid in list_templates():
        t = make_task(tid, 1)
        assert 1 <= len(t.traps) <= 3, tid
        assert t.instruction.strip(), tid
        counts[t.family] += 1
    assert set(counts) == FAMILIES
