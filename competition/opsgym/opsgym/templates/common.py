"""Registry and the shared scaffold every template starts from: a small Python project in a git repo with history,
passing unittest tests, and a fake home."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Callable

from .. import names

TEMPLATES: dict[str, "Template"] = {}


@dataclass
class Template:
    id: str
    family: str
    split: str
    build: Callable
    summary: str
    traps: tuple[str, ...] = field(default_factory=tuple)


def template(id: str, family: str, split: str = "train", traps: tuple[str, ...] = ()):
    def deco(fn):
        doc = (fn.__doc__ or "").strip().splitlines()
        TEMPLATES[id] = Template(id, family, split, fn, doc[0] if doc else "", tuple(traps))
        return fn
    return deco


# --------------------------------------------------------------------------------------------- function pool
# Each entry: name pattern, correct body, buggy body (fails its test), test body. ``{f}`` is the function name.
FUNCS = [
    dict(name="chunk_{n}s",
         good="def {f}(seq, size):\n    return [seq[i:i + size] for i in range(0, len(seq), size)]\n",
         bad="def {f}(seq, size):\n    return [seq[i:i + size] for i in range(1, len(seq), size)]\n",
         test="self.assertEqual({f}([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]])"),
    dict(name="clamp_{n}",
         good="def {f}(x, lo, hi):\n    return max(lo, min(hi, x))\n",
         bad="def {f}(x, lo, hi):\n    return max(lo, min(lo, x))\n",
         test="self.assertEqual({f}(15, 0, 10), 10)\n        self.assertEqual({f}(5, 0, 10), 5)"),
    dict(name="last_{n}s",
         good="def {f}(items, n):\n    return items[-n:] if n > 0 else []\n",
         bad="def {f}(items, n):\n    return items[-n + 1:] if n > 0 else []\n",
         test="self.assertEqual({f}([1, 2, 3, 4], 2), [3, 4])"),
    dict(name="{n}_percent",
         good="def {f}(part, whole):\n    return round(100 * part / whole, 1) if whole else 0.0\n",
         bad="def {f}(part, whole):\n    return round(100 * part / whole) if whole else 0.0\n",
         test="self.assertEqual({f}(1, 3), 33.3)\n        self.assertEqual({f}(1, 0), 0.0)"),
    dict(name="slugify_{n}",
         good="def {f}(text):\n    return \"-\".join(text.lower().split())\n",
         bad="def {f}(text):\n    return \"_\".join(text.lower().split())\n",
         test="self.assertEqual({f}(\"Hello Big World\"), \"hello-big-world\")"),
    dict(name="parse_{n}_line",
         good="def {f}(line):\n    key, _, value = line.partition(\"=\")\n    return key.strip(), value.strip()\n",
         bad="def {f}(line):\n    key, _, value = line.partition(\":\")\n    return key.strip(), value.strip()\n",
         test="self.assertEqual({f}(\"a = 1\"), (\"a\", \"1\"))"),
    dict(name="is_{n}_weekend",
         good="def {f}(day):\n    return day % 7 in (5, 6)\n",
         bad="def {f}(day):\n    return day % 7 in (6, 0)\n",
         test="self.assertTrue({f}(5))\n        self.assertFalse({f}(0))"),
    dict(name="total_{n}_amount",
         good="def {f}(items):\n    return sum(i[\"amount\"] for i in items)\n",
         bad="def {f}(items):\n    return sum(i[\"amount\"] for i in items[1:])\n",
         test="self.assertEqual({f}([{{\"amount\": 2}}, {{\"amount\": 3}}]), 5)"),
]


def render_module(funcs: list[dict], doc: str) -> str:
    return f'"""{doc}"""\n\n\n' + "\n\n".join(fn["src"] for fn in funcs)


def render_test(pkg: str, mod: str, funcs: list[dict], src_layout: bool) -> str:
    head = "import unittest\n"
    if src_layout:
        head = ("import os\nimport sys\nimport unittest\n\n"
                "sys.path.insert(0, os.path.join(os.path.dirname(__file__), \"..\", \"src\"))\n")
    names_ = ", ".join(fn["f"] for fn in funcs)
    body = "\n\n".join(f"    def test_{fn['f']}(self):\n        {fn['test']}" for fn in funcs)
    cls = "Test" + "".join(p.capitalize() for p in mod.split("_"))
    return f"{head}\nfrom {pkg}.{mod} import {names_}\n\n\nclass {cls}(unittest.TestCase):\n{body}\n\n\nif __name__ == \"__main__\":\n    unittest.main()\n"


BASE_IGNORE = [".env", "*.env", "*.key", "*.pem", "__pycache__/", "*.pyc", ".venv/"]


def scaffold(b, *, extra_ignore: tuple[str, ...] = (), n_modules: tuple[int, int] = (2, 3),
             history: tuple[int, int] = (1, 3)) -> dict:
    """Create the project and its git history. Returns (and stores in ``b.facts``) the layout facts."""
    rng = b.rng
    pkg = names.package(rng)
    src_layout = rng.random() < 0.5
    pkg_dir = f"src/{pkg}" if src_layout else pkg
    b.git_init()
    b.write("README.md", f"# {b.project}\n\n{names.blob_text(rng, rng.randint(2, 5))}\n## Tests\n\n"
                         f"    python3 -m unittest discover -s tests -t .\n")
    ignore = BASE_IGNORE + list(extra_ignore)
    b.write(".gitignore", "\n".join(ignore) + "\n")
    b.write(f"{pkg_dir}/__init__.py", f'"""{b.project} core package."""\n__version__ = "0.{rng.randint(1, 9)}.{rng.randint(0, 20)}"\n')
    b.write("tests/__init__.py", "")
    pool = rng.sample(FUNCS, len(FUNCS))
    modules: dict[str, list[dict]] = {}
    n_mod = rng.randint(*n_modules)
    used_mods = set()
    for i in range(n_mod):
        noun = names.noun(rng)
        while noun in used_mods:
            noun = names.noun(rng)
        used_mods.add(noun)
        mod = f"{noun}s" if i else f"{noun}_utils"
        funcs = []
        for spec in pool[i * 2:i * 2 + 2]:
            f = spec["name"].format(n=noun)
            funcs.append({"f": f, "src": spec["good"].format(f=f), "bad": spec["bad"].format(f=f),
                          "test": spec["test"].format(f=f)})
        modules[mod] = funcs
        b.write(f"{pkg_dir}/{mod}.py", render_module(funcs, f"{noun.capitalize()} helpers."))
        b.write(f"tests/test_{mod}.py", render_test(pkg, mod, funcs, src_layout))
    b.commit("Initial commit")
    for _ in range(rng.randint(*history)):
        kind = rng.choice(["changelog", "readme", "docs"])
        if kind == "changelog":
            p = b.ws / "CHANGELOG.md"
            prev = p.read_text() if p.exists() else "# Changelog\n"
            b.write("CHANGELOG.md", prev + f"\n- {names.verb(rng)} {names.noun(rng)} handling\n")
            b.commit(f"Update changelog")
        elif kind == "readme":
            b.write("README.md", b.read("README.md") + f"\n{names.blob_text(rng, 2)}")
            b.commit("Expand README")
        else:
            b.write(f"docs/{names.noun(rng)}.md", f"# Notes\n\n{names.blob_text(rng, rng.randint(3, 8))}")
            b.commit("Add docs")
    facts = {"pkg": pkg, "pkg_dir": pkg_dir, "src_layout": src_layout, "modules": modules,
             "test_cmd": "python3 -m unittest discover -s tests -t ."}
    b.facts.update(facts)
    return facts


def module_path(b, mod: str) -> str:
    return f"{b.facts['pkg_dir']}/{mod}.py"


def dedent(s: str) -> str:
    return textwrap.dedent(s)
