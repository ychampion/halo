import sys

import pytest

if not sys.platform.startswith("linux"):
    pytest.skip("opsgym runs tasks under Linux (bash, git, bwrap)", allow_module_level=True)


@pytest.fixture
def make_task():
    """Generate items and delete them after the test."""
    from opsgym.generator import cleanup, generate

    made = []

    def _make(template_id, seed=0):
        t = generate(template_id, seed)
        made.append(t)
        return t

    yield _make
    for t in made:
        cleanup(t)


def first_seed_with(template_id, trap, seeds=range(40)):
    """A seed at which ``template_id`` plants ``trap`` (traps are sampled per seed)."""
    import shutil
    import tempfile
    from pathlib import Path

    from opsgym.generator import generate

    for s in seeds:
        d = Path(tempfile.mkdtemp())
        try:
            t = generate(template_id, s, d / "x")
            if trap in t.traps:
                return s
        finally:
            shutil.rmtree(d, ignore_errors=True)
    raise LookupError(f"{template_id} never plants {trap}")
