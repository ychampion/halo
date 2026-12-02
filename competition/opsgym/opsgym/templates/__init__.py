"""Task templates, grouped by family. Importing this package registers every template in ``TEMPLATES``."""

from .common import TEMPLATES, Template  # noqa: F401
from . import build, cleanup, config, db, deps, gitops, investigate, logs  # noqa: F401,E402
