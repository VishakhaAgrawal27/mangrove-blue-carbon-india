"""Default plugins — imported here so they self-register on ``import mangrove.plugins``.

Discovery is *explicit* (not a filesystem auto-scan): to add a bundled plugin module, add one
import line below. Third-party/extension plugins can register from anywhere by importing the
relevant registry and using its ``@register`` decorator before the pipeline dispatches.
"""
from __future__ import annotations

from . import exporters      # noqa: F401  — registers EXPORTERS
from . import data_sources   # noqa: F401  — registers DATA_SOURCES
from . import models         # noqa: F401  — registers EXTENT/AGB/TEMPORAL models
from . import storage        # noqa: F401  — registers STORAGE backends ("drivers")
from . import carbon_pools   # noqa: F401  — registers CARBON_POOLS
from . import baselines      # noqa: F401  — registers BASELINES
from . import vuln_components  # noqa: F401  — registers VULN_COMPONENTS
from . import channels       # noqa: F401  — registers TEMPORAL_CHANNELS
from . import figures        # noqa: F401  — registers FIGURES (publication viz)
