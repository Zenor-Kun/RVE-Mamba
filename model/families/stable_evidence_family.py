"""Stable Evidence Family (SEF) for D-Vlog.

This is a naming wrapper around the protected V4 D-Vlog path. It intentionally
inherits the original implementation without renaming internal modules, so the
forward computation and checkpoint keys stay compatible with V4.
"""

from ..depmamba_base import DepMambaBase


class StableEvidenceFamily(DepMambaBase):
    """D-Vlog stable evidence family, behavior-equivalent to V4 `depmamba`."""

    family_name = "Stable Evidence Family"
    family_alias = "SEF"

