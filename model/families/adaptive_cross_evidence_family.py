"""Adaptive Cross-modal Evidence Family (ACEF) for LMVD.

This wrapper keeps the V4 PACMambaLegacy implementation intact. The public class
name is updated for RVE-Mamba, while internal attribute names remain unchanged
to preserve checkpoint compatibility and exact forward behavior.
"""

from ..pacmamba_legacy import PACMambaLegacy


class AdaptiveCrossEvidenceFamily(PACMambaLegacy):
    """LMVD adaptive cross-modal family, behavior-equivalent to V4 `pacmamba_legacy`."""

    family_name = "Adaptive Cross-modal Evidence Family"
    family_alias = "ACEF"

