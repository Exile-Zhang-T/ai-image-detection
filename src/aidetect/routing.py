"""Input-size routing for the general and 32x32-specialist artifacts."""

from __future__ import annotations


def route_model(width: int, height: int, *, specialist_max_side: int = 32) -> str:
    """Select a model only for the input regime covered by its evidence.

    The specialist was trained and evaluated on 32x32 inputs. Inputs above that
    regime stay on the general detector rather than extrapolating the router.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if max(width, height) <= specialist_max_side:
        return "cifake32-specialist"
    return "general"
