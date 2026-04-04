from __future__ import annotations

import pypic


def test_top_level_exports_are_available():
    assert set(pypic.__all__) == {"io", "physics", "plot", "processing", "utils"}
    constants = pypic.physics.Constants()
    assert constants.um > 0
    assert constants.fs > 0
