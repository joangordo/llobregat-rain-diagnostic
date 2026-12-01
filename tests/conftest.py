from __future__ import annotations

import pytest

from llobregat_diag.synthetic import synthetic_data


@pytest.fixture(scope="session")
def synth():
    """A small synthetic basin (6 years, horizons 3 and 6 h)."""
    return synthetic_data(years=6, horizons=(3, 6))
