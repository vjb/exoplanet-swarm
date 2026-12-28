import numpy as np
import pytest

from exoplanet_swarm.charts import draw, fold
from exoplanet_swarm.lightcurve import prepare
from exoplanet_swarm.search import build_candidate
from tests.signals import add_dips, quiet_star


def test_chart_is_drawn_and_shows_the_dip(tmp_path):
    raw = add_dips(quiet_star(), 7.3, 2e-3, 0.2, 1.3)
    lc = prepare(raw)
    c = build_candidate(lc, 7.3, 1.3, 0.2)
    path = tmp_path / "star.png"
    draw(raw, lc, c, "Made-up star", path)
    assert path.read_bytes().startswith(b"\x89PNG")
    _, _, hours, average = fold(lc, c)
    assert 1 - average[np.abs(hours) < 1].mean() == pytest.approx(2e-3, rel=0.1)
    assert 1 - average[np.abs(hours) > 4].mean() == pytest.approx(0, abs=5e-5)
