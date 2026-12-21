import pytest

from internnav.habitat_extensions.metrics import navigation_metric_means

torch = pytest.importorskip("torch")


def test_empty_navigation_metrics():
    empty = torch.empty(0)
    result = navigation_metric_means(sucs=empty, spls=empty, oss=empty, nes=empty, ndtws=empty)
    assert result == {"sucs_all": 0.0, "spls_all": 0.0, "oss_all": 0.0, "nes_all": 0.0, "ndtws_all": 0.0}


def test_no_finite_distances_does_not_discard_other_metrics():
    distances = torch.tensor([float("inf"), float("nan")])
    result = navigation_metric_means(
        sucs=torch.tensor([0.0, 1.0]),
        spls=torch.tensor([0.0, 0.5]),
        oss=torch.ones(2),
        nes=distances[torch.isfinite(distances)],
    )
    assert result == {"sucs_all": 0.5, "spls_all": 0.25, "oss_all": 1.0, "nes_all": 0.0}
