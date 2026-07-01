from __future__ import annotations

import numpy as np

from src.calibration import ViewTransformer
from src.speed_heading import (
    haversine_distance_m,
    heading_deg_from_points,
    speed_kmh_from_points,
)


def test_view_transformer_maps_corners() -> None:
    source = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    target = np.array([[1, 1], [2, 1], [2, 2], [1, 2]], dtype=np.float32)
    transformer = ViewTransformer(source, target)

    transformed = transformer.transform_points(np.array([[10, 10]], dtype=np.float32))

    assert np.allclose(transformed[0], [2, 2], atol=1e-5)
    assert transformer.contains_image_point(5, 5)
    assert not transformer.contains_image_point(20, 20)


def test_haversine_speed_and_heading() -> None:
    distance = haversine_distance_m(0.0, 0.0, 0.0, 0.001)

    assert 111.0 < distance < 112.0
    assert 39.9 < speed_kmh_from_points(0.0, 0.0, 0.0, 0.001, 10.0) < 40.5
    assert 89.0 < heading_deg_from_points(0.0, 0.0, 0.0, 0.001) < 91.0
