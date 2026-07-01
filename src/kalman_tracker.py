from __future__ import annotations

import numpy as np


class VehicleKalmanFilter:
    """Constant-acceleration Kalman filter for GPS lat/lon tracks."""

    def __init__(
        self,
        lat: float,
        lon: float,
        process_variance: float = 1e-6,
        measurement_variance: float = 1e-5,
    ) -> None:
        self.x = np.array([lat, lon, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.p = np.eye(6, dtype=np.float64)
        self.q_scale = process_variance
        self.r = np.eye(2, dtype=np.float64) * measurement_variance
        self.h = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )

    def predict(self, dt: float) -> None:
        dt = max(float(dt), 0.0)
        half_dt2 = 0.5 * dt * dt
        f = np.array(
            [
                [1.0, 0.0, dt, 0.0, half_dt2, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0, half_dt2],
                [0.0, 0.0, 1.0, 0.0, dt, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q = np.eye(6, dtype=np.float64) * self.q_scale
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + q

    def update(self, lat: float, lon: float) -> None:
        z = np.array([lat, lon], dtype=np.float64)
        y = z - self.h @ self.x
        s = self.h @ self.p @ self.h.T + self.r
        k = self.p @ self.h.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        identity = np.eye(6, dtype=np.float64)
        self.p = (identity - k @ self.h) @ self.p

    def get_state(self) -> tuple[float, float, float, float]:
        return float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])
