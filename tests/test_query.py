from __future__ import annotations

from datetime import datetime

import pytest

from src.db import create_session_factory, insert_events
from src.query_builder import generate_sql_for_query
from src.query_executor import execute_readonly_sql
from src.schemas import GeneratedEvent


class StaticGenerator:
    def __init__(self, sql: str) -> None:
        self.sql = sql

    def generate_sql(self, prompt: str) -> str:
        assert "Database schema" in prompt
        return self.sql


def test_generate_sql_for_query_strips_semicolon() -> None:
    sql = generate_sql_for_query("show overspeed", StaticGenerator("SELECT * FROM events;"))

    assert sql == "SELECT * FROM events"


def test_execute_readonly_sql_blocks_writes() -> None:
    session_factory = create_session_factory("sqlite:///:memory:")
    with session_factory() as session:
        with pytest.raises(ValueError):
            execute_readonly_sql(session, "DELETE FROM events")


def test_execute_readonly_sql_returns_rows() -> None:
    session_factory = create_session_factory("sqlite:///:memory:")
    with session_factory() as session:
        insert_events(
            session,
            [
                GeneratedEvent(
                    track_id=1,
                    camera_id="cam",
                    event_type="overspeed",
                    time_start=datetime(2026, 6, 2, 10, 0, 0),
                    time_end=datetime(2026, 6, 2, 10, 0, 2),
                    lat=12.0,
                    lon=77.0,
                    lane_number=1,
                    vehicle_type="car",
                    details={"max_speed_kmh": 80},
                )
            ],
        )
        session.commit()

        rows = execute_readonly_sql(session, "SELECT event_type FROM events")

    assert rows == [{"event_type": "overspeed"}]
