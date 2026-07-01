from __future__ import annotations

import os
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, jsonify, request

from src.db import Event, create_session_factory
from src.query_builder import SQLGenerator, generate_sql_for_query
from src.query_executor import execute_readonly_sql


class RuleBasedSQLGenerator:
    """Small local fallback until a real LLM provider is configured."""

    def generate_sql(self, prompt: str) -> str:
        lowered = prompt.lower()
        event_type = None
        for candidate in ("overspeed", "lane_change", "wrong_way", "harsh_brake", "congestion"):
            if candidate.replace("_", " ") in lowered or candidate in lowered:
                event_type = candidate
                break

        where = f"WHERE event_type = '{event_type}'" if event_type else ""
        return f"""
SELECT id, track_id, camera_id, event_type, time_start, time_end, lat, lon,
       lane_number, vehicle_type, details_json
FROM events
{where}
ORDER BY time_start DESC
LIMIT 100
""".strip()


def create_app(
    database_url: str | None = None,
    sql_generator: SQLGenerator | None = None,
) -> Flask:
    app = Flask(__name__)
    session_factory = create_session_factory(
        database_url or os.getenv("TRAFFIC_DB_URL", "sqlite:///data/traffic.db")
    )
    generator = sql_generator or RuleBasedSQLGenerator()

    @app.get("/health")
    def health() -> tuple[dict[str, str], int]:
        return {"status": "ok"}, 200

    @app.get("/events")
    def list_events():
        event_type = request.args.get("event_type")
        limit = min(int(request.args.get("limit", "100")), 500)
        with session_factory() as session:
            query = session.query(Event).order_by(Event.time_start.desc()).limit(limit)
            if event_type:
                query = query.filter(Event.event_type == event_type)
            rows = [
                {
                    "id": event.id,
                    "track_id": event.track_id,
                    "camera_id": event.camera_id,
                    "event_type": event.event_type,
                    "time_start": event.time_start.isoformat(),
                    "time_end": event.time_end.isoformat() if event.time_end else None,
                    "lat": event.lat,
                    "lon": event.lon,
                    "lane_number": event.lane_number,
                    "vehicle_type": event.vehicle_type,
                    "details_json": event.details_json,
                }
                for event in query.all()
            ]
        return jsonify(rows)

    @app.post("/query")
    def query_events():
        payload = request.get_json(silent=True) or {}
        user_query = payload.get("query")
        if not user_query:
            return jsonify({"error": "query is required"}), 400

        sql = generate_sql_for_query(str(user_query), generator)
        with session_factory() as session:
            rows = execute_readonly_sql(session, sql)
        return jsonify({"sql": sql, "rows": rows})

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000, debug=True)
