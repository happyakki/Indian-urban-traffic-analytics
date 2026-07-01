from __future__ import annotations

from typing import Protocol


SCHEMA_DESCRIPTION = """
Database schema:

vehicles(
  id, track_id, camera_id, first_seen_time, last_seen_time, vehicle_type,
  max_speed_kmh, avg_speed_kmh, total_distance_m, num_lane_changes
)

samples(
  id, track_id, camera_id, timestamp, lat, lon, speed_kmh, heading_deg,
  lane_number, vehicle_type, confidence
)

events(
  id, track_id, camera_id, event_type, time_start, time_end, lat, lon,
  lane_number, vehicle_type, details_json
)

Only generate read-only SQLite SELECT statements. Prefer querying events for
operator questions about overspeed, lane_change, wrong_way, harsh_brake,
congestion, and stopped_vehicle incidents.
""".strip()


class SQLGenerator(Protocol):
    def generate_sql(self, prompt: str) -> str:
        ...


def build_nl_to_sql_prompt(user_query: str) -> str:
    return f"""
You convert Indian traffic analytics questions into SQL.

{SCHEMA_DESCRIPTION}

Rules:
- Output SQL only.
- Use SQLite-compatible syntax.
- Only produce SELECT statements.
- Limit broad result sets to 100 rows.
- Use events.details_json for event-specific fields such as max_speed_kmh,
  speed_limit_kmh, from_lane, to_lane, avg_speed_kmh, and vehicle_count.

Question:
{user_query}
""".strip()


def generate_sql_for_query(user_query: str, generator: SQLGenerator) -> str:
    sql = generator.generate_sql(build_nl_to_sql_prompt(user_query)).strip()
    if sql.endswith(";"):
        sql = sql[:-1].strip()
    return sql
