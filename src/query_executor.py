from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session


def execute_readonly_sql(session: Session, sql: str) -> list[dict[str, Any]]:
    _validate_readonly_select(sql)
    result = session.execute(text(sql))
    return [dict(row._mapping) for row in result]


def _validate_readonly_select(sql: str) -> None:
    stripped = sql.strip()
    if not stripped:
        raise ValueError("SQL cannot be empty")

    normalized = " ".join(stripped.lower().split())
    forbidden_tokens: Sequence[str] = (
        "insert ",
        "update ",
        "delete ",
        "drop ",
        "alter ",
        "create ",
        "replace ",
        "truncate ",
        "attach ",
        "detach ",
        "pragma ",
    )
    if not normalized.startswith("select "):
        raise ValueError("Only SELECT statements are allowed")
    if ";" in stripped:
        raise ValueError("Multiple SQL statements are not allowed")
    if any(token in normalized for token in forbidden_tokens):
        raise ValueError("SQL contains a forbidden write/admin operation")
