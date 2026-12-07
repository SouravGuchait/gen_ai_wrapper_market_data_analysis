import hashlib
import json


def query_hash(sql: str) -> str:
    return hashlib.sha256(sql.strip().encode("utf-8")).hexdigest()


def payload_hash(
    sql: str,
    parameters: dict[str, str],
    database: str,
    views: list[str],
    row_limit: int,
) -> str:
    body = json.dumps(
        {
            "database": database,
            "parameters": parameters,
            "row_limit": row_limit,
            "sql": sql.strip(),
            "views": views,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()
