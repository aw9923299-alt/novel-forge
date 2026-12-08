"""INVARIANT: SQL transactions belong to the story store, which receives idle sessions."""

import os
import re
from atexit import register
from contextlib import contextmanager
from functools import partial
from threading import Lock

from psycopg_pool import ConnectionPool

_ROLE_BUDGETS = {
    "api": (1, 8),
    "agent": (0, 4),
    "chapter": (0, 4),
    "content": (0, 4),
    "source": (0, 3),
    "mkaos": (0, 3),
    "book": (0, 3),
    "book_followup": (0, 3),
    "callback": (0, 2),
    "dispatch": (0, 3),
    "outbox": (0, 2),
    "maintenance": (0, 2),
    "migration": (0, 1),
    "test": (0, 4),
}
_pools: dict[tuple, ConnectionPool] = {}
_pool_lock = Lock()


def _milliseconds(value: str) -> str:
    raw = value.strip().lower()
    if raw.endswith("ms"):
        return str(int(raw[:-2]))
    if raw.endswith("s"):
        return str(int(float(raw[:-1]) * 1000))
    return str(int(raw))


def _connection_settings(role: str) -> tuple[dict, dict[str, str]]:
    env = os.environ
    prefix = f"NOVEL_FORGE_DB_{role.upper()}_POOL_"
    default_min, default_max = _ROLE_BUDGETS[role]
    min_size = int(env.get(prefix + "MIN_SIZE") or default_min)
    max_size = int(env.get(prefix + "MAX_SIZE") or default_max)
    max_waiting = int(env.get(prefix + "MAX_WAITING") or default_max * 2)
    timeout = float(env.get("NOVEL_FORGE_DB_POOL_TIMEOUT") or 5)
    if min_size < 0 or max_size <= 0 or min_size > max_size:
        raise ValueError("database pool size is invalid")
    if max_waiting <= 0 or timeout <= 0:
        raise ValueError("database pool waiting bounds must be positive")
    search_path = env.get("NOVEL_FORGE_DB_SEARCH_PATH") or "public"
    if not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*(,[A-Za-z_][A-Za-z0-9_]*)*", search_path
    ):
        raise ValueError("database search_path contains an unsafe identifier")
    session = {
        "application_name": (
            env.get("NOVEL_FORGE_SERVICE_NAME") or f"novel-forge-{role}"
        ).strip(),
        "statement_timeout": _milliseconds(
            env.get("NOVEL_FORGE_DB_STATEMENT_TIMEOUT") or "30000"
        ),
        "lock_timeout": _milliseconds(env.get("NOVEL_FORGE_DB_LOCK_TIMEOUT") or "5000"),
        "idle_in_transaction_session_timeout": _milliseconds(
            env.get("NOVEL_FORGE_DB_IDLE_TRANSACTION_TIMEOUT") or "30000"
        ),
        "timezone": env.get("NOVEL_FORGE_DB_TIMEZONE") or "UTC",
        "search_path": search_path,
    }

    pool = {
        "min_size": min_size,
        "max_size": max_size,
        "max_waiting": max_waiting,
        "timeout": timeout,
        "max_lifetime": float(env.get("NOVEL_FORGE_DB_POOL_MAX_LIFETIME") or 3600),
        "max_idle": float(env.get("NOVEL_FORGE_DB_POOL_MAX_IDLE") or 300),
        "reconnect_timeout": float(
            env.get("NOVEL_FORGE_DB_POOL_RECONNECT_TIMEOUT") or 30
        ),
        "num_workers": int(env.get("NOVEL_FORGE_DB_POOL_WORKERS") or 3),
    }
    return pool, session


def _open_pool(
    dsn: str, role: str, options: dict, session: dict[str, str]
) -> ConnectionPool:
    def configure(connection):
        with connection.transaction(), connection.cursor() as cursor:
            for name, value in session.items():
                cursor.execute("SELECT set_config(%s, %s, false)", (name, value))

    pool = ConnectionPool(
        conninfo=dsn,
        **options,
        configure=configure,
        check=ConnectionPool.check_connection,
        open=False,
        name=f"novel-forge-{role}",
    )
    try:
        pool.open(wait=options["min_size"] > 0, timeout=options["timeout"])
    except BaseException:
        pool.close()
        raise
    return pool


@contextmanager
def _idle_connection(pool: ConnectionPool):
    connection = pool.getconn()
    try:
        yield connection
    finally:
        try:
            if not connection.closed:
                connection.rollback()
        except BaseException:
            connection.close()
            raise
        finally:
            pool.putconn(connection)


def connection_factory(dsn: str, *, role: str | None = None):
    role = (
        (role or os.environ.get("NOVEL_FORGE_DATABASE_ROLE") or "api").strip().lower()
    )
    if role not in _ROLE_BUDGETS:
        raise ValueError(f"unsupported database role: {role}")
    options, session = _connection_settings(role)
    key = dsn, role, tuple(options.items()), tuple(session.items())
    with _pool_lock:
        pool = _pools.get(key)
        if pool is None:
            pool = _pools[key] = _open_pool(dsn, role, options, session)
        return partial(_idle_connection, pool)


@register
def close_all_pools() -> None:
    with _pool_lock:
        pools = tuple(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close()
