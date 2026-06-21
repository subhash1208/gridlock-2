"""DuckDB connection manager — singleton pattern with spatial extension."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import duckdb

from src.core.config import get_settings

logger = logging.getLogger(__name__)


class DuckDBManager:
    """Singleton DuckDB connection manager.

    Provides a single shared connection across the application lifetime.
    The spatial extension is installed and loaded on first connect.

    Example::

        db = DuckDBManager()
        rows = db.execute("SELECT count(*) FROM read_parquet('data.parquet')")
    """

    _instance: DuckDBManager | None = None
    _connection: duckdb.DuckDBPyConnection | None = None

    def __new__(cls) -> DuckDBManager:
        """Ensure only one instance of DuckDBManager exists per process."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def connect(self) -> duckdb.DuckDBPyConnection:
        """Create or return the existing DuckDB connection.

        Installs and loads the spatial extension on first connection.
        Subsequent calls return the cached connection without re-initialising.

        Returns:
            Active DuckDB connection.
        """
        if self._connection is not None:
            return self._connection

        settings = get_settings()
        self._connection = duckdb.connect(settings.DUCKDB_PATH)
        logger.info("DuckDB connected at path: %s", settings.DUCKDB_PATH)

        try:
            self._connection.execute("INSTALL spatial; LOAD spatial;")
            logger.info("DuckDB spatial extension loaded successfully")
        except Exception as exc:
            logger.warning("DuckDB spatial extension unavailable: %s", exc)

        return self._connection

    def execute(
        self,
        query: str,
        params: list[Any] | None = None,
    ) -> list[Any]:
        """Execute a SQL query and return all result rows.

        Args:
            query: SQL query string (use ? placeholders for positional params).
            params: Optional list of positional parameters.

        Returns:
            List of result rows as tuples.

        Raises:
            RuntimeError: If the connection is not initialised.
        """
        conn = self.connect()
        try:
            if params:
                result = conn.execute(query, params)
            else:
                result = conn.execute(query)
            return result.fetchall()
        except Exception as exc:
            logger.exception("DuckDB query failed: %s", exc)
            raise

    def execute_df(
        self,
        query: str,
        params: list[Any] | None = None,
    ) -> Any:
        """Execute a SQL query and return results as a pandas DataFrame.

        Args:
            query: SQL query string.
            params: Optional list of positional parameters.

        Returns:
            pandas DataFrame with query results.
        """
        conn = self.connect()
        try:
            if params:
                return conn.execute(query, params).df()
            return conn.execute(query).df()
        except Exception as exc:
            logger.exception("DuckDB execute_df failed: %s", exc)
            raise

    def load_parquet(self, parquet_path: Path, table_name: str = "violations") -> None:
        """Register a parquet file as a virtual DuckDB table.

        Args:
            parquet_path: Path to the parquet file to load.
            table_name: Name to assign the virtual table. Defaults to 'violations'.
                Must be a valid SQL identifier (letters, digits, underscores only,
                cannot start with a digit).

        Raises:
            ValueError: If ``table_name`` contains characters outside ``[a-zA-Z_][a-zA-Z0-9_]*``.
        """
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", table_name):
            raise ValueError(
                f"Invalid table name {table_name!r} — only letters, digits, and underscores "
                "are allowed and the name must not start with a digit."
            )
        conn = self.connect()
        # table_name is validated above; quote it for safety against reserved words.
        sql = f'CREATE OR REPLACE VIEW "{table_name}" AS SELECT * FROM read_parquet(?)'
        conn.execute(sql, [str(parquet_path)])
        logger.info("Registered parquet view '%s' from: %s", table_name, parquet_path)

    def close(self) -> None:
        """Close the DuckDB connection and reset the singleton state.

        Safe to call multiple times; subsequent calls are no-ops.
        """
        if self._connection is not None:
            self._connection.close()
            self._connection = None
            logger.info("DuckDB connection closed")
