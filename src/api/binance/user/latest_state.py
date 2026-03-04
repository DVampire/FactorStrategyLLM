"""最新状态表 — 通用 key-value 单行存储，用于持久化当前最新快照。

典型用途:
  - 因子分析 HTML (key = "factor_html:{symbol}" 或 "factor_html")
  - 策略当前状态、最新参数快照等

设计原则:
  - 每个 key 始终只保留 1 条记录（UPSERT）
  - 即使每根 bar 都写入，存储量也只有 1 × value_size
  - 回测和实时走同一代码路径，完全一致
"""

import sqlite3
from datetime import datetime, timezone
from typing import Optional

from src.api.binance.types import Database


class LatestStateDatabase(Database):
    """通用 key-value 单行状态表。

    每个 key 只保留最新 value，通过 INSERT OR REPLACE 实现 upsert。
    """

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS latest_state (
                key        TEXT PRIMARY KEY,
                value      TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT ''
            )
        """)

    def set(self, key: str, value: str) -> None:
        """写入或更新一条 key-value 记录。"""
        now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO latest_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value      = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, now),
            )
            conn.commit()

    def get(self, key: str, default: str = "") -> str:
        """读取指定 key 的值，不存在时返回 default。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM latest_state WHERE key = ?",
                (key,),
            ).fetchone()
        return row[0] if row else default

    # ------------------------------------------------------------------
    # 因子分析 JSON 快捷方法
    # ------------------------------------------------------------------

    def set_factor_json(self, json_str: str, symbol: str = "") -> None:
        """更新最新因子分析 JSON payload（轻量，约 2~5 KB）。"""
        key = f"factor_json:{symbol}" if symbol else "factor_json"
        self.set(key, json_str)

    def get_factor_json(self, symbol: str = "") -> str:
        """读取最新因子分析 JSON payload。"""
        key = f"factor_json:{symbol}" if symbol else "factor_json"
        return self.get(key, default="")
