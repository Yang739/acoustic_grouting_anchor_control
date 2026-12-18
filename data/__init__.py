# -*- coding: utf-8 -*-
"""数据层包标记：对外导出仓储类 DataRepository。

依赖：repository.py（标准库 sqlite3 / csv）与 schema.sql。
作者：寇豆码（Kou，工程师）。
"""

from .repository import DataRepository

__all__ = ["DataRepository"]
