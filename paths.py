"""Каталог постоянных данных (логи и отчёты).

Приоритет:
1. DATA_DIR
2. RAILWAY_VOLUME_MOUNT_PATH (Railway выставляет автоматически при монтировании Volume)
3. Текущая рабочая директория — как раньше: ./logs и ./reports
"""
from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

LEGACY_LOGS_DIR = Path("logs")
LEGACY_REPORTS_DIR = Path("reports")


def resolve_data_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    for key in ("DATA_DIR", "RAILWAY_VOLUME_MOUNT_PATH"):
        raw = (env.get(key) or "").strip()
        if raw:
            return Path(raw)
    return Path(".")


def logs_path(data_dir: Path | None = None) -> Path:
    return (data_dir if data_dir is not None else resolve_data_dir()) / "logs"


def reports_path(data_dir: Path | None = None) -> Path:
    return (data_dir if data_dir is not None else resolve_data_dir()) / "reports"


def _has_entries(directory: Path) -> bool:
    try:
        return directory.is_dir() and any(directory.iterdir())
    except OSError:
        return False


def _same_dir(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return False


def migrate_legacy_data(
    data_dir: Path | None = None,
    *,
    legacy_logs: Path = LEGACY_LOGS_DIR,
    legacy_reports: Path = LEGACY_REPORTS_DIR,
) -> list[str]:
    """Копирует ./logs и ./reports в DATA_DIR, если целевые каталоги пусты.

    Возвращает список скопированных путей.
    """
    data_dir = data_dir if data_dir is not None else resolve_data_dir()
    copied: list[str] = []

    pairs = (
        (legacy_logs, data_dir / "logs"),
        (legacy_reports, data_dir / "reports"),
    )
    for legacy, dest in pairs:
        if _same_dir(legacy, dest):
            continue
        if not _has_entries(legacy):
            continue

        dest.mkdir(parents=True, exist_ok=True)
        if _has_entries(dest):
            logger.info(
                "Пропуск миграции %s: каталог %s уже содержит файлы",
                legacy,
                dest,
            )
            continue

        for item in legacy.iterdir():
            target = dest / item.name
            if item.is_file():
                shutil.copy2(item, target)
                copied.append(str(target))
            elif item.is_dir():
                shutil.copytree(item, target)
                copied.append(str(target))

        logger.info("Миграция данных: %s → %s", legacy, dest)

    return copied


def ensure_data_dirs(data_dir: Path | None = None) -> Path:
    data_dir = data_dir if data_dir is not None else resolve_data_dir()
    migrate_legacy_data(data_dir)
    (data_dir / "logs").mkdir(parents=True, exist_ok=True)
    (data_dir / "reports").mkdir(parents=True, exist_ok=True)
    return data_dir


DATA_DIR = resolve_data_dir()
LOGS_DIR = str(logs_path(DATA_DIR))
REPORTS_DIR = str(reports_path(DATA_DIR))

ensure_data_dirs(DATA_DIR)
