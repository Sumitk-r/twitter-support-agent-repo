from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return ""
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _clean_yaml_lines(text: str) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        rows.append((indent, raw.strip()))
    return rows


def _parse_yaml_block(
    rows: list[tuple[int, str]],
    index: int,
    indent: int,
) -> tuple[Any, int]:
    if index >= len(rows):
        return {}, index

    if rows[index][1].startswith("- "):
        items = []
        while index < len(rows) and rows[index][0] == indent and rows[index][1].startswith("- "):
            item_text = rows[index][1][2:].strip()
            index += 1
            if item_text and ":" in item_text:
                key, value = item_text.split(":", 1)
                item: dict[str, Any] = {key.strip(): _parse_scalar(value)}
                if index < len(rows) and rows[index][0] > indent:
                    nested, index = _parse_yaml_block(rows, index, rows[index][0])
                    if isinstance(nested, dict):
                        item.update(nested)
                items.append(item)
            elif item_text:
                items.append(_parse_scalar(item_text))
                if index < len(rows) and rows[index][0] > indent:
                    _, index = _parse_yaml_block(rows, index, rows[index][0])
            elif index < len(rows) and rows[index][0] > indent:
                nested, index = _parse_yaml_block(rows, index, rows[index][0])
                items.append(nested)
            else:
                items.append("")
        return items, index

    data: dict[str, Any] = {}
    while index < len(rows) and rows[index][0] == indent and not rows[index][1].startswith("- "):
        text = rows[index][1]
        if ":" not in text:
            raise ValueError(f"Unsupported config line: {text}")
        key, value = text.split(":", 1)
        key = key.strip()
        value = value.strip()
        index += 1
        if value:
            data[key] = _parse_scalar(value)
        elif index < len(rows) and rows[index][0] > indent:
            nested, index = _parse_yaml_block(rows, index, rows[index][0])
            data[key] = nested
        else:
            data[key] = {}
    return data, index


def _parse_yaml_subset(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    rows = _clean_yaml_lines(text)
    if not rows:
        return {}
    parsed, _ = _parse_yaml_block(rows, 0, rows[0][0])
    if not isinstance(parsed, dict):
        raise ValueError("Top-level config must be a mapping.")
    return parsed


def load_yaml(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data or {}
    except ModuleNotFoundError:
        return _parse_yaml_subset(text)
