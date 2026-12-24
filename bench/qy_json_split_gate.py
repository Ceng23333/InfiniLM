"""Split the replay workload into fast open and JSON gates.

The input can be a JSON list, JSONL file, or a result directory containing
``request.json`` files. This helper only plans and audits cases. The runner
that sends requests remains responsible for the c610 endpoint and GPU lease.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def _request_from_record(record: Any) -> dict:
    if isinstance(record, dict) and isinstance(record.get("request"), dict):
        return record["request"]
    if isinstance(record, dict):
        return record
    raise ValueError("each benchmark record must be an object")


def _record_id(record: Any, fallback: str) -> str:
    if isinstance(record, dict) and isinstance(record.get("id"), str):
        return record["id"]
    return fallback


def load_requests(source: str | Path) -> list[tuple[str, dict]]:
    path = Path(source)
    if path.is_dir():
        files = sorted(path.rglob("request.json"))
        return [(str(file.relative_to(path)), _request_from_record(json.loads(file.read_text()))) for file in files]
    text = path.read_text()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return [
            (_record_id(row, str(index)), _request_from_record(row))
            for index, row in enumerate(rows, 1)
        ]
    if isinstance(value, list):
        return [
            (_record_id(row, str(index)), _request_from_record(row))
            for index, row in enumerate(value, 1)
        ]
    if isinstance(value, dict) and isinstance(value.get("requests"), list):
        return [
            (_record_id(row, str(index)), _request_from_record(row))
            for index, row in enumerate(value["requests"], 1)
        ]
    return [(path.name, _request_from_record(value))]


def _has_strict_tool(request: dict) -> bool:
    for tool in request.get("tools") or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        parameters = function.get("parameters") if isinstance(function, dict) else None
        if isinstance(parameters, dict) and parameters.get("strict") is True:
            return True
    return False


def classify(request: dict) -> str:
    response_format = request.get("response_format")
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind in ("json_object", "json_schema") or _has_strict_tool(request):
        return "json"
    if response_format is None or kind == "text":
        return "open"
    return "unsupported"


def split_requests(rows: Iterable[tuple[str, dict]]) -> dict[str, list[dict]]:
    groups = {"open": [], "json": [], "unsupported": []}
    for case_id, request in rows:
        groups[classify(request)].append({"id": case_id, "request": request})
    return groups


def build_gate_manifest(source: str | Path, first_per_group: int = 2) -> dict:
    rows = load_requests(source)
    groups = split_requests(rows)
    return {
        "schema_version": 1,
        "source": str(source),
        "total": len(rows),
        "groups": {name: {"count": len(items), "cases": items} for name, items in groups.items()},
        "first_gate": {
            name: [item["id"] for item in items[:first_per_group]]
            for name, items in groups.items()
            if name != "unsupported"
        },
        "gate_order": ["open", "json", "full"],
        "requirements": {
            "open": ["HTTP 200", "finish reason is stop or length", "ordinary output contract preserved"],
            "json": ["HTTP 200", "output parses as a JSON object", "no decoder or transport error"],
            "full": ["all source cases accounted for", "no unsupported cases admitted", "serial and rerun comparison recorded"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="JSON, JSONL or result directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-per-group", type=int, default=2)
    args = parser.parse_args()
    if args.first_per_group < 1:
        raise SystemExit("--first-per-group must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build_gate_manifest(args.source, args.first_per_group), indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
