import json

from bench.qy_json_split_gate import build_gate_manifest, classify, load_requests


def test_classifies_open_json_and_strict_tool_requests():
    assert classify({"messages": []}) == "open"
    assert classify({"response_format": {"type": "text"}}) == "open"
    assert classify({"response_format": {"type": "json_object"}}) == "json"
    assert classify({"tools": [{"function": {"parameters": {"strict": True}}}]}) == "json"
    assert classify({"response_format": {"type": "yaml"}}) == "unsupported"


def test_manifest_selects_first_open_and_json_cases(tmp_path):
    source = tmp_path / "requests.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps({"id": "open-1", "messages": []}),
                json.dumps({"id": "json-1", "response_format": {"type": "json_object"}}),
                json.dumps({"id": "open-2", "response_format": {"type": "text"}}),
                json.dumps({"id": "json-2", "response_format": {"type": "json_schema"}}),
            ]
        )
        + "\n"
    )
    manifest = build_gate_manifest(source, first_per_group=1)

    assert manifest["total"] == 4
    assert manifest["groups"]["open"]["count"] == 2
    assert manifest["groups"]["json"]["count"] == 2
    assert manifest["first_gate"] == {"open": ["open-1"], "json": ["json-1"]}


def test_result_directory_loads_request_files(tmp_path):
    directory = tmp_path / "results"
    (directory / "0001").mkdir(parents=True)
    (directory / "0001" / "request.json").write_text(json.dumps({"messages": []}))

    rows = load_requests(directory)
    assert rows[0][0] == "0001\\request.json"
