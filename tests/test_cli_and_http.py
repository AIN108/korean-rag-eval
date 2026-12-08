import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from rag_eval import cli
from rag_eval.ollama import OllamaClient, OllamaError


@pytest.mark.parametrize("args", [
    ["-v", "validate", "--config", "configs/default.yaml"],
    ["validate", "--config", "configs/default.yaml", "-v"],
])
def test_verbose_flag_before_and_after_subcommand(monkeypatch, args):
    calls = []
    monkeypatch.setattr(cli, "cmd_validate", lambda path: calls.append(path) or 0)
    assert cli.main(args) == 0 and len(calls) == 1


def test_export_text_does_not_require_a_qa_file(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("정규화할 원문\r\n본문", encoding="utf-8")
    cfg = SimpleNamespace(docs_dir=docs, output_dir=tmp_path / "results")
    monkeypatch.setattr(cli, "load_config", lambda path: cfg)
    assert cli.main(["export-text", "--config", "not-yet-annotated.yaml"]) == 0
    (out,) = cfg.output_dir.glob("annotation-text-*")
    index = json.loads((out / "index.json").read_text("utf-8"))
    assert index[0]["doc_id"] == "a.md" and index[0]["file"] == "a.md.txt"
    assert (out / "a.md.txt").read_text("utf-8") == "정규화할 원문\n본문"


def test_cli_returns_failure_code_when_run_has_request_errors(tmp_path, monkeypatch):
    from rag_eval import runner

    (tmp_path / "manifest.json").write_text('{"status":"completed_with_errors"}', "utf-8")
    cfg = SimpleNamespace(ollama_url="http://localhost:11434", temperature=0, seed=42)
    monkeypatch.setattr(cli, "load_config", lambda path: cfg)
    monkeypatch.setattr(runner, "run_experiment", lambda *args, **kwargs: tmp_path)
    assert cli.cmd_run(tmp_path / "cfg.yaml") == 1


@pytest.mark.parametrize("response", [[], "not-json"])
def test_invalid_http_response_becomes_domain_error_and_closes(response):
    client = OllamaClient("http://localhost:11434")
    resp = Mock(ok=True, status_code=200)
    if response == "not-json":
        resp.json.side_effect = ValueError("bad json")
    else:
        resp.json.return_value = response
    client._session.post = Mock(return_value=resp)
    try:
        with pytest.raises(OllamaError, match="JSON"):
            client.post("/api/chat", {"model": "fake"})
        resp.close.assert_called_once()
    finally:
        client.close()


@pytest.mark.parametrize(("value", "expected"), [
    ("0.0.0.0", "http://0.0.0.0:11434"),
    ("localhost", "http://localhost:11434"),
    ("127.0.0.1:8080", "http://127.0.0.1:8080"),
    ("[::1]", "http://[::1]:11434"),
    ("gpu-box/ollama/", "http://gpu-box:11434/ollama"),
    # 스킴을 명시한 값은 기존처럼 그대로 쓴다.
    ("http://localhost:11434", "http://localhost:11434"),
    ("https://ollama.example.com", "https://ollama.example.com"),
])
def test_base_url_defaults_to_ollama_port_without_scheme(value, expected):
    client = OllamaClient(value)
    try:
        assert client.base_url == expected
    finally:
        client.close()


def test_timeout_is_reported_without_uncaught_requests_exception():
    client = OllamaClient("http://localhost:11434", timeout=1)
    client._session.post = Mock(side_effect=requests.Timeout())
    try:
        with pytest.raises(OllamaError, match="1초"):
            client.post("/api/chat", {})
    finally:
        client.close()


def test_broken_config_yaml_prints_error_and_exits_1(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [x\n", encoding="utf-8")  # 닫히지 않은 리스트
    assert cli.main(["validate", "--config", str(bad)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("오류: ") and "Traceback" not in err


def test_broken_glossary_yaml_prints_error_and_exits_1(tmp_path, capsys, sample_docs_dir, sample_qa_path):
    glossary = tmp_path / "glossary.yaml"
    glossary.write_text("용어: [term\n", encoding="utf-8")
    config = tmp_path / "cfg.yaml"
    config.write_text(
        json.dumps({
            "name": "t", "docs_dir": str(sample_docs_dir), "qa_path": str(sample_qa_path),
            "output_dir": str(tmp_path / "results"), "chunking": [{"size": 300, "overlap": 50}],
            "embed_models": ["dummy"], "llm_models": [], "query_expansions": [None, str(glossary)],
        }, ensure_ascii=False),  # JSON은 YAML의 부분집합
        encoding="utf-8",
    )
    assert cli.main(["validate", "--config", str(config)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("오류: ") and "Traceback" not in err
