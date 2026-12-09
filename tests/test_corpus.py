import pytest

from rag_eval.corpus import Document, chunk_document, load_documents


def test_chunks_cover_text_and_keep_offsets():
    text = "가나다라마. " * 50
    doc = Document("d.md", text)
    chunks = chunk_document(doc, size=40, overlap=10)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)
    for c in chunks:
        assert text[c.start : c.end] == c.text
        assert len(c.text) <= 40
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        assert cur.start <= prev.end  # 빈틈 없음


def test_chunk_prefers_sentence_boundary():
    doc = Document("d.md", "첫 문장입니다. 두 번째 문장은 조금 더 깁니다. 세 번째.")
    first = chunk_document(doc, size=30, overlap=0)[0]
    assert first.text.endswith("깁니다. ")


def test_short_document_single_chunk():
    chunks = chunk_document(Document("d.md", "짧은 문서"), size=100, overlap=10)
    assert [c.text for c in chunks] == ["짧은 문서"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_chunk_config(size, overlap):
    with pytest.raises(ValueError):
        chunk_document(Document("d.md", "abc"), size, overlap)


def test_load_documents(sample_docs_dir, tmp_path):
    docs = load_documents(sample_docs_dir)
    assert [d.doc_id for d in docs] == ["sample_lab_rules.md"]
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)


def _docs_with_results_inside(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("실제 문서 본문", encoding="utf-8")
    results = docs / "results"
    (results / ".cache" / "text").mkdir(parents=True)
    (results / ".cache" / "text" / "0123abcd.txt").write_text("PDF 추출 캐시", encoding="utf-8")
    (results / "run-20260101-000000").mkdir()
    (results / "run-20260101-000000" / "summary.md").write_text("# 이전 실행 요약", encoding="utf-8")
    return docs, results


def test_load_documents_skips_output_dir_inside_docs_dir(tmp_path):
    docs, results = _docs_with_results_inside(tmp_path)
    loaded = load_documents(docs, text_cache_dir=results / ".cache" / "text", exclude_dir=results)
    assert [d.doc_id for d in loaded] == ["a.md"]


def test_exclude_dir_outside_docs_dir_changes_nothing(tmp_path, sample_docs_dir):
    # 기본 설정처럼 output_dir이 docs_dir 밖이면 읽는 문서가 같다
    expected = load_documents(sample_docs_dir)
    assert load_documents(sample_docs_dir, exclude_dir=tmp_path / "results") == expected


def test_exclude_dir_equal_to_or_containing_docs_dir_does_not_hide_documents(tmp_path, sample_docs_dir):
    # docs_dir 자체나 그 상위 폴더가 output_dir이면 문서를 숨기지 않는다 (docs_dir 안의 하위 폴더일 때만 제외)
    expected = load_documents(sample_docs_dir)
    assert load_documents(sample_docs_dir, exclude_dir=sample_docs_dir) == expected
    assert load_documents(sample_docs_dir, exclude_dir=sample_docs_dir.parent) == expected


def test_validate_ignores_results_inside_docs_dir(tmp_path, monkeypatch, capsys, sample_qa_path):
    import json

    from rag_eval import cli

    docs, results = _docs_with_results_inside(tmp_path)
    sample = sample_qa_path.parents[1] / "docs" / "sample_lab_rules.md"
    (docs / "sample_lab_rules.md").write_text(sample.read_text(encoding="utf-8"), encoding="utf-8")
    config = tmp_path / "cfg.yaml"
    config.write_text(json.dumps({
        "name": "t", "docs_dir": str(docs), "qa_path": str(sample_qa_path), "output_dir": str(results),
        "chunking": [{"size": 300, "overlap": 50}], "embed_models": ["dummy"], "llm_models": [],
    }, ensure_ascii=False), encoding="utf-8")
    assert cli.main(["validate", "--config", str(config)]) == 0
    assert "문서 2개" in capsys.readouterr().out  # a.md, sample_lab_rules.md (results/ 아래 2개 제외)
