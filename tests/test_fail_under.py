import json

import pytest

from rag_eval.cli import check_thresholds, main


def test_check_thresholds():
    summary = {"mrr": 0.6, "recall@5": 1.0}
    assert check_thresholds(summary, ["recall@5=0.9"]) == []
    assert check_thresholds(summary, ["mrr=0.8", "faithfulness=0.9"]) == [
        "FAIL mrr: 0.600 < 0.8",
        "FAIL faithfulness: missing < 0.9",
    ]
    with pytest.raises(SystemExit):
        check_thresholds(summary, ["mrr"])


def test_cli_exit_code(tmp_path, capsys):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"question": "q", "retrieved_ids": ["x", "a"], "relevant_ids": ["a"]}) + "\n")
    assert main(["run", str(path), "--no-judge", "--fail-under", "mrr=0.4"]) == 0
    assert main(["run", str(path), "--no-judge", "--fail-under", "mrr=0.9"]) == 1
    assert "FAIL mrr: 0.500 < 0.9" in capsys.readouterr().err
