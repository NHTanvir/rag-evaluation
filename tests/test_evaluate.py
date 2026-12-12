import json
import math

import pytest

from rag_eval import Example, answer_relevance, evaluate, faithfulness, load_jsonl
from rag_eval.cli import main

ROW = {
    "question": "Where is the Eiffel Tower?",
    "answer": "The Eiffel Tower is in Paris. It was moved to Mars in 2020.",
    "contexts": ["The Eiffel Tower is a landmark in Paris, France."],
    "retrieved_ids": ["d2", "d1"],
    "relevant_ids": ["d1"],
}


def test_faithfulness_flags_unsupported_claims(judge):
    result = faithfulness(judge, ROW["answer"], ROW["contexts"])
    assert result.score == 0.5 and result.unsupported == ["It was moved to Mars in 2020"]


def test_judge_failures_become_nan():
    class Broken:
        def complete(self, *args, **kwargs):
            return "no json"

    assert math.isnan(faithfulness(Broken(), "a", ["c"]).score)
    assert math.isnan(answer_relevance(Broken(), "q", "a"))


def test_evaluate_combines_retrieval_and_judge(judge):
    report = evaluate([Example(**ROW), Example(question="q", retrieved_ids=["d1"], relevant_ids=["d1"])], judge)
    summary = report.summary
    assert summary["mrr"] == pytest.approx(0.75) and summary["faithfulness"] == 0.5
    assert summary["answer_relevance"] == 1.0 and "2 examples" in report.to_text()


def test_load_jsonl_reports_bad_lines(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"question": "ok"}\n{"answer": "missing question"}\n')
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        load_jsonl(path)


def test_cli_retrieval_only(tmp_path, capsys):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(ROW) + "\n")
    assert main(["run", str(path), "--no-judge", "--json", "-k", "2"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["recall@2"] == 1.0 and "faithfulness" not in data["summary"]
