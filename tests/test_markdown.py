import json

from rag_eval import Report
from rag_eval.cli import main


def test_report_markdown_table():
    report = Report([{"mrr": 1.0}, {"mrr": 0.5}])
    assert report.to_markdown() == "| Metric | Mean |\n|---|---|\n| `mrr` | 0.750 |\n\n_2 examples_"


def test_cli_markdown_flag(tmp_path, capsys):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"question": "q", "retrieved_ids": ["a"], "relevant_ids": ["a"]}) + "\n")
    assert main(["run", str(path), "--no-judge", "--markdown"]) == 0
    assert "| `mrr` | 1.000 |" in capsys.readouterr().out
