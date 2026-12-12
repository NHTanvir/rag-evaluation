# rag-evaluation — RAG Evaluation in Python (retrieval metrics + Claude LLM-as-a-judge)

[![CI](https://github.com/NHTanvir/rag-evaluation/actions/workflows/ci.yml/badge.svg)](https://github.com/NHTanvir/rag-evaluation/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**rag-evaluation** is a small Python toolkit for evaluating retrieval-augmented generation (RAG) systems: it scores the **retriever** with standard IR metrics (hit rate, recall, precision, MRR, nDCG@k) and the **generator** with Claude as an LLM judge (faithfulness to the retrieved context — i.e. hallucination detection — and answer relevance). Feed it a JSONL file, get a report you can track in CI.

## What is RAG evaluation?

A RAG pipeline can fail in two places: the retriever misses the right passages, or the model writes something the passages don't support. Good evaluation measures both separately, so you know whether to fix chunking/search or prompting/model choice. Retrieval metrics need labelled relevant ids; answer metrics use an LLM judge, an approach validated in [Zheng et al. (2023), "Judging LLM-as-a-Judge"](https://arxiv.org/abs/2306.05685).

## How does it work?

1. **Load** a JSONL dataset: `question`, plus any of `answer`, `contexts`, `retrieved_ids`, `relevant_ids`, `reference`.
2. **Retrieval metrics** are computed locally whenever `relevant_ids` are present.
3. **Faithfulness**: Claude splits the answer into claims and checks each against the contexts; score = supported claims / all claims, and unsupported claims are listed.
4. **Answer relevance**: Claude rates 1–5 how directly the answer addresses the question (mapped to 0–1).
5. **Aggregate** means across examples (judge failures are skipped, not counted as zero).

```mermaid
flowchart LR
    J[JSONL dataset] --> R[Retrieval metrics<br/>hit rate, recall, MRR, nDCG]
    J --> F[Claude judge:<br/>faithfulness]
    J --> A[Claude judge:<br/>answer relevance]
    R --> S[Report]
    F --> S
    A --> S
```

## Quickstart

```bash
pip install git+https://github.com/NHTanvir/rag-evaluation
export ANTHROPIC_API_KEY=sk-ant-...

rag-eval run examples/dataset.jsonl            # retrieval + judge metrics
rag-eval run examples/dataset.jsonl --no-judge # retrieval metrics only, no API calls
```

```text
metric            mean
----------------  -----
answer_relevance  0.875
faithfulness      0.750
hit_rate@5        1.000
mrr               0.750
ndcg@5            0.815
precision@5       0.200
recall@5          1.000

2 examples
```

```python
from rag_eval import Example, evaluate

report = evaluate([
    Example(
        question="Where is the Eiffel Tower?",
        answer="It is in Paris.",
        contexts=["The Eiffel Tower is a landmark in Paris, France."],
        retrieved_ids=["d2", "d1"],
        relevant_ids=["d1"],
    )
])
print(report.summary)   # {'answer_relevance': 1.0, 'faithfulness': 1.0, 'mrr': 0.5, ...}
```

### Markdown reports for CI

`rag-eval run data.jsonl --markdown` prints the summary as a GitHub-flavoured table — append it to `$GITHUB_STEP_SUMMARY` or post it as a PR comment to review RAG quality alongside code changes.

## Metrics

| Metric | Measures | Needs |
|---|---|---|
| `hit_rate@k` | any relevant passage in the top k | `retrieved_ids`, `relevant_ids` |
| `recall@k` | share of relevant passages found in the top k | same |
| `precision@k` | share of the top k that is relevant | same |
| `mrr` | 1 / rank of the first relevant passage | same |
| `ndcg@k` | ranking quality, rewarding relevant passages near the top | same |
| `faithfulness` | share of answer claims supported by the contexts (hallucination check) | `answer`, `contexts` |
| `answer_relevance` | how directly the answer addresses the question | `answer` |

## How is it different from Ragas or DeepEval?

| | [Ragas](https://github.com/explodinggradients/ragas) / [DeepEval](https://github.com/confident-ai/deepeval) | rag-evaluation |
|---|---|---|
| Scope | large frameworks, many metrics and integrations | the core retrieval + judge metrics only |
| Code size | thousands of lines | a few hundred, easy to audit |
| Judge | configurable LLMs | Claude via the Anthropic SDK |
| Dependencies | many | `anthropic` |

## FAQ

**How do I evaluate a RAG pipeline?** Log, for a set of questions, the retrieved ids, the retrieved texts and the final answer; label which ids are relevant; then run `rag-eval run data.jsonl` to get retriever and answer scores.

**What is faithfulness in RAG?** Whether every claim in the answer is supported by the retrieved context. Low faithfulness means the model is hallucinating beyond its sources.

**What is a good MRR or nDCG?** It depends on the corpus, but track it over time: changes to chunking, embeddings or reranking should move these numbers before they move answer quality.

**Can I run it without an API key?** Yes — `--no-judge` computes retrieval metrics only.

**Which model is the judge?** `claude-opus-5-5` by default; override with `--model` or `RAG_EVAL_MODEL`.

## Limitations

- Binary relevance labels only (no graded relevance).
- LLM judges are not perfect; spot-check unsupported claims before acting on them.
- Judge calls run sequentially.

## Contributing

Issues and pull requests are welcome. Run `pip install -e ".[dev]" && pytest` before opening a PR.

## License

MIT — see [LICENSE](LICENSE).

## Citation

Use GitHub's "Cite this repository" button (see [CITATION.cff](CITATION.cff)).
