import math

from rag_eval import Example, answer_correctness, evaluate


class GradingJudge:
    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        if "Reference answer:" in prompt:
            return '{"score": 3, "reason": "misses the year"}'
        if "<answer>" in prompt:
            return '{"claims": []}'
        return '{"score": 5}'


def test_answer_correctness_scale_and_failure():
    assert answer_correctness(GradingJudge(), "q", "a", "ref") == 0.5

    class Broken:
        def complete(self, *args, **kwargs):
            return '{"score": 9}'

    assert math.isnan(answer_correctness(Broken(), "q", "a", "ref"))


def test_correctness_only_scored_with_reference():
    with_ref = Example(question="When?", answer="In Paris.", reference="Completed in 1889 in Paris.")
    without = Example(question="Where?", answer="In Paris.")
    rows = evaluate([with_ref, without], GradingJudge()).rows
    assert rows[0]["answer_correctness"] == 0.5
    assert "answer_correctness" not in rows[1]
