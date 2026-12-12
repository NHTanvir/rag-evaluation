import threading

from rag_eval import Example, evaluate


class ThreadRecordingJudge:
    def __init__(self):
        self.threads = set()
        self.lock = threading.Lock()

    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        with self.lock:
            self.threads.add(threading.get_ident())
        return '{"score": 5}' if "Question:" in prompt else '{"claims": []}'


def test_parallel_results_match_sequential_order():
    examples = [
        Example(question=f"q{i}", answer="a", retrieved_ids=[f"d{i}"], relevant_ids=["d0"]) for i in range(8)
    ]
    sequential = evaluate(examples, ThreadRecordingJudge(), workers=1).rows
    judge = ThreadRecordingJudge()
    parallel = evaluate(examples, judge, workers=4).rows
    assert parallel == sequential
    assert parallel[0]["mrr"] == 1.0 and parallel[1]["mrr"] == 0.0
