import json

import pytest


class FakeJudge:
    """Marks claims containing 'Mars' unsupported and rates every answer 5/5."""

    def __init__(self):
        self.calls = 0

    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        self.calls += 1
        if "<answer>" in prompt:
            answer = prompt.split("<answer>")[1].split("</answer>")[0]
            claims = [{"claim": s.strip(), "supported": "Mars" not in s} for s in answer.split(".") if s.strip()]
            return json.dumps({"claims": claims})
        return '{"score": 5, "reason": "direct"}'


@pytest.fixture
def judge():
    return FakeJudge()
