import json

from pipeline import casebook as cb
from pipeline.rl import reach


def test_failing_skips_passes_flagged_and_non_dev(tmp_path):
    rows = [{"task": "math", "id": "a", "category": "wrong_answer"}, {"task": "math", "id": "b", "category": "pass"},
            {"task": "if", "id": "c", "category": "flagged_item"}, {"task": "math", "id": "z", "category": "cut_off"}]
    (tmp_path / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    dev = {("math", "a"): {"id": "a"}, ("math", "b"): {"id": "b"}, ("if", "c"): {"id": "c"}}
    assert reach.failing(tmp_path / "cases.jsonl", dev) == [("math", {"id": "a"})]


def test_estimate_and_casebook_reach():
    assert 0 < reach.estimate_usd({"math": 10, "code": 0, "if": 0}) < reach.estimate_usd({"math": 20, "code": 0, "if": 0})
    cases = [{"task": "math", "id": "a", "category": "wrong_answer", "flip": "still_failing"}]
    cb.add_reach(cases, [{"task": "math", "id": "a", "k": 8, "correct": 3}])
    assert cases[0]["reach"] == {"k": 8, "correct": 3}
    line = cb.summary(cases, {("math", "a"): {"correct": False}}, {("math", "a"): {}})[1]
    assert "solved by at least one 1" in line and "never 0" in line
