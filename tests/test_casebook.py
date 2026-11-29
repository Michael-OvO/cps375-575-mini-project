import json

from pipeline import casebook as cb

DEV = {
    ("math", "mt-1"): {"id": "mt-1", "problem": "1+1?", "target": "2", "level": "1", "subject": "Algebra"},
    ("math", "mt-2"): {"id": "mt-2", "problem": "2+2?", "target": "4", "level": "2", "subject": "Algebra"},
    ("if", "ifdev-1"): {"id": "ifdev-1", "prompt": "Say hi. Do not use commas.", "kind": "seen",
                        "constraints": [{"id": "punctuation:no_comma", "kwargs": {}}]},
}


def test_flip_labels():
    assert cb.flip(False, True) == "broken" and cb.flip(True, False) == "fixed"
    assert cb.flip(False, False) == "still_failing" and cb.flip(False, None) == "new_fail"


def test_build_keeps_failures_and_fixes_with_categories():
    run = {("math", "mt-1"): {"correct": False, "output": "Work.\nANSWER: 3"},
           ("math", "mt-2"): {"correct": True, "output": "ANSWER: 4"},
           ("if", "ifdev-1"): {"correct": False, "output": "hi, there"},
           ("math", "mt-vault"): {"correct": False, "output": "x"}}  # not in the dev index: left out
    base = {("math", "mt-1"): {"correct": True, "output": "ANSWER: 2"},
            ("math", "mt-2"): {"correct": False, "output": "ANSWER: 5"}}
    cases = cb.build(run, base, DEV)
    by = {c["id"]: c for c in cases}
    assert set(by) == {"mt-1", "mt-2", "ifdev-1"}
    assert by["mt-1"]["flip"] == "broken" and by["mt-1"]["category"] == "wrong_answer"
    assert "'3'" in by["mt-1"]["detail"] and by["mt-1"]["baseline_output"] == "ANSWER: 2"
    assert by["mt-2"]["flip"] == "fixed" and by["mt-2"]["category"] == "pass"
    assert by["ifdev-1"]["category"] == "failed:punctuation:no_comma" and by["ifdev-1"]["flip"] == "new_fail"
    assert [c["flip"] for c in cases][0] == "broken"  # broken cases come first


def test_cut_off_needs_token_count():
    out = " ".join(f"step{i}" for i in range(50))  # no repeated chunk, so no loop
    assert cb.classify("math", DEV[("math", "mt-1")], out, lambda s: 4096)["category"] == "cut_off"
    assert cb.classify("math", DEV[("math", "mt-1")], out, None)["category"] == "no_answer_line"


def test_load_dev_excludes_vault_by_default(tmp_path, monkeypatch):
    for name in ("math_dev.jsonl", "code_dev.jsonl", "if_dev.jsonl", "if_dev_new.jsonl"):
        (tmp_path / name).write_text("")
    rows = [{"id": "mt-a", "vault": False}, {"id": "mt-b", "vault": True}]
    (tmp_path / "math_dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(cb, "DATA", tmp_path)
    dev, n_vault = cb.load_dev(vault=False)
    assert set(dev) == {("math", "mt-a")} and n_vault == 1
    assert set(cb.load_dev(vault=True)[0]) == {("math", "mt-a"), ("math", "mt-b")}


def test_load_rows_reads_all_formats(tmp_path):
    (tmp_path / "e.json").write_text(json.dumps({"items": [{"task": "math", "id": "a", "correct": 1, "output": "o"}]}))
    (tmp_path / "i.jsonl").write_text(json.dumps({"task": "if", "id": "b", "correct": False, "output": "o"}) + "\n")
    (tmp_path / "errors").mkdir()
    (tmp_path / "errors" / "code.jsonl").write_text(json.dumps({"id": "c", "correct": True, "output": "o"}) + "\n")
    assert cb.load_rows(tmp_path / "e.json") == {("math", "a"): {"correct": True, "output": "o"}}
    assert ("if", "b") in cb.load_rows(tmp_path / "i.jsonl")
    assert ("code", "c") in cb.load_rows(tmp_path / "errors")


def test_html_cannot_be_broken_by_model_output(tmp_path):
    case = {"task": "math", "id": "x", "flip": "broken", "category": "wrong_answer", "detail": "", "kind": "",
            "level": "", "prompt": "p", "reference": "r", "output": "</script><script>alert(1)</script>",
            "baseline_output": None}
    cb.write_html([case], ["summary"], "t", tmp_path / "i.html")
    page = (tmp_path / "i.html").read_text()
    assert "</script><script>alert(1)" not in page and page.count("</script>") == 1


def test_summary_reports_paired_delta_against_baseline():
    run = {("math", "mt-1"): {"correct": False, "output": "ANSWER: 3"}, ("math", "mt-2"): {"correct": True, "output": "ANSWER: 4"}}
    base = {("math", "mt-1"): {"correct": True, "output": "ANSWER: 2"}, ("math", "mt-2"): {"correct": True, "output": "ANSWER: 4"}}
    line = cb.summary(cb.build(run, base, DEV), run, DEV, base)[0]
    assert line.startswith("math: 1/2 failed; broken 1") and "paired delta -50.0" in line and "(n 2," in line


def test_baseline_category_is_recorded():
    run = {("math", "mt-1"): {"correct": False, "output": "ANSWER: 3"}}
    base = {("math", "mt-1"): {"correct": False, "output": "ANSWER: 5"}}
    c = cb.build(run, base, DEV)[0]
    assert c["flip"] == "still_failing" and c["baseline_category"] == "wrong_answer" and "'5'" in c["baseline_detail"]


def test_history_and_stability():
    h = [{("math", "mt-1"): {"correct": False}}, {}, {("math", "mt-1"): {"correct": True}}]
    assert cb.history_of(("math", "mt-1"), h) == "0.1" and cb.stability("0.1") == "flipping"
    assert cb.stability("000") == "never_right" and cb.history_of(("math", "mt-1"), None) is None


def test_if_case_lists_failed_constraints():
    why = cb.classify("if", DEV[("if", "ifdev-1")], "hi, there", None)
    assert why["failed_constraints"] == ["punctuation:no_comma"] and why["category"] == "failed:punctuation:no_comma"


def test_missing_import_is_not_a_wrong_function_name():
    from pipeline.error_analysis import code_category
    out = "```python\ndef f(x):\n    return math.sqrt(x)\n```"
    assert code_category(out, ["assert f(4) == 2"], [])["category"] == "missing_name"
    out = "```python\ndef g(x):\n    return 2\n```"
    assert code_category(out, ["assert f(4) == 2"], [])["category"] == "wrong_function_name"
