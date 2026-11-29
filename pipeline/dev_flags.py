"""Dev items whose verdict says nothing about the model: IF prompts that are impossible by construction, and known
grader format mismatches. Metrics are reported with and without them; past choices are never redone on the new
numbers (they were made on the full set, and the difference is a near-constant offset)."""

from pipeline.constraints.feasibility import impossible

# Math items the grader scores wrong for a right answer (found by reading, 2026-11-29 analysis).
MATH_GRADER = {
    "mt-3122": "multiple-choice target is the option text, so the right option letter is scored wrong",
}


def flag(task: str, item: dict) -> str | None:
    """Why this dev item should be left out of the feasible-only metric, or None."""
    if task == "if":
        why = impossible(item["constraints"])
        return "impossible: " + "; ".join(why) if why else None
    if task == "math":
        return MATH_GRADER.get(item["id"])
    return None
