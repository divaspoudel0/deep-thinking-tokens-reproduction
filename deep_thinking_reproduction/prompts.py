from __future__ import annotations

MATH_PROMPT_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)


def build_math_prompt(problem_text: str) -> str:
    return problem_text.strip() + MATH_PROMPT_SUFFIX
