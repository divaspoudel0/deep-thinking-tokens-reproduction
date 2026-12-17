from __future__ import annotations


def extract_boxed(text: str) -> str | None:
    marker = "\\boxed"
    start = text.rfind(marker)
    if start < 0:
        return None
    cursor = start + len(marker)
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor >= len(text) or text[cursor] != "{":
        return None
    depth = 0
    for position in range(cursor, len(text)):
        character = text[position]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[cursor + 1 : position].strip()
    return None


def normalize_answer(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().replace("$", "").replace(",", "").replace(" ", "")
    normalized = normalized.replace("\\text{", "").replace("\\dfrac", "\\frac")
    if normalized.endswith("}"):
        normalized = normalized[:-1]
    if normalized.endswith("."):
        normalized = normalized[:-1]
    if not normalized:
        return None
    try:
        numeric = float(normalized)
    except ValueError:
        return normalized
    if numeric.is_integer():
        return str(int(numeric))
    return normalized


def answers_match(extracted: str | None, gold: str) -> bool:
    extracted_normalized = normalize_answer(extracted)
    gold_normalized = normalize_answer(gold)
    if extracted_normalized is None or gold_normalized is None:
        return False
    if extracted_normalized == gold_normalized:
        return True
    try:
        return abs(float(extracted_normalized) - float(gold_normalized)) < 1e-9
    except ValueError:
        return False
