from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


SYSTEM_PROMPT = (
    "你是一个中文数学推理助手。请用清楚的步骤解题，最后单独给出一行："
    "最终答案：<答案>。"
)


QUESTION_KEYS = ("question", "query", "problem", "input", "instruction", "Question")
ANSWER_KEYS = ("answer", "response", "output", "solution", "target", "Answer")


def find_field(example: dict, candidates: tuple[str, ...]) -> str | None:
    for key in candidates:
        if key in example and example[key] is not None:
            return key
    lowered = {key.lower(): key for key in example}
    for key in candidates:
        if key.lower() in lowered and example[lowered[key.lower()]] is not None:
            return lowered[key.lower()]
    return None


def build_user_prompt(question: str) -> str:
    return f"题目：{question.strip()}\n请给出分步推理，并在最后用“最终答案：”给出答案。"


def strip_boxed(text: str) -> str:
    text = text.strip()
    boxed = re.search(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return boxed.group(1).strip()
    return text


def normalize_number_text(text: str) -> str:
    text = strip_boxed(str(text))
    text = text.replace(",", "").replace("，", "").replace("元", "").strip()
    text = re.sub(r"^[=:：\s]+", "", text)
    text = re.sub(r"\s+$", "", text)
    try:
        value = Decimal(text)
        if value == value.to_integral():
            return str(int(value))
        return format(value.normalize(), "f").rstrip("0").rstrip(".")
    except (InvalidOperation, ValueError):
        return text


def extract_final_answer(text: str) -> str:
    text = str(text).strip()
    patterns = [
        r"####\s*([^\n\r]+)",
        r"最终答案\s*[:：]\s*([^\n\r。；;]+)",
        r"答案\s*(?:是|为)?\s*[:：]?\s*([^\n\r。；;]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return normalize_number_text(match.group(1))

    numbers = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if numbers:
        return normalize_number_text(numbers[-1])
    return normalize_number_text(text.splitlines()[-1] if text else "")


def ensure_final_answer(solution: str) -> str:
    solution = str(solution).strip()
    final = extract_final_answer(solution)
    if not final:
        return solution
    if re.search(r"最终答案\s*[:：]", solution):
        return solution
    return f"{solution}\n最终答案：{final}"


def build_sft_messages(question: str, answer: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question)},
        {"role": "assistant", "content": ensure_final_answer(answer)},
    ]


def build_chosen(answer: str) -> str:
    return ensure_final_answer(answer)


def build_rejected(answer: str, variant: int = 0) -> str:
    final = extract_final_answer(answer)
    if variant % 3 == 0:
        return f"答案是{final}。"
    if variant % 3 == 1:
        return f"可以直接算出来，结果为 {final}"
    return f"我觉得答案大概是 {final}，过程略。"


def answers_match(prediction: str, reference: str) -> bool:
    return normalize_number_text(extract_final_answer(prediction)) == normalize_number_text(extract_final_answer(reference))

