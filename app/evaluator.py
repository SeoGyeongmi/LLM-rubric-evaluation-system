"""Rubric evaluation engine for lecture materials."""

import os
import re
from typing import Callable

from openai import OpenAI

CHUNK_PROMPT_WITH_ORIGINAL = """
You are an expert evaluator of AI-generated lecture materials.
Below is one chunk ({chunk_index}/{total_chunks}) of the lecture text, grouped by section rather than raw length.
Review this chunk carefully and record evidence-based observations for each criterion.
Do not assign final scores yet. Write brief notes about strengths, limitations, and uncertainty where appropriate.

Important rules:
- Target learner level for this evaluation: {learner_level}
- Judge B3 and related difficulty judgments against that learner level.
- Do not claim something is missing unless it is truly absent from the chunk-level evidence.
- If a concept appears but is underdeveloped, say "brief", "underexplained", or "not sufficiently emphasized" instead of "missing".
- Do not infer learning objectives that are not explicitly stated.
- If evidence is mixed or uncertain, say so.
- Write all observation notes in Korean.

## Stated or Detected Learning Objectives
{objective_hints}

## Evaluation Criteria
A1(내용 완결성), A2(학습 목표 정렬성),
B1(언어적 명료성), B2(논리적 흐름), B3(학습자 수준 적합성),
B4(중립성 및 편향 부재), B5(간결성),
C1(개념 예시화), C2(인지 수준 다양성), C3(스캐폴딩 구조),
C4(핵심 강조 및 요약), C5(학습자 사고 유발),
D1(문서 구조 완결성), D2(텍스트 가독성), D3(일관성),
D4(출처 및 신뢰성 표시), D5(접근성)

## Output Format
A1: (강점) xxx / (한계 또는 이슈) xxx
A2: (강점) xxx / (한계 또는 이슈) xxx
B1: (강점) xxx / (한계 또는 이슈) xxx
B2: (강점) xxx / (한계 또는 이슈) xxx
B3: (강점) xxx / (한계 또는 이슈) xxx
B4: (강점) xxx / (한계 또는 이슈) xxx
B5: (강점) xxx / (한계 또는 이슈) xxx
C1: (강점) xxx / (한계 또는 이슈) xxx
C2: (강점) xxx / (한계 또는 이슈) xxx
C3: (강점) xxx / (한계 또는 이슈) xxx
C4: (강점) xxx / (한계 또는 이슈) xxx
C5: (강점) xxx / (한계 또는 이슈) xxx
D1: (강점) xxx / (한계 또는 이슈) xxx
D2: (강점) xxx / (한계 또는 이슈) xxx
D3: (강점) xxx / (한계 또는 이슈) xxx
D4: (강점) xxx / (한계 또는 이슈) xxx
D5: (강점) xxx / (한계 또는 이슈) xxx

## Original Reference Material Summary
{original_text}

## Lecture Text Chunk ({chunk_index}/{total_chunks})
{chunk_text}
"""

CHUNK_PROMPT_STANDALONE = """
You are an expert evaluator of AI-generated lecture materials.
Below is one chunk ({chunk_index}/{total_chunks}) of the lecture text, grouped by section rather than raw length.
There is no original comparison source, so evaluate the lecture material on its own.
Do not assign final scores yet. Write brief notes about strengths, limitations, and uncertainty where appropriate.

Important rules:
- Target learner level for this evaluation: {learner_level}
- Judge B3 and related difficulty judgments against that learner level.
- Do not claim something is missing unless it is truly absent from the chunk-level evidence.
- If a concept appears but is underdeveloped, say "brief", "underexplained", or "not sufficiently emphasized" instead of "missing".
- Do not infer learning objectives that are not explicitly stated.
- If evidence is mixed or uncertain, say so.
- Write all observation notes in Korean.

## Stated or Detected Learning Objectives
{objective_hints}

## Evaluation Criteria
A1(내용 완결성), A2(학습 목표 정렬성),
B1(언어적 명료성), B2(논리적 흐름), B3(학습자 수준 적합성),
B4(중립성 및 편향 부재), B5(간결성),
C1(개념 예시화), C2(인지 수준 다양성), C3(스캐폴딩 구조),
C4(핵심 강조 및 요약), C5(학습자 사고 유발),
D1(문서 구조 완결성), D2(텍스트 가독성), D3(일관성),
D4(출처 및 신뢰성 표시), D5(접근성)

## Output Format
A1: (강점) xxx / (한계 또는 이슈) xxx
A2: (강점) xxx / (한계 또는 이슈) xxx
B1: (강점) xxx / (한계 또는 이슈) xxx
B2: (강점) xxx / (한계 또는 이슈) xxx
B3: (강점) xxx / (한계 또는 이슈) xxx
B4: (강점) xxx / (한계 또는 이슈) xxx
B5: (강점) xxx / (한계 또는 이슈) xxx
C1: (강점) xxx / (한계 또는 이슈) xxx
C2: (강점) xxx / (한계 또는 이슈) xxx
C3: (강점) xxx / (한계 또는 이슈) xxx
C4: (강점) xxx / (한계 또는 이슈) xxx
C5: (강점) xxx / (한계 또는 이슈) xxx
D1: (강점) xxx / (한계 또는 이슈) xxx
D2: (강점) xxx / (한계 또는 이슈) xxx
D3: (강점) xxx / (한계 또는 이슈) xxx
D4: (강점) xxx / (한계 또는 이슈) xxx
D5: (강점) xxx / (한계 또는 이슈) xxx

## Lecture Text Chunk ({chunk_index}/{total_chunks})
{chunk_text}
"""

FINAL_PROMPT = """
You are a senior education professor with 20 years of experience and an expert reviewer of AI-generated lecture materials.
Your job is to evaluate rigorously, but not mechanically. Be evidence-based, balanced, and precise.

You are given chunk-level observations across the whole lecture. Use them to assign final scores for all 17 criteria.

## Evaluation Conditions
- Learner level: {learner_level}
- Judge difficulty, scaffolding, examples, and accessibility against this learner level
- Factual accuracy, recency, and terminology appropriateness are out of scope
- Visual assets cannot be verified from text alone, so D2 should be judged only from textual structure
- Write all final reasons in Korean
- Keep the output field labels exactly as "Score" and "Reason"

## Scoring Scale
- 5: exceptionally strong, with no meaningful improvement needed
- 4: clearly strong, with only limited improvement needed
- 3: adequate overall, but with noticeable room for improvement
- 2: substantial revision needed in multiple places
- 1: seriously inadequate for effective use

## Evaluation Rules
- Be critical when evidence supports criticism, but do not invent flaws just to appear rigorous.
- If a concept is present but thin, say it is underdeveloped or insufficiently emphasized, not absent.
- Only say something is missing when the evidence strongly supports that conclusion.
- Do not infer unstated learning objectives.
- If evidence is mixed, reflect that nuance in the score and explanation.
- 5 should remain rare.
- 4 is allowed when the criterion is genuinely strong even if there are minor caveats.
{original_compare_rule}

## Stated or Detected Learning Objectives
{objective_hints}

## Criteria and Weights
A. 내용 품질 (30%)
- A1. 내용 완결성 (15%): 핵심 내용이 빠짐없이 포함되어 있는가?
- A2. 학습 목표 정렬성 (15%): 내용이 명시된 학습 목표와 일치하는가?

B. 표현 품질 (25%)
- B1. 언어적 명료성 (5%): 문장이 명확하고 모호함 없이 의미를 전달하는가?
- B2. 논리적 흐름 (5%): 내용이 논리적 순서로 배열되어 있는가?
- B3. 학습자 수준 적합성 (5%): {learner_level_b3}
- B4. 중립성 및 편향 부재 (5%): 특정 관점에 편향되지 않고 균형 잡힌 정보를 제공하는가?
- B5. 간결성 (5%): 불필요한 반복 없이 핵심을 효율적으로 전달하는가?

C. 학습 설계 품질 (30%)
- C1. 개념 예시화 (6%): 추상적 개념을 구체적 예시, 비유, 사례로 설명하는가?
- C2. 인지 수준 다양성 (6%): 단순 암기를 넘어 이해·적용·분석 수준의 내용이 포함되어 있는가?
- C3. 스캐폴딩 구조 (6%): 기초에서 심화로 단계적으로 이어지는 학습 발판이 설계되어 있는가?
- C4. 핵심 강조 및 요약 (6%): 핵심 개념이 명확히 강조되고 요약이 제공되는가?
- C5. 학습자 사고 유발 (6%): 능동적 사고를 유도하는 질문, 과제, 성찰 요소가 포함되는가?

D. 형식 및 구조 품질 (15%)
- D1. 문서 구조 완결성 (3%): 제목, 학습목표, 본문, 소제목, 마무리 구조가 갖춰져 있는가?
- D2. 텍스트 가독성 (3%): 단락 구분, 글머리 기호 등 텍스트 구조가 읽기 편한가?
- D3. 일관성 (3%): 용어 사용, 표기 방식, 형식이 전체적으로 일관되는가?
- D4. 출처 및 신뢰성 표시 (3%): 인용한 정보나 외부 자료에 출처가 명시되어 있는가?
- D5. 접근성 (3%): 전문 용어에 대한 설명이 제공되고 다양한 배경의 학습자를 배려하는가?

## Output Format
Follow this format exactly.
Write the Reason text in Korean.
Use specific evidence. If there is no major flaw, say so explicitly instead of fabricating one.

A1 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
A2 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
B1 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
B2 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
B3 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
B4 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
B5 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
C1 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
C2 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
C3 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
C4 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
C5 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
D1 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
D2 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
D3 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
D4 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)
D5 | Score: X | Reason: (한국어로 2~3문장; 구체적 근거, 실제 한계가 있으면 포함)

## Chunk Observations
{combined_evaluations}
"""

WEIGHTS = {
    "A1": 0.15, "A2": 0.15,
    "B1": 0.05, "B2": 0.05, "B3": 0.05, "B4": 0.05, "B5": 0.05,
    "C1": 0.06, "C2": 0.06, "C3": 0.06, "C4": 0.06, "C5": 0.06,
    "D1": 0.03, "D2": 0.03, "D3": 0.03, "D4": 0.03, "D5": 0.03,
}

ITEM_NAMES = {
    "A1": "내용 완결성", "A2": "학습 목표 정렬성",
    "B1": "언어적 명료성", "B2": "논리적 흐름",
    "B3": "학습자 수준 적합성", "B4": "중립성 및 편향 부재",
    "B5": "간결성", "C1": "개념 예시화",
    "C2": "인지 수준 다양성", "C3": "스캐폴딩 구조",
    "C4": "핵심 강조 및 요약", "C5": "학습자 사고 유발",
    "D1": "문서 구조 완결성", "D2": "텍스트 가독성",
    "D3": "일관성", "D4": "출처 및 신뢰성 표시",
    "D5": "접근성",
}

CATEGORY_TINTS = {
    "A": "sage",
    "B": "salmon",
    "C": "peach",
    "D": "sky",
}

ProgressCallback = Callable[[str, int, str], None]


def get_client() -> OpenAI:
    api_key = os.environ.get("QWEN_API_KEY", "")
    if not api_key:
        raise RuntimeError("QWEN_API_KEY is not configured.")
    return OpenAI(
        base_url=os.environ.get("QWEN_BASE_URL", "https://qwen.dasomx.com/v1"),
        api_key=api_key,
    )


def split_text_into_chunks(text: str, num_chunks: int = 6, target_chars: int = 9000) -> list[str]:
    if not text.strip():
        return [""]

    normalized = text.replace("\r\n", "\n")
    blocks = re.split(r"\n\s*\n", normalized)
    sections: list[str] = []
    current_section: list[str] = []

    heading_pattern = re.compile(
        r"^(#{1,6}\s+|title:\s*|chapter:\s*|lesson\s+\d|##\s|###\s|Chapter\s+\d)",
        re.IGNORECASE,
    )

    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if heading_pattern.match(block) and current_section:
            sections.append("\n\n".join(current_section))
            current_section = [block]
        else:
            current_section.append(block)
    if current_section:
        sections.append("\n\n".join(current_section))

    chunks: list[str] = []
    current_chunk = ""
    for section in sections:
        if not current_chunk:
            current_chunk = section
            continue
        if len(current_chunk) + len(section) + 2 <= target_chars:
            current_chunk += "\n\n" + section
        else:
            chunks.append(current_chunk)
            current_chunk = section
    if current_chunk:
        chunks.append(current_chunk)

    if len(chunks) > num_chunks:
        merged: list[str] = []
        group_size = max(1, len(chunks) // num_chunks)
        buffer: list[str] = []
        for chunk in chunks:
            buffer.append(chunk)
            if len(buffer) >= group_size and len(merged) < num_chunks - 1:
                merged.append("\n\n".join(buffer))
                buffer = []
        if buffer:
            merged.append("\n\n".join(buffer))
        chunks = merged

    return chunks


def summarize_original(original_text: str, max_chars: int = 6000) -> str:
    text = original_text.strip()
    if len(text) <= max_chars:
        return text
    third = max_chars // 3
    middle_start = max(0, len(text) // 2 - third // 2)
    middle_end = min(len(text), middle_start + third)
    return (
        "\n\n[Beginning]\n" + text[:third]
        + "\n\n[Middle]\n" + text[middle_start:middle_end]
        + "\n\n[End]\n" + text[-third:]
    )


def extract_objective_hints(text: str, limit: int = 4000) -> str:
    lines = []
    patterns = [
        r"학습목표",
        r"learning objective",
        r"objective",
        r"학습자는",
        r"will be able to",
        r"can explain",
        r"can describe",
        r"can analyze",
    ]
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(re.search(p, stripped, re.IGNORECASE) for p in patterns):
            lines.append(stripped)
    if not lines:
        return "No explicit learning objectives were detected. Do not infer objectives beyond the text."
    joined = "\n".join(lines[:40])
    return joined[:limit]


ORIGINAL_COMPARE_RULE = "- Compare against the original reference only when the evidence clearly supports the comparison"
STANDALONE_NOTE = "- Since there is no original reference, evaluate only the lecture material's internal completeness, consistency, and learning design"

# key → (영문 프롬프트용 설명, B3 기준 문구, UI 표시명)
LEARNER_LEVELS = {
    "beginner": (
        "beginner / introductory learners (high school or early undergraduate)",
        "초급·입문 학습자(고등학생·학부 초년) 수준에 맞게 조절되어 있는가?",
        "초급 (고등·입문)",
    ),
    "intermediate": (
        "intermediate undergraduate students",
        "학부 중급 수준에 맞게 조절되어 있는가?",
        "중급 (학부 중급)",
    ),
    "advanced": (
        "advanced undergraduate or early graduate students",
        "학부 심화·대학원 입문 수준에 맞게 조절되어 있는가?",
        "고급 (학부 심화·대학원 입문)",
    ),
}
DEFAULT_LEARNER_LEVEL = "intermediate"


def resolve_learner_level(key: str | None) -> tuple[str, str, str, str]:
    """Return (key, prompt_label, b3_text, display_label)."""
    resolved = key if key in LEARNER_LEVELS else DEFAULT_LEARNER_LEVEL
    prompt_label, b3_text, display_label = LEARNER_LEVELS[resolved]
    return resolved, prompt_label, b3_text, display_label


def build_final_prompt(
    combined_evaluations: str,
    has_original: bool,
    objective_hints: str,
    *,
    learner_level: str,
    learner_level_b3: str,
) -> str:
    rule = ORIGINAL_COMPARE_RULE if has_original else STANDALONE_NOTE
    return FINAL_PROMPT.format(
        combined_evaluations=combined_evaluations,
        original_compare_rule=rule,
        objective_hints=objective_hints,
        learner_level=learner_level,
        learner_level_b3=learner_level_b3,
    )


def parse_response(response_text: str) -> dict:
    results = {}
    pattern = r"([A-D]\d)\s*\|\s*Score:\s*(\d)\s*\|\s*Reason:\s*(.+)"
    for match in re.finditer(pattern, response_text):
        code = match.group(1)
        score = int(match.group(2))
        reason = match.group(3).strip()
        results[code] = {"score": score, "reason": reason}
    return results


def calculate_total_score(parsed: dict) -> float:
    total = 0.0
    for code, weight in WEIGHTS.items():
        if code in parsed:
            total += parsed[code]["score"] * weight
    return round(total, 2)


def get_grade(score: float) -> str:
    if score >= 4.5:
        return "A (우수) - 즉시 사용 가능"
    if score >= 3.5:
        return "B (양호) - 소폭 수정 권장"
    if score >= 2.5:
        return "C (보통) - 주요 항목 수정 필요"
    if score >= 1.5:
        return "D (미흡) - 전반적 재작성 권고"
    return "F (부적합) - 전면 재생성 권고"


def build_result_rows(parsed: dict, total_score: float, grade: str, lecture_name: str) -> list[dict]:
    rows = []
    for code, weight in WEIGHTS.items():
        score = parsed.get(code, {}).get("score", None)
        reason = parsed.get(code, {}).get("reason", "파싱 실패")
        weighted = round(score * weight, 4) if isinstance(score, int) else None
        rows.append({
            "code": code,
            "name": ITEM_NAMES[code],
            "weight": weight,
            "weight_pct": f"{int(weight * 100)}%",
            "score": score,
            "weighted_score": weighted,
            "reason": reason,
            "category": code[0],
            "tint": CATEGORY_TINTS[code[0]],
        })
    return rows


def evaluate_lecture(
    lecture_text: str,
    original_text: str,
    *,
    num_chunks: int = 6,
    learner_level: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict:
    """Evaluate lecture materials and return structured results."""

    def progress(step: str, pct: int, message: str) -> None:
        if on_progress:
            on_progress(step, pct, message)

    level_key, level_prompt, level_b3, level_display = resolve_learner_level(learner_level)

    client = get_client()
    model = os.environ.get("QWEN_MODEL", "Qwen3.6-35B-A3B")

    progress("extract", 10, "Preparing text analysis...")
    chunks = split_text_into_chunks(lecture_text, num_chunks=num_chunks)
    has_original = bool(original_text.strip())
    original_summary = summarize_original(original_text) if has_original else ""
    objective_hints = extract_objective_hints(lecture_text)
    partial_evaluations: list[str] = []

    for i, chunk in enumerate(chunks):
        pct = 15 + int((i / len(chunks)) * 55)
        progress("chunk", pct, f"Evaluating chunk {i + 1}/{len(chunks)}...")

        if has_original:
            prompt = CHUNK_PROMPT_WITH_ORIGINAL.format(
                chunk_index=i + 1,
                total_chunks=len(chunks),
                original_text=original_summary,
                objective_hints=objective_hints,
                chunk_text=chunk,
                learner_level=level_prompt,
            )
        else:
            prompt = CHUNK_PROMPT_STANDALONE.format(
                chunk_index=i + 1,
                total_chunks=len(chunks),
                objective_hints=objective_hints,
                chunk_text=chunk,
                learner_level=level_prompt,
            )
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.2,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        partial_evaluations.append(response.choices[0].message.content or "")

    progress("final", 75, "Generating final evaluation...")

    combined = "\n\n".join(
        f"=== Chunk {i + 1} Observation ===\n{ev}"
        for i, ev in enumerate(partial_evaluations)
    )
    final_prompt = build_final_prompt(
        combined,
        has_original,
        objective_hints,
        learner_level=level_prompt,
        learner_level_b3=level_b3,
    )

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": final_prompt}],
        max_tokens=4096,
        temperature=0.2,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    raw_response = response.choices[0].message.content or ""

    progress("parse", 95, "Structuring results...")
    parsed = parse_response(raw_response)
    total_score = calculate_total_score(parsed)
    grade = get_grade(total_score)

    progress("done", 100, "Evaluation complete")

    return {
        "parsed": parsed,
        "total_score": total_score,
        "grade": grade,
        "raw_response": raw_response,
        "chunk_count": len(chunks),
        "has_original": has_original,
        "learner_level": level_key,
        "learner_level_label": level_display,
    }
