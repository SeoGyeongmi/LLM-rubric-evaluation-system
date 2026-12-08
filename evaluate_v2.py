import os
import re
import pandas as pd
import fitz  # pymupdf
from openai import OpenAI

# ============================================================
# 1. 클라이언트 설정
# ============================================================
client = OpenAI(
    base_url="https://qwen.dasomx.com/v1",
    api_key="qwen_c3R1ZGVudDAxOjIwMjYwNzE2VDAxMDgxMFo6YzhjOTExZjRjY2M5ZjEwNQ_J0H1ql_Tt1M840BZdw8Z6eAUxprKSyQNdCogT-RnjLQ",  # ← 실제 키로 교체
)

# ============================================================
# 2. PDF 텍스트 추출 함수
# ============================================================
def extract_text_from_pdfs(pdf_paths: list[str]) -> str:
    """여러 PDF 파일에서 텍스트를 추출해서 하나로 합칩니다."""
    full_text = ""
    for path in pdf_paths:
        doc = fitz.open(path)
        for page in doc:
            full_text += page.get_text()
        doc.close()
        print(f"✅ 텍스트 추출 완료: {os.path.basename(path)}")
    return full_text

# ============================================================
# 3. 텍스트 청크 분할 함수
# ============================================================
def split_text_into_chunks(text: str, num_chunks: int = 3) -> list[str]:
    """텍스트를 N개의 청크로 균등하게 분할합니다."""
    chunk_size = len(text) // num_chunks
    chunks = []
    for i in range(num_chunks):
        start = i * chunk_size
        end   = start + chunk_size if i < num_chunks - 1 else len(text)
        chunks.append(text[start:end])
    return chunks

# ============================================================
# 4. 청크별 부분 평가 프롬프트 및 함수
# ============================================================
CHUNK_PROMPT = """
당신은 AI 강의자료 품질 평가 전문가입니다.
아래는 전체 강의 텍스트의 일부({chunk_index}/{total_chunks})입니다.
이 부분에서 관찰되는 품질 특성을 아래 항목별로 메모해주세요.
최종 점수는 내지 않아도 됩니다. 각 항목에서 발견되는 강점과 문제점만 기록하세요.

## 평가 항목
A1(내용 완결성), A2(학습목표 정렬성),
B1(언어적 명료성), B2(논리적 흐름), B3(학습자 수준 적합성),
B4(중립성 및 편향 부재), B5(간결성),
C1(개념 예시화), C2(인지 수준 다양성), C3(스캐폴딩 구조),
C4(핵심 강조 및 요약), C5(학습자 사고 유발),
D1(문서 구조 완결성), D2(시각적 가독성), D3(일관성),
D4(출처 및 신뢰성 표시), D5(접근성)

## 출력 형식
A1: (강점) xxx / (문제점) xxx
A2: (강점) xxx / (문제점) xxx
B1: (강점) xxx / (문제점) xxx
B2: (강점) xxx / (문제점) xxx
B3: (강점) xxx / (문제점) xxx
B4: (강점) xxx / (문제점) xxx
B5: (강점) xxx / (문제점) xxx
C1: (강점) xxx / (문제점) xxx
C2: (강점) xxx / (문제점) xxx
C3: (강점) xxx / (문제점) xxx
C4: (강점) xxx / (문제점) xxx
C5: (강점) xxx / (문제점) xxx
D1: (강점) xxx / (문제점) xxx
D2: (강점) xxx / (문제점) xxx
D3: (강점) xxx / (문제점) xxx
D4: (강점) xxx / (문제점) xxx
D5: (강점) xxx / (문제점) xxx

## 원본 자료 (참고용)
{original_text}

## 강의 텍스트 ({chunk_index}/{total_chunks} 부분)
{chunk_text}
"""

def evaluate_chunk(chunk_text: str, original_text: str,
                   chunk_index: int, total_chunks: int) -> str:
    """청크 하나를 부분 평가합니다."""
    prompt = CHUNK_PROMPT.format(
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        original_text=original_text[:3000],
        chunk_text=chunk_text,
    )

    print(f"🔍 청크 {chunk_index}/{total_chunks} 평가 중...")

    response = client.chat.completions.create(
        model="Qwen3.6-35B-A3B",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2048,
        temperature=0.3,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return response.choices[0].message.content

# ============================================================
# 5. 종합 평가 프롬프트 및 함수
# ============================================================
FINAL_PROMPT = """
당신은 20년 경력의 교육학 교수로, AI가 생성한 강의자료를 엄격하게 심사하는 전문가입니다.
AI 생성 자료는 표면적으로 그럴듯해 보이지만 실제 학습 효과는 낮은 경우가 많다는 것을
잘 알고 있으며, 이를 날카롭게 찾아내는 것이 당신의 역할입니다.

아래는 전체 강의 텍스트를 3개 구간으로 나눠 관찰한 내용입니다.
이를 종합하여 17개 항목에 대해 최종 점수를 부여하세요.

## 평가 조건
- 학습자 수준: 학부 중급 (대학생)
- 사실 정확성·최신성·용어 적절성은 평가 범위에서 제외 (신뢰성 보장 환경 가정)
- 시각 자료는 텍스트로 확인 불가하므로 D2는 텍스트 구조만 기준으로 평가

## 채점 척도
- 5점: 개선점이 단 하나도 없을 때만
- 4점: 명확한 강점이 있고 사소한 개선점만 있을 때
- 3점: 기본은 갖췄지만 눈에 띄는 보완이 필요할 때
- 2점: 여러 부분에서 상당한 수정이 필요할 때
- 1점: 거의 전면 재작성이 필요할 때

## 평가 원칙 (반드시 준수)
- 5점은 개선점이 단 하나도 없을 때만 부여하세요
- 4점도 명확한 강점이 있을 때만 부여하고, 조금이라도 보완이 필요하면 3점입니다
- AI 생성 자료 특유의 문제점(과도한 반복, 피상적 설명, 형식적 구성)을 적극적으로 찾아내세요
- 원본 자료와 비교해서 빠진 핵심 내용이 있으면 반드시 감점하세요
- 각 항목 근거에 반드시 구체적인 문제점을 최소 1개 이상 포함하세요
- "잘 구성되어 있습니다", "적절합니다" 같은 칭찬만 있는 근거는 절대 금지입니다
- 겉으로는 그럴듯해 보여도 실제 학습 효과가 낮을 수 있는 부분을 찾아내세요

## 평가 항목 및 가중치
A. 내용 품질 (30%)
- A1. 내용 완결성 (15%): 핵심 내용이 빠짐없이 포함되어 있는가?
- A2. 학습 목표 정렬성 (15%): 내용이 명시된 학습 목표와 일치하는가?

B. 표현 품질 (25%)
- B1. 언어적 명료성 (5%): 문장이 명확하고 모호함 없이 의미를 전달하는가?
- B2. 논리적 흐름 (5%): 내용이 논리적 순서로 배열되어 있는가?
- B3. 대상 학습자 수준 적합성 (5%): 학부 중급 수준에 맞게 조절되어 있는가?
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
- D2. 시각적 가독성 (3%): 단락 구분, 글머리 기호 등 텍스트 구조가 읽기 편한가?
- D3. 일관성 (3%): 용어 사용, 표기 방식, 형식이 전체적으로 일관되는가?
- D4. 출처 및 신뢰성 표시 (3%): 인용한 정보나 외부 자료에 출처가 명시되어 있는가?
- D5. 접근성 (3%): 전문 용어에 대한 설명이 제공되고 다양한 배경의 학습자를 배려하는가?

## 출력 형식
반드시 아래 형식을 정확히 지켜서 출력하세요.

A1 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
A2 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
B1 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
B2 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
B3 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
B4 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
B5 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
C1 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
C2 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
C3 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
C4 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
C5 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
D1 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
D2 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
D3 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
D4 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)
D5 | 점수: X | 근거: (2~3문장으로 구체적 근거, 반드시 문제점 포함)

## 청크별 관찰 내용
{combined_evaluations}
"""

def evaluate_with_qwen(lecture_text: str, original_text: str) -> str:
    """청크별 부분 평가 후 종합 평가를 요청합니다."""

    # 1) 텍스트를 3개 청크로 분할
    chunks = split_text_into_chunks(lecture_text, num_chunks=6)
    print(f"\n📦 텍스트를 {len(chunks)}개 청크로 분할 완료")
    for i, chunk in enumerate(chunks):
        print(f"   청크 {i+1}: {len(chunk):,}자")

    # 2) 청크별 부분 평가
    partial_evaluations = []
    for i, chunk in enumerate(chunks):
        result = evaluate_chunk(chunk, original_text, i+1, len(chunks))
        partial_evaluations.append(result)
        print(f"✅ 청크 {i+1} 부분 평가 완료")

    # 3) 부분 평가 종합해서 최종 평가 요청
    combined = "\n\n".join([
        f"=== 청크 {i+1} 관찰 내용 ===\n{eval}"
        for i, eval in enumerate(partial_evaluations)
    ])

    final_prompt = FINAL_PROMPT.format(combined_evaluations=combined)

    print("\n🤖 종합 평가 중...")

    response = client.chat.completions.create(
        model="Qwen3.6-35B-A3B",
        messages=[{"role": "user", "content": final_prompt}],
        max_tokens=4096,
        temperature=0.3,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return response.choices[0].message.content

# ============================================================
# 6. 응답 파싱 함수
# ============================================================
WEIGHTS = {
    "A1": 0.15, "A2": 0.15,
    "B1": 0.05, "B2": 0.05, "B3": 0.05, "B4": 0.05, "B5": 0.05,
    "C1": 0.06, "C2": 0.06, "C3": 0.06, "C4": 0.06, "C5": 0.06,
    "D1": 0.03, "D2": 0.03, "D3": 0.03, "D4": 0.03, "D5": 0.03,
}

ITEM_NAMES = {
    "A1": "내용 완결성",           "A2": "학습 목표 정렬성",
    "B1": "언어적 명료성",         "B2": "논리적 흐름",
    "B3": "대상 학습자 수준 적합성","B4": "중립성 및 편향 부재",
    "B5": "간결성",                "C1": "개념 예시화",
    "C2": "인지 수준 다양성",      "C3": "스캐폴딩 구조",
    "C4": "핵심 강조 및 요약",     "C5": "학습자 사고 유발",
    "D1": "문서 구조 완결성",      "D2": "시각적 가독성",
    "D3": "일관성",                "D4": "출처 및 신뢰성 표시",
    "D5": "접근성",
}

def parse_response(response_text: str) -> dict:
    """Qwen 응답에서 항목별 점수와 근거를 파싱합니다."""
    results = {}
    pattern = r"([A-D]\d)\s*\|\s*점수:\s*(\d)\s*\|\s*근거:\s*(.+)"
    for match in re.finditer(pattern, response_text):
        code   = match.group(1)
        score  = int(match.group(2))
        reason = match.group(3).strip()
        results[code] = {"score": score, "reason": reason}
    return results

# ============================================================
# 7. 총점 계산 함수
# ============================================================
def calculate_total_score(parsed: dict) -> float:
    total = 0.0
    for code, weight in WEIGHTS.items():
        if code in parsed:
            total += parsed[code]["score"] * weight
    return round(total, 2)

def get_grade(score: float) -> str:
    if score >= 4.5:
        return "A (우수) - 즉시 사용 가능한 고품질 강의자료"
    elif score >= 3.5:
        return "B (양호) - 소폭 수정 후 사용 가능"
    elif score >= 2.5:
        return "C (보통) - 주요 항목 수정 필요"
    elif score >= 1.5:
        return "D (미흡) - 전반적 재작성 권고"
    else:
        return "F (부적합) - 사용 불가, 전면 재생성 필요"

# ============================================================
# 8. 결과 저장 함수
# ============================================================
def save_results(parsed: dict, total_score: float, grade: str,
                 lecture_name: str, output_path: str):
    rows = []
    for code, weight in WEIGHTS.items():
        score  = parsed.get(code, {}).get("score", "-")
        reason = parsed.get(code, {}).get("reason", "파싱 실패")
        weighted_score = round(score * weight, 4) if isinstance(score, int) else "-"
        rows.append({
            "강의명":     lecture_name,
            "항목 코드":  code,
            "항목명":     ITEM_NAMES[code],
            "가중치":     f"{int(weight * 100)}%",
            "점수 (1~5)": score,
            "가중 점수":  weighted_score,
            "평가 근거":  reason,
        })
    rows.append({
        "강의명":     lecture_name,
        "항목 코드":  "총점",
        "항목명":     grade,
        "가중치":     "100%",
        "점수 (1~5)": "",
        "가중 점수":  total_score,
        "평가 근거":  "",
    })
    df = pd.DataFrame(rows)
    df.to_excel(output_path, index=False)
    print(f"📊 결과 저장 완료: {output_path}")

# ============================================================
# 9. 메인 실행
# ============================================================
if __name__ == "__main__":

    # ↓↓↓ 평가할 PDF 파일 경로 목록을 여기에 입력하세요 ↓↓↓
    ORIGINAL_PDF = "pdfs/Transport_Layer_Part1.pdf"

    PDF_PATHS = [
        "pdfs/01. 전송 계층의 논리적 통신 이해.pdf",
        "pdfs/02. 다중화 및 역다중화의 기본 원리.pdf",
        "pdfs/03. UDP 기반 역다중화 실습.pdf",
        "pdfs/04. UDP의 비연결성 특성과 세그먼트 구조.pdf",
        "pdfs/05. UDP 체크섬 메커니즘.pdf",
    ]
    # ↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑

    LECTURE_NAME = "전송 계층 강의"
    OUTPUT_PATH  = "result_v2_Transport_Layer.xlsx"

    print("=" * 50)
    print(f"📂 강의명: {LECTURE_NAME}")
    print("=" * 50)

    # 1) 텍스트 추출
    original_text = extract_text_from_pdfs([ORIGINAL_PDF])
    lecture_text  = extract_text_from_pdfs(PDF_PATHS)
    print(f"\n📝 원본 텍스트 길이: {len(original_text):,}자")
    print(f"📝 강의 텍스트 길이: {len(lecture_text):,}자\n")

    # 2) 청크 분할 + 종합 평가
    raw_response = evaluate_with_qwen(lecture_text, original_text)

    print("\n📋 Qwen 최종 응답:\n")
    print(raw_response)

    # 3) 파싱 + 총점 계산
    parsed      = parse_response(raw_response)
    total_score = calculate_total_score(parsed)
    grade       = get_grade(total_score)

    print(f"\n🎯 총점: {total_score} / 5.0")
    print(f"📌 등급: {grade}")

    # 4) 엑셀 저장
    save_results(parsed, total_score, grade, LECTURE_NAME, OUTPUT_PATH)
