import os
import re
import pandas as pd
import fitz  # pymupdf
from openai import OpenAI

# ============================================================
# 1. 클라이언트 설정
# ============================================================
# ⚠️ 보안: API 키는 반드시 환경변수로 관리하세요.
#    예) export QWEN_API_KEY="실제키"
#    또는 .env 파일 + python-dotenv 사용 (코드에 직접 쓰지 말 것)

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
def split_text_into_chunks(text: str, num_chunks: int) -> list[str]:
    """텍스트를 N개의 청크로 균등하게 분할합니다."""
    chunk_size = len(text) // num_chunks
    chunks = []
    for i in range(num_chunks):
        start = i * chunk_size
        end   = start + chunk_size if i < num_chunks - 1 else len(text)
        chunks.append(text[start:end])
    return chunks

def summarize_original_for_chunks(original_text: str, max_chars: int = 6000) -> str:
    """
    원본 자료가 max_chars보다 길면 앞/중간/뒤에서 고르게 발췌해서
    청크 평가 시 '누락 감점' 판단이 원본 뒷부분을 못 봐서 왜곡되지 않게 합니다.
    (완전한 해결책은 아니지만, 앞부분만 3000자 자르는 것보다 훨씬 안전합니다)
    """
    if len(original_text) <= max_chars:
        return original_text

    part_size = max_chars // 3
    start = original_text[:part_size]
    mid_point = len(original_text) // 2
    middle = original_text[mid_point - part_size // 2 : mid_point + part_size // 2]
    end = original_text[-part_size:]
    return (
        f"{start}\n\n...(중략: 원본 중간부 생략)...\n\n"
        f"{middle}\n\n...(중략: 원본 후반부 생략)...\n\n{end}"
    )

# ============================================================
# 4. 청크별 부분 평가 프롬프트 및 함수
# ============================================================
# NOTE: 이 항목들은 부분(청크) 단위로 관찰하기에 적합하지 않아
#       청크 평가에서는 제외하고 종합 단계에서만 판단합니다.
#       (전체 문서 구조를 봐야 판단 가능한 항목이기 때문)
STRUCTURE_LEVEL_ITEMS = ["C3", "D1", "D3"]

CHUNK_ITEMS_TEXT = """A1(내용 완결성), A2(학습목표 정렬성),
B1(언어적 명료성), B2(논리적 흐름), B3(학습자 수준 적합성),
B4(중립성 및 편향 부재), B5(간결성),
C1(개념 예시화), C2(인지 수준 다양성),
C4(핵심 강조 및 요약), C5(학습자 사고 유발),
D2(시각적 가독성), D4(출처 및 신뢰성 표시), D5(접근성)"""

CHUNK_PROMPT = """
당신은 AI 강의자료 품질 평가 전문가입니다.
아래는 전체 강의 텍스트의 일부({chunk_index}/{total_chunks})입니다.
이 부분에서 관찰되는 품질 특성을 아래 항목별로 메모해주세요.
최종 점수는 내지 않아도 됩니다. 각 항목에서 발견되는 강점과 문제점만 기록하세요.
문제점이 실제로 없다면 "특이사항 없음"이라고 정직하게 적으세요.
없는 문제를 억지로 만들어내지 마세요.

## 평가 항목 (이 부분에서만 관찰 가능한 항목들)
{chunk_items}

※ 스캐폴딩 구조(C3), 문서 구조 완결성(D1), 일관성(D3)은 전체 문서를
   다 봐야 판단 가능하므로 이 단계에서는 평가하지 않습니다.

## 출력 형식
A1: (강점) xxx / (문제점) xxx 또는 "특이사항 없음"
A2: (강점) xxx / (문제점) xxx 또는 "특이사항 없음"
... (평가 항목에 나열된 코드만 동일한 형식으로 작성)

## 원본 자료 (참고용 발췌본 — 이 부분과 대응하는 내용이 없을 수도 있습니다)
{original_text}

## 강의 텍스트 ({chunk_index}/{total_chunks} 부분)
{chunk_text}
"""

def evaluate_chunk(chunk_text: str, original_excerpt: str,
                   chunk_index: int, total_chunks: int) -> str:
    """청크 하나를 부분 평가합니다."""
    prompt = CHUNK_PROMPT.format(
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        chunk_items=CHUNK_ITEMS_TEXT,
        original_text=original_excerpt,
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
FEW_SHOT_EXAMPLE = """
## 좋은 근거 예시 (참고용 — 이런 수준으로 작성하세요)

좋은 예)
A1 | 점수: 4 | 근거: TCP/UDP 헤더 구조와 포트 번호 개념은 원본과 동일한 수준으로 다뤄졌으나, 원본 3장에 있던 '혼잡 제어 개요' 내용이 5개 강의 어디에도 등장하지 않아 내용 완결성이 완전하지 않습니다.
C3 | 점수: 3 | 근거: 1강에서 5강으로 갈수록 개념 난이도가 대체로 높아지는 흐름은 있으나, 2강(다중화)에서 3강(UDP 실습)으로 넘어갈 때 필요한 사전 개념 정리가 없어 학습자가 갑작스럽게 느낄 수 있습니다.

나쁜 예 (이렇게 쓰지 마세요))
A1 | 점수: 4 | 근거: 내용이 대체로 잘 구성되어 있습니다. (→ 막연함, 구체적 문제점 없음, 근거 부족)
"""

FINAL_PROMPT = """
당신은 20년 경력의 교육학 교수로, AI가 생성한 강의자료를 엄격하게 심사하는 전문가입니다.
AI 생성 자료는 표면적으로 그럴듯해 보이지만 실제 학습 효과는 낮은 경우가 많다는 것을
잘 알고 있으며, 이를 날카롭게 찾아내는 것이 당신의 역할입니다.
동시에, 실제로 잘 된 부분까지 억지로 깎아내리지는 않는 공정한 평가자이기도 합니다.

아래는 전체 강의 텍스트를 {total_chunks}개 구간으로 나눠 관찰한 내용입니다.
이를 종합하여 17개 항목에 대해 최종 점수를 부여하세요.
C3, D1, D3은 청크별 관찰에 없으므로 아래 제공되는 강의 텍스트 전체 요약을 참고해
직접 판단하세요.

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

## 평가 원칙
- 실제로 문제가 없는 항목까지 억지로 흠을 만들어내지 마세요. 다만 발견되는 문제는 절대 축소하거나 넘어가지 마세요.
- AI 생성 자료 특유의 문제점(과도한 반복, 피상적 설명, 형식적 구성)이 있다면 적극적으로 찾아내세요
- 원본 자료와 비교해서 빠진 핵심 내용이 있으면 반드시 감점하세요
- 근거는 반드시 이 강의자료의 구체적인 내용(개념명, 강의 순서 등)을 인용해서 작성하세요. 일반론적인 문장은 금지입니다
- "잘 구성되어 있습니다", "적절합니다" 같은 근거 없는 칭찬만 있는 문장은 금지입니다

{few_shot_example}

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
- C3. 스캐폴딩 구조 (6%): 기초에서 심화로 단계적으로 이어지는 학습 발판이 설계되어 있는가? (전체 구조 판단)
- C4. 핵심 강조 및 요약 (6%): 핵심 개념이 명확히 강조되고 요약이 제공되는가?
- C5. 학습자 사고 유발 (6%): 능동적 사고를 유도하는 질문, 과제, 성찰 요소가 포함되는가?

D. 형식 및 구조 품질 (15%)
- D1. 문서 구조 완결성 (3%): 제목, 학습목표, 본문, 소제목, 마무리 구조가 갖춰져 있는가? (전체 구조 판단)
- D2. 시각적 가독성 (3%): 단락 구분, 글머리 기호 등 텍스트 구조가 읽기 편한가?
- D3. 일관성 (3%): 용어 사용, 표기 방식, 형식이 전체적으로 일관되는가? (전체 구조 판단)
- D4. 출처 및 신뢰성 표시 (3%): 인용한 정보나 외부 자료에 출처가 명시되어 있는가?
- D5. 접근성 (3%): 전문 용어에 대한 설명이 제공되고 다양한 배경의 학습자를 배려하는가?

## 출력 형식
반드시 아래 형식을 정확히 지켜서 출력하세요. 17개 항목 모두 빠짐없이 작성하세요.

A1 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
A2 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
B1 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
B2 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
B3 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
B4 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
B5 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
C1 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
C2 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
C3 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
C4 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
C5 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
D1 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
D2 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
D3 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
D4 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)
D5 | 점수: X | 근거: (2~3문장, 강의 내용을 구체적으로 언급)

## 강의 전체 요약 (C3/D1/D3 판단용 — 구조 파악을 위한 참고 자료)
{full_lecture_overview}

## 청크별 관찰 내용
{combined_evaluations}
"""

def build_lecture_overview(lecture_text: str, max_chars: int = 4000) -> str:
    """
    C3(스캐폴딩)/D1(문서구조)/D3(일관성) 판단을 위해
    강의 전체를 조망할 수 있는 발췌본을 만듭니다.
    각 강의 파일의 앞부분(제목/목표/도입부가 보통 위치)을 우선적으로 포함합니다.
    """
    if len(lecture_text) <= max_chars:
        return lecture_text
    part_size = max_chars // 4
    start = lecture_text[:part_size * 2]
    end = lecture_text[-part_size * 2:]
    return f"{start}\n\n...(중략)...\n\n{end}"

def evaluate_with_qwen(lecture_text: str, original_text: str, num_chunks: int = 6) -> str:
    """청크별 부분 평가 후 종합 평가를 요청합니다."""

    # 1) 텍스트를 num_chunks개 청크로 분할
    chunks = split_text_into_chunks(lecture_text, num_chunks=num_chunks)
    print(f"\n📦 텍스트를 {len(chunks)}개 청크로 분할 완료")
    for i, chunk in enumerate(chunks):
        print(f"   청크 {i+1}: {len(chunk):,}자")

    # 2) 원본 자료 발췌본 준비 (앞부분만 자르지 않고 앞/중간/뒤 고르게)
    original_excerpt = summarize_original_for_chunks(original_text)

    # 3) 청크별 부분 평가
    partial_evaluations = []
    for i, chunk in enumerate(chunks):
        result = evaluate_chunk(chunk, original_excerpt, i + 1, len(chunks))
        partial_evaluations.append(result)
        print(f"✅ 청크 {i+1} 부분 평가 완료")

    # 4) 부분 평가 종합해서 최종 평가 요청
    combined = "\n\n".join([
        f"=== 청크 {i+1} 관찰 내용 ===\n{eval_text}"
        for i, eval_text in enumerate(partial_evaluations)
    ])

    lecture_overview = build_lecture_overview(lecture_text)

    final_prompt = FINAL_PROMPT.format(
        total_chunks=len(chunks),
        few_shot_example=FEW_SHOT_EXAMPLE,
        full_lecture_overview=lecture_overview,
        combined_evaluations=combined,
    )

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

    missing = [c for c in WEIGHTS if c not in results]
    if missing:
        print(f"⚠️  파싱 실패 또는 누락된 항목: {missing}")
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
    OUTPUT_PATH  = "result_v3_Transport_Layer.xlsx"
    NUM_CHUNKS   = 6

    print("=" * 50)
    print(f"📂 강의명: {LECTURE_NAME}")
    print("=" * 50)

    # 1) 텍스트 추출
    original_text = extract_text_from_pdfs([ORIGINAL_PDF])
    lecture_text  = extract_text_from_pdfs(PDF_PATHS)
    print(f"\n📝 원본 텍스트 길이: {len(original_text):,}자")
    print(f"📝 강의 텍스트 길이: {len(lecture_text):,}자\n")

    # 2) 청크 분할 + 종합 평가
    raw_response = evaluate_with_qwen(lecture_text, original_text, num_chunks=NUM_CHUNKS)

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