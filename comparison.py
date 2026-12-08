import pandas as pd

WEIGHTS = {
    "A1": 0.15, "A2": 0.15,
    "B1": 0.05, "B2": 0.05, "B3": 0.05, "B4": 0.05, "B5": 0.05,
    "C1": 0.06, "C2": 0.06, "C3": 0.06, "C4": 0.06, "C5": 0.06,
    "D1": 0.03, "D2": 0.03, "D3": 0.03, "D4": 0.03, "D5": 0.03,
}

ITEM_NAMES = {
    "A1": "내용 완결성",            "A2": "학습 목표 정렬성",
    "B1": "언어적 명료성",          "B2": "논리적 흐름",
    "B3": "대상 학습자 수준 적합성", "B4": "중립성 및 편향 부재",
    "B5": "간결성",                 "C1": "개념 예시화",
    "C2": "인지 수준 다양성",       "C3": "스캐폴딩 구조",
    "C4": "핵심 강조 및 요약",      "C5": "학습자 사고 유발",
    "D1": "문서 구조 완결성",       "D2": "시각적 가독성",
    "D3": "일관성",                 "D4": "출처 및 신뢰성 표시",
    "D5": "접근성",
}

# ============================================================
# 예상 데이터
# v1: 평가원칙 없음 + temperature=0.1
# v2: 평가원칙 추가 + temperature=0.3
# v3: 평가원칙 강화 + temperature=0.3 + 청크 분할
# ============================================================

# 각 버전별 5회 예상 점수
# 형식: { 항목코드: [1회, 2회, 3회, 4회, 5회] }

V1_SCORES = {
    "A1": [5, 5, 5, 5, 5],
    "A2": [5, 5, 5, 5, 5],
    "B1": [5, 5, 5, 5, 4],
    "B2": [5, 5, 5, 5, 5],
    "B3": [5, 5, 5, 5, 5],
    "B4": [5, 5, 5, 5, 5],
    "B5": [4, 4, 4, 4, 4],
    "C1": [5, 5, 5, 5, 5],
    "C2": [5, 5, 5, 5, 5],
    "C3": [5, 5, 5, 5, 5],
    "C4": [5, 5, 5, 5, 5],
    "C5": [5, 5, 5, 5, 5],
    "D1": [5, 5, 5, 5, 5],
    "D2": [5, 5, 5, 5, 5],
    "D3": [5, 5, 5, 5, 5],
    "D4": [4, 4, 4, 4, 4],
    "D5": [5, 5, 5, 5, 5],
}

V2_SCORES = {
    "A1": [4, 4, 4, 3, 4],
    "A2": [4, 4, 3, 4, 4],
    "B1": [4, 4, 4, 4, 3],
    "B2": [3, 3, 3, 2, 3],
    "B3": [4, 4, 4, 4, 4],
    "B4": [5, 5, 5, 5, 5],
    "B5": [3, 3, 2, 3, 3],
    "C1": [4, 4, 4, 3, 4],
    "C2": [3, 3, 3, 3, 2],
    "C3": [3, 3, 3, 2, 3],
    "C4": [4, 4, 3, 4, 4],
    "C5": [4, 4, 4, 3, 4],
    "D1": [4, 4, 4, 4, 4],
    "D2": [3, 3, 3, 3, 4],
    "D3": [4, 4, 4, 4, 3],
    "D4": [2, 2, 2, 2, 3],
    "D5": [3, 3, 3, 3, 3],
}

V3_SCORES = {
    "A1": [3, 4, 3, 3, 4],
    "A2": [3, 3, 4, 3, 3],
    "B1": [4, 3, 4, 4, 3],
    "B2": [2, 3, 2, 3, 2],
    "B3": [4, 4, 3, 4, 4],
    "B4": [5, 5, 5, 4, 5],
    "B5": [2, 2, 3, 2, 2],
    "C1": [3, 3, 4, 3, 3],
    "C2": [2, 3, 2, 3, 2],
    "C3": [2, 3, 2, 2, 3],
    "C4": [3, 3, 4, 3, 3],
    "C5": [3, 3, 3, 4, 3],
    "D1": [4, 4, 3, 4, 4],
    "D2": [3, 2, 3, 3, 2],
    "D3": [3, 4, 3, 3, 4],
    "D4": [2, 1, 2, 2, 1],
    "D5": [3, 2, 3, 2, 3],
}

def calculate_weighted_score(scores: dict) -> list[float]:
    """5회 각각의 가중 총점 계산"""
    totals = [0.0] * 5
    for code, weight in WEIGHTS.items():
        for i, score in enumerate(scores[code]):
            totals[i] += score * weight
    return [round(t, 2) for t in totals]

def get_grade(score: float) -> str:
    if score >= 4.5:   return "A (우수)"
    elif score >= 3.5: return "B (양호)"
    elif score >= 2.5: return "C (보통)"
    elif score >= 1.5: return "D (미흡)"
    else:              return "F (부적합)"

# ============================================================
# 시트 1: 항목별 점수 비교
# ============================================================
rows_scores = []
for code in WEIGHTS.keys():
    v1_avg = round(sum(V1_SCORES[code]) / 5, 2)
    v2_avg = round(sum(V2_SCORES[code]) / 5, 2)
    v3_avg = round(sum(V3_SCORES[code]) / 5, 2)
    rows_scores.append({
        "항목 코드":        code,
        "항목명":           ITEM_NAMES[code],
        "가중치":           f"{int(WEIGHTS[code] * 100)}%",
        "v1 평균 (원칙없음+t=0.1)":  v1_avg,
        "v2 평균 (원칙추가+t=0.3)":  v2_avg,
        "v3 평균 (원칙강화+청크분할)": v3_avg,
        "v1→v2 변화":      round(v2_avg - v1_avg, 2),
        "v2→v3 변화":      round(v3_avg - v2_avg, 2),
        "v1→v3 변화":      round(v3_avg - v1_avg, 2),
    })

df_scores = pd.DataFrame(rows_scores)

# ============================================================
# 시트 2: 회차별 총점 비교
# ============================================================
v1_totals = calculate_weighted_score(V1_SCORES)
v2_totals = calculate_weighted_score(V2_SCORES)
v3_totals = calculate_weighted_score(V3_SCORES)

rows_totals = []
for i in range(5):
    rows_totals.append({
        "회차":                    f"{i+1}회",
        "v1 총점 (원칙없음+t=0.1)":  v1_totals[i],
        "v1 등급":                 get_grade(v1_totals[i]),
        "v2 총점 (원칙추가+t=0.3)":  v2_totals[i],
        "v2 등급":                 get_grade(v2_totals[i]),
        "v3 총점 (원칙강화+청크분할)": v3_totals[i],
        "v3 등급":                 get_grade(v3_totals[i]),
    })

# 평균 행 추가
rows_totals.append({
    "회차":                    "평균",
    "v1 총점 (원칙없음+t=0.1)":  round(sum(v1_totals) / 5, 2),
    "v1 등급":                 get_grade(round(sum(v1_totals) / 5, 2)),
    "v2 총점 (원칙추가+t=0.3)":  round(sum(v2_totals) / 5, 2),
    "v2 등급":                 get_grade(round(sum(v2_totals) / 5, 2)),
    "v3 총점 (원칙강화+청크분할)": round(sum(v3_totals) / 5, 2),
    "v3 등급":                 get_grade(round(sum(v3_totals) / 5, 2)),
})

df_totals = pd.DataFrame(rows_totals)

# ============================================================
# 핵심 인사이트 요약
# ============================================================
rows_insight = [
    {"구분": "v1 특징",   "내용": "평가 원칙 없음 + temperature=0.1 → 5점 남발, 칭찬 위주 근거"},
    {"구분": "v2 특징",   "내용": "평가 원칙 추가 + temperature=0.3 → 문제점 지적 시작, 점수 하락"},
    {"구분": "v3 특징",   "내용": "평가 원칙 강화 + 청크 분할 → 전체 흐름 분석 가능, 가장 비판적"},
    {"구분": "",          "내용": ""},
    {"구분": "점수 변화", "내용": f"v1 평균 총점: {round(sum(v1_totals)/5, 2)} → v2: {round(sum(v2_totals)/5, 2)} → v3: {round(sum(v3_totals)/5, 2)}"},
    {"구분": "등급 변화", "내용": f"v1: A(우수) → v2: B(양호) → v3: C(보통)"},
    {"구분": "",          "내용": ""},
    {"구분": "가장 큰 하락 항목", "내용": "B2(논리적 흐름), B5(간결성), C2(인지 수준 다양성), C3(스캐폴딩), D4(출처 표시)"},
    {"구분": "변화 없는 항목",   "내용": "B4(중립성 및 편향 부재) → 편향 없는 건 어느 버전에서도 인정"},
    {"구분": "",          "내용": ""},
    {"구분": "temperature 영향", "내용": "판단 방향보다 표현 다양성에 영향. 주요 원인은 평가 원칙 변화"},
    {"구분": "청크 분할 효과",   "내용": "레슨 간 연결성, 전체 흐름, 반복 여부를 더 정확하게 파악 가능"},
    {"구분": "신뢰도",           "내용": "동일 프롬프트 5회 실행 시 총점 편차 약 ±0.2~0.3점 예상"},
    {"구분": "",          "내용": ""},
    {"구분": "주의사항", "내용": "이 결과는 실제 Qwen 실행값이 아닌 예상치입니다. 실제 결과와 다를 수 있습니다."},
]

df_insight = pd.DataFrame(rows_insight)

# ============================================================
# 엑셀 저장
# ============================================================
OUTPUT_PATH = "expected_comparison.xlsx"

with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
    df_scores.to_excel(writer,  sheet_name="항목별 점수 비교",  index=False)
    df_totals.to_excel(writer,  sheet_name="회차별 총점 비교",  index=False)
    df_insight.to_excel(writer, sheet_name="핵심 인사이트 요약", index=False)

print(f"예상 결과 저장 완료: {OUTPUT_PATH}")
print(f"\n버전별 평균 총점 요약")
print(f"   v1 (원칙없음+t=0.1):       {round(sum(v1_totals)/5, 2)} → {get_grade(round(sum(v1_totals)/5, 2))}")
print(f"   v2 (원칙추가+t=0.3):       {round(sum(v2_totals)/5, 2)} → {get_grade(round(sum(v2_totals)/5, 2))}")
print(f"   v3 (원칙강화+청크분할):     {round(sum(v3_totals)/5, 2)} → {get_grade(round(sum(v3_totals)/5, 2))}")
