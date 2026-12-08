"""Qwen Rubric 평가 웹 애플리케이션."""

import asyncio
import io
import json
import uuid
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv

import pandas as pd

# 프로젝트 루트의 .env를 자동 로드 (한 번만 저장하면 됨)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.evaluator import (
    DEFAULT_LEARNER_LEVEL,
    LEARNER_LEVELS,
    build_result_rows,
    evaluate_lecture,
    resolve_learner_level,
)
from app.export import generate_excel_bytes, generate_pdf_bytes, safe_filename
from app.text_extractor import extract_text_from_bytes, extract_text_from_files

APP_DIR = Path(__file__).parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(title="Qwen Rubric Evaluator")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

ALLOWED_EXT = {".pdf", ".md", ".mdx"}

# 간단한 인메모리 작업 저장소
jobs: dict[str, dict] = {}


def _validate_files(files: list[UploadFile], label: str, *, required: bool = True) -> None:
    if not files:
        if required:
            raise HTTPException(400, f"{label} 파일을 1개 이상 업로드해주세요.")
        return
    for f in files:
        if not f.filename:
            continue
        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, f"지원하지 않는 형식: {f.filename} (PDF, MD, MDX만 가능)")


def _filter_uploads(files: list[UploadFile] | None) -> list[UploadFile]:
    if not files:
        return []
    return [f for f in files if f.filename]


async def _read_uploads(files: list[UploadFile]) -> list[tuple[str, bytes]]:
    result = []
    for f in files:
        content = await f.read()
        result.append((f.filename or "unknown", content))
    return result


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/evaluate")
async def start_evaluation(
    lecture_name: str = Form(...),
    lecture_files: list[UploadFile] = File(...),
    original_files: list[UploadFile] | None = File(default=None),
    learner_level: str = Form(default=DEFAULT_LEARNER_LEVEL),
):
    original_uploads = _filter_uploads(original_files)
    _validate_files(original_uploads, "원본 자료", required=False)
    _validate_files(lecture_files, "강의 자료", required=True)

    level_key, _, _, level_label = resolve_learner_level(learner_level)

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": "대기 중…",
        "step": "queued",
        "result": None,
        "error": None,
        "lecture_name": lecture_name,
        "learner_level": level_key,
        "learner_level_label": level_label,
    }

    original_data = await _read_uploads(original_uploads)
    lecture_data = await _read_uploads(lecture_files)

    asyncio.create_task(
        _run_evaluation(job_id, lecture_name, original_data, lecture_data, level_key)
    )

    return {"job_id": job_id}


async def _run_evaluation(
    job_id: str,
    lecture_name: str,
    original_data: list[tuple[str, bytes]],
    lecture_data: list[tuple[str, bytes]],
    learner_level: str,
) -> None:
    job = jobs[job_id]

    def on_progress(step: str, pct: int, message: str) -> None:
        job["status"] = "running"
        job["step"] = step
        job["progress"] = pct
        job["message"] = message

    try:
        on_progress("extract", 5, "파일에서 텍스트 추출 중…")

        original_text = extract_text_from_files(original_data) if original_data else ""
        lecture_text = extract_text_from_files(lecture_data)

        if not lecture_text.strip():
            raise ValueError("강의 자료에서 텍스트를 추출할 수 없습니다.")

        has_original = bool(original_text.strip())
        if has_original:
            on_progress("extract", 8, f"원본 {len(original_text):,}자 · 강의 {len(lecture_text):,}자 추출 완료")
        else:
            on_progress("extract", 8, f"원본 없음 · 강의 {len(lecture_text):,}자 추출 완료")

        result = await asyncio.to_thread(
            evaluate_lecture,
            lecture_text,
            original_text,
            learner_level=learner_level,
            on_progress=on_progress,
        )

        parsed = result["parsed"]
        total_score = result["total_score"]
        grade = result["grade"]
        rows = build_result_rows(parsed, total_score, grade, lecture_name)

        job["status"] = "done"
        job["progress"] = 100
        job["message"] = "평가 완료"
        job["result"] = {
            "lecture_name": lecture_name,
            "total_score": total_score,
            "grade": grade,
            "grade_short": grade.split(" - ")[0] if " - " in grade else grade,
            "items": rows,
            "raw_response": result["raw_response"],
            "chunk_count": result["chunk_count"],
            "original_chars": len(original_text),
            "lecture_chars": len(lecture_text),
            "has_original": result.get("has_original", has_original),
            "learner_level": result.get("learner_level", learner_level),
            "learner_level_label": result.get(
                "learner_level_label",
                LEARNER_LEVELS.get(learner_level, LEARNER_LEVELS[DEFAULT_LEARNER_LEVEL])[2],
            ),
            "original_files": [n for n, _ in original_data],
            "lecture_files": [n for n, _ in lecture_data],
        }
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        job["message"] = f"오류: {exc}"


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "작업을 찾을 수 없습니다.")
    return jobs[job_id]


@app.get("/api/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "작업을 찾을 수 없습니다.")

    async def event_generator():
        while True:
            job = jobs.get(job_id)
            if not job:
                break
            payload = {
                "status": job["status"],
                "progress": job["progress"],
                "message": job["message"],
                "step": job["step"],
                "error": job["error"],
                "result": job["result"] if job["status"] == "done" else None,
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if job["status"] in ("done", "error"):
                break
            await asyncio.sleep(1)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _content_disposition(filename: str) -> str:
    """한글 파일명도 깨지지 않도록 RFC 5987 형식으로 인코딩.

    HTTP 헤더는 latin-1만 허용하므로 한글을 그대로 넣으면
    UnicodeEncodeError(500)가 난다. ASCII 대체 이름 + UTF-8 이름을 함께 보낸다.
    """
    ascii_name = filename.encode("ascii", "ignore").decode() or "result"
    ascii_name = ascii_name.replace('"', "")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"


@app.get("/api/jobs/{job_id}/excel")
async def download_excel(job_id: str):
    result = _get_completed_result(job_id)
    content = generate_excel_bytes(result)
    filename = safe_filename(result["lecture_name"], "xlsx")
    return StreamingResponse(
        io.BytesIO(content),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": _content_disposition(filename)},
    )


@app.get("/api/jobs/{job_id}/pdf")
async def download_pdf(job_id: str):
    result = _get_completed_result(job_id)
    content = generate_pdf_bytes(result)
    filename = safe_filename(result["lecture_name"], "pdf")
    return StreamingResponse(
        io.BytesIO(content),
        media_type="application/pdf",
        headers={"Content-Disposition": _content_disposition(filename)},
    )


def _get_completed_result(job_id: str) -> dict:
    if job_id not in jobs:
        raise HTTPException(404, "작업을 찾을 수 없습니다.")
    job = jobs[job_id]
    if job["status"] != "done" or not job["result"]:
        raise HTTPException(400, "평가가 완료되지 않았습니다.")
    return job["result"]
