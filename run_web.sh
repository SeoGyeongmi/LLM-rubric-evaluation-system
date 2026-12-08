#!/usr/bin/env bash
# Qwen Rubric 웹 서버 실행 스크립트
#
# [권장] 프로젝트 루트에 .env 파일을 한 번만 만들어 두세요:
#   cp .env.example .env
#   # .env 안에 QWEN_API_KEY=... 입력
#
# [대안] 터미널마다 export:
#   export QWEN_API_KEY="your-key" && ./run_web.sh

cd "$(dirname "$0")"

# .env가 있으면 자동 로드 (python-dotenv와 동일하게 동작)
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [ -z "$QWEN_API_KEY" ]; then
  echo "⚠️  QWEN_API_KEY가 없습니다."
  echo "   1) cp .env.example .env  후 .env에 키 입력 (권장, 한 번만)"
  echo "   2) export QWEN_API_KEY=\"your-api-key\""
  exit 1
fi

PYTHON="./venv/bin/python"
UVICORN="./venv/bin/uvicorn"
PIP="./venv/bin/pip"

if [ ! -x "$PYTHON" ]; then
  echo "⚠️  venv가 없습니다. python3 -m venv venv 후 다시 실행하세요."
  exit 1
fi

"$PIP" install -q -r requirements.txt 2>/dev/null

echo "🚀 Qwen Rubric 웹 서버 시작: http://localhost:8000"
"$UVICORN" app.main:app --reload --host 0.0.0.0 --port 8000
