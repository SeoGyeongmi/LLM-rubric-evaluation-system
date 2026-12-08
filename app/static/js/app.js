const ALLOWED_EXT = [".pdf", ".md", ".mdx"];

const originalInput = document.getElementById("original-files");
const lectureInput = document.getElementById("lecture-files");
const originalList = document.getElementById("original-list");
const lectureList = document.getElementById("lecture-list");
const originalDrop = document.getElementById("original-drop");
const lectureDrop = document.getElementById("lecture-drop");
const evaluateBtn = document.getElementById("evaluate-btn");
const downloadExcelBtn = document.getElementById("download-excel-btn");
const downloadPdfBtn = document.getElementById("download-pdf-btn");
const downloadRow = document.getElementById("download-row");
const progressPanel = document.getElementById("progress-panel");
const progressBar = document.getElementById("progress-bar");
const progressMessage = document.getElementById("progress-message");
const scoreSummary = document.getElementById("score-summary");
const resultsArea = document.getElementById("results-area");
const emptyState = document.getElementById("empty-state");
const metaInfo = document.getElementById("meta-info");

let currentJobId = null;

function renderFileList(input, listEl) {
  listEl.innerHTML = "";
  Array.from(input.files).forEach((f) => {
    const li = document.createElement("li");
    li.textContent = f.name;
    listEl.appendChild(li);
  });
}

function setupDropZone(dropEl, inputEl, listEl) {
  dropEl.addEventListener("click", () => inputEl.click());
  dropEl.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropEl.classList.add("dragover");
  });
  dropEl.addEventListener("dragleave", () => dropEl.classList.remove("dragover"));
  dropEl.addEventListener("drop", (e) => {
    e.preventDefault();
    dropEl.classList.remove("dragover");
    const dt = new DataTransfer();
    Array.from(e.dataTransfer.files).forEach((f) => {
      const ext = f.name.slice(f.name.lastIndexOf(".")).toLowerCase();
      if (ALLOWED_EXT.includes(ext)) dt.items.add(f);
    });
    inputEl.files = dt.files;
    renderFileList(inputEl, listEl);
  });
  inputEl.addEventListener("change", () => renderFileList(inputEl, listEl));
}

setupDropZone(originalDrop, originalInput, originalList);
setupDropZone(lectureDrop, lectureInput, lectureList);

evaluateBtn.addEventListener("click", startEvaluation);
downloadExcelBtn.addEventListener("click", () => {
  if (currentJobId) window.location.href = `/api/jobs/${currentJobId}/excel`;
});
downloadPdfBtn.addEventListener("click", () => {
  if (currentJobId) window.location.href = `/api/jobs/${currentJobId}/pdf`;
});

async function startEvaluation() {
  const lectureName = document.getElementById("lecture-name").value.trim();
  if (!lectureName) {
    alert("Please enter a lecture title.");
    return;
  }
  if (!lectureInput.files.length) {
    alert("Please upload lecture material files.");
    return;
  }

  evaluateBtn.disabled = true;
  downloadRow.classList.remove("visible");
  progressPanel.classList.add("visible");
  scoreSummary.classList.remove("visible");
  emptyState.classList.add("hidden");
  resultsArea.innerHTML = "";
  updateProgress(0, "Uploading files...");

  const learnerLevel = document.getElementById("learner-level").value;

  const formData = new FormData();
  formData.append("lecture_name", lectureName);
  formData.append("learner_level", learnerLevel);
  if (originalInput.files.length) {
    Array.from(originalInput.files).forEach((f) => formData.append("original_files", f));
  }
  Array.from(lectureInput.files).forEach((f) => formData.append("lecture_files", f));

  try {
    const res = await fetch("/api/evaluate", { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json();
      const detail = Array.isArray(err.detail)
        ? err.detail.map((d) => d.msg || d).join(", ")
        : err.detail;
      throw new Error(detail || "Request failed");
    }
    const { job_id } = await res.json();
    currentJobId = job_id;
    streamProgress(job_id);
  } catch (err) {
    updateProgress(0, `Error: ${err.message}`);
    evaluateBtn.disabled = false;
  }
}

function streamProgress(jobId) {
  const source = new EventSource(`/api/jobs/${jobId}/stream`);

  source.onmessage = (event) => {
    const data = JSON.parse(event.data);
    updateProgress(data.progress, data.message);

    if (data.status === "done" && data.result) {
      source.close();
      renderResults(data.result);
      evaluateBtn.disabled = false;
      downloadRow.classList.add("visible");
    } else if (data.status === "error") {
      source.close();
      updateProgress(0, data.error || "An error occurred during evaluation.");
      evaluateBtn.disabled = false;
      emptyState.classList.remove("hidden");
    }
  };

  source.onerror = () => {
    source.close();
    pollFallback(jobId);
  };
}

async function pollFallback(jobId) {
  const interval = setInterval(async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      const data = await res.json();
      updateProgress(data.progress, data.message);
      if (data.status === "done" && data.result) {
        clearInterval(interval);
        renderResults(data.result);
        evaluateBtn.disabled = false;
        downloadRow.classList.add("visible");
      } else if (data.status === "error") {
        clearInterval(interval);
        evaluateBtn.disabled = false;
        emptyState.classList.remove("hidden");
      }
    } catch {
      clearInterval(interval);
      evaluateBtn.disabled = false;
    }
  }, 2000);
}

function updateProgress(pct, message) {
  progressBar.style.width = `${pct}%`;
  progressMessage.textContent = message;
}

function renderResults(result) {
  progressPanel.classList.remove("visible");
  scoreSummary.classList.add("visible");
  emptyState.classList.add("hidden");

  document.getElementById("total-score").textContent = result.total_score.toFixed(2);
  document.getElementById("grade-text").textContent = result.grade;
  document.getElementById("grade-short").textContent = result.grade_short;

  const originalNote = result.has_original
    ? `원본 ${result.original_chars.toLocaleString()}자`
    : "단독 평가";
  const levelNote = result.learner_level_label || result.learner_level || "중급";

  metaInfo.textContent = `${result.lecture_name} · ${levelNote} · ${originalNote} · 강의 ${result.lecture_chars.toLocaleString()}자`;

  const categories = {
    A: "내용 품질",
    B: "표현 품질",
    C: "학습 설계 품질",
    D: "형식 및 구조 품질",
  };

  resultsArea.innerHTML = "";

  for (const [cat, title] of Object.entries(categories)) {
    const items = result.items.filter((i) => i.category === cat);
    if (!items.length) continue;

    const group = document.createElement("div");
    group.className = "result-group";

    const heading = document.createElement("h3");
    heading.className = "result-group-title";
    heading.textContent = `${cat}. ${title}`;
    group.appendChild(heading);

    items.forEach((item) => {
      const el = document.createElement("div");
      el.className = "result-item";
      el.innerHTML = `
        <div class="result-item-head">
          <div class="result-item-name">${item.code}. ${escapeHtml(item.name)} <span>${item.weight_pct}</span></div>
          <div class="result-score">${item.score ?? "?"}</div>
        </div>
        <div class="result-reason">${escapeHtml(item.reason)}</div>
      `;
      group.appendChild(el);
    });

    resultsArea.appendChild(group);
  }

  document.getElementById("results-section").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}
