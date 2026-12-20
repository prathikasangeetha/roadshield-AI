/**
 * RoadShield AI – AI Detection Studio & Report Form Pre-scan
 */
document.addEventListener("DOMContentLoaded", function () {
  const dropzone = document.getElementById("imageDropzone");
  const fileInput = document.getElementById("hazardImageInput");
  const previewWrap = document.getElementById("previewWrap");
  const previewImg = document.getElementById("previewImg");
  const sampleInput = document.getElementById("sampleImageInput");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const resultBox = document.getElementById("detectionResultBox");
  const spinnerBox = document.getElementById("analysisSpinner");
  const sampleCards = document.querySelectorAll(".rs-sample-thumb");

  if (!fileInput || !analyzeBtn) return;

  function clearSampleSelection() {
    sampleCards.forEach((c) => c.classList.remove("selected"));
    if (sampleInput) sampleInput.value = "";
  }

  function showPreview(url) {
    if (previewImg && previewWrap) {
      previewImg.src = url;
      previewWrap.classList.remove("d-none");
    }
  }

  // Click / Drag-Drop handlers
  if (dropzone) {
    dropzone.addEventListener("click", () => fileInput.click());
    ["dragenter", "dragover"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer.files;
      if (files && files.length > 0) {
        fileInput.files = files;
        handleFileSelected(files[0]);
      }
    });
  }

  function handleFileSelected(file) {
    if (!file) return;
    clearSampleSelection();
    const reader = new FileReader();
    reader.onload = (ev) => showPreview(ev.target.result);
    reader.readAsDataURL(file);
  }

  fileInput.addEventListener("change", function () {
    if (this.files && this.files[0]) {
      handleFileSelected(this.files[0]);
    }
  });

  // Quick synthetic sample image selection
  sampleCards.forEach((card) => {
    card.addEventListener("click", () => {
      clearSampleSelection();
      card.classList.add("selected");
      fileInput.value = "";
      const sampleName = card.getAttribute("data-sample");
      const sampleUrl = card.getAttribute("data-url");
      if (sampleInput) sampleInput.value = sampleName;
      showPreview(sampleUrl);
    });
  });

  // Run POST /api/detect
  analyzeBtn.addEventListener("click", async () => {
    const formData = new FormData();
    if (fileInput.files && fileInput.files[0]) {
      formData.append("image", fileInput.files[0]);
    } else if (sampleInput && sampleInput.value) {
      formData.append("sample_image", sampleInput.value);
    } else {
      alert("Please upload a road image or click one of the demo sample images first.");
      return;
    }

    if (spinnerBox) spinnerBox.classList.remove("d-none");
    if (resultBox) resultBox.classList.add("d-none");
    analyzeBtn.disabled = true;

    try {
      const resp = await fetch("/api/detect", {
        method: "POST",
        headers: { "X-CSRFToken": window.getCsrfToken() },
        body: formData,
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "Detection request failed.");
      }
      renderDetectionResult(data.result);
    } catch (err) {
      if (resultBox) {
        resultBox.classList.remove("d-none");
        resultBox.innerHTML = `<div class="alert alert-danger mb-0"><i class="bi bi-exclamation-octagon me-2"></i>${window.escapeHtml(err.message)}</div>`;
      }
    } finally {
      if (spinnerBox) spinnerBox.classList.add("d-none");
      analyzeBtn.disabled = false;
    }
  });

  function renderDetectionResult(r) {
    if (!resultBox) return;

    const isDemo = !r.is_trained_model;
    const scorePct = ((r.confidence || 0) * 100).toFixed(1);
    const modeBadge = isDemo
      ? `<span class="rs-mode-pill demo"><i class="bi bi-info-circle"></i> DEMONSTRATION MODE (Heuristic CV)</span>`
      : `<span class="rs-mode-pill trained"><i class="bi bi-cpu"></i> ${window.escapeHtml(r.mode_label)}</span>`;

    const scoreLabel = isDemo ? "Visual Indicator Index" : "Model Confidence";
    const boxesRows = (r.detections || [])
      .map(
        (d, i) => `
          <tr>
            <td>#${i + 1}</td>
            <td>${window.escapeHtml(d.category_label || d.category)}</td>
            <td>${((d.confidence || 0) * 100).toFixed(1)}%</td>
            <td>${((d.area_ratio || 0) * 100).toFixed(1)}%</td>
            <td class="small text-info">[${(d.bbox_norm || []).join(", ")}]</td>
          </tr>`
      )
      .join("");

    const breakdownObj = r.heuristic_scores || r.class_probabilities || null;
    const breakdownHtml = breakdownObj
      ? Object.entries(breakdownObj)
          .sort((a, b) => b[1] - a[1])
          .map(
            ([k, v]) => `
              <div class="mb-2">
                <div class="d-flex justify-content-between small mb-1">
                  <span class="text-capitalize">${window.escapeHtml(k.replace("_", " "))}</span>
                  <span class="fw-semibold">${(v * 100).toFixed(1)}%</span>
                </div>
                <div class="progress" style="height:7px;background:#0a142c;">
                  <div class="progress-bar" style="width:${Math.min(100, v * 100).toFixed(1)}%;background:linear-gradient(90deg,#06b6d4,#22d3ee);"></div>
                </div>
              </div>`
          )
          .join("")
      : "";

    const prefillCat = document.getElementById("category");
    const prefillSev = document.getElementById("severity");
    if (prefillCat && r.detected_category) prefillCat.value = r.detected_category;
    if (prefillSev && r.suggested_severity) prefillSev.value = r.suggested_severity;

    const reportLink = `/report?category=${encodeURIComponent(r.detected_category || "pothole")}&severity=${encodeURIComponent(r.suggested_severity || "medium")}`;
    const showReportBtn = analyzeBtn.dataset.hideReportLink !== "true";

    resultBox.innerHTML = `
      <div class="rs-card fade-in-up">
        <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
          <div>
            <h5 class="mb-1 fw-bold"><i class="bi bi-radar text-info me-2"></i>Analysis Result</h5>
            <div class="small text-secondary">${window.escapeHtml(r.summary)}</div>
          </div>
          ${modeBadge}
        </div>

        <div class="row g-3 mb-3">
          <div class="col-md-6">
            <div class="p-2 rounded-3 border border-secondary border-opacity-25 bg-black bg-opacity-25">
              <div class="small text-secondary mb-1">Original Image</div>
              <img src="${window.escapeHtml(r.original_image_url)}" class="img-fluid rounded-2 w-100" alt="Original road photo">
            </div>
          </div>
          <div class="col-md-6">
            <div class="p-2 rounded-3 border border-info border-opacity-50 bg-black bg-opacity-25">
              <div class="small text-info mb-1">Annotated Output (Bounding Boxes)</div>
              <img src="${window.escapeHtml(r.annotated_image_url)}" class="img-fluid rounded-2 w-100" alt="Annotated road hazard detection">
            </div>
          </div>
        </div>

        <div class="row g-3 mb-3">
          <div class="col-sm-4">
            <div class="p-3 rounded-3 bg-dark bg-opacity-50 border border-secondary border-opacity-25 h-100">
              <div class="small text-secondary">Detected Category</div>
              <div class="fs-5 fw-bold text-white">${window.escapeHtml(r.detected_category_label || "None")}</div>
            </div>
          </div>
          <div class="col-sm-4">
            <div class="p-3 rounded-3 bg-dark bg-opacity-50 border border-secondary border-opacity-25 h-100">
              <div class="small text-secondary">${scoreLabel}</div>
              <div class="fs-5 fw-bold text-info">${scorePct}%</div>
            </div>
          </div>
          <div class="col-sm-4">
            <div class="p-3 rounded-3 bg-dark bg-opacity-50 border border-secondary border-opacity-25 h-100">
              <div class="small text-secondary">Suggested Severity</div>
              <div class="mt-1"><span class="badge badge-severity-${window.escapeHtml(r.suggested_severity || "low")} px-3 py-2 text-uppercase">${window.escapeHtml(r.suggested_severity || "low")}</span></div>
            </div>
          </div>
        </div>

        ${breakdownHtml ? `<div class="mb-3"><h6 class="text-secondary small text-uppercase fw-bold mb-2">${isDemo ? "Heuristic Visual Indicator Breakdown (Not Trained Probabilities)" : "Class Probabilities"}</h6>${breakdownHtml}</div>` : ""}

        ${
          boxesRows
            ? `<div class="table-responsive mb-3">
                <table class="table rs-table table-sm align-middle">
                  <thead><tr><th>Region</th><th>Category</th><th>Score</th><th>Area</th><th>Normalized Box [x1,y1,x2,y2]</th></tr></thead>
                  <tbody>${boxesRows}</tbody>
                </table>
              </div>`
            : ""
        }

        <div class="rs-safety-banner mb-3">
          <i class="bi bi-exclamation-triangle-fill text-warning me-2"></i>
          ${window.escapeHtml(r.disclaimer)}
        </div>

        ${
          showReportBtn
            ? `<a href="${reportLink}" class="btn btn-cyan"><i class="bi bi-flag-fill me-2"></i>Submit Hazard Report With This Result</a>`
            : `<div class="small text-success"><i class="bi bi-check-circle me-1"></i>Category and suggested severity applied to the report form below.</div>`
        }
      </div>`;
    resultBox.classList.remove("d-none");
  }
});
