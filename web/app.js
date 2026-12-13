(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const DEFAULT_DROP_TITLE = "Select or drop an MRI image";
  const DEFAULT_DROP_HINT = "JPEG or PNG axial slice — resized to 224 × 224 px";
  const state = { currentFile: null, currentSampleClass: null, viewMode: "overlay", opacity: 0.45, busy: false };

  function setFeedback(text, kind = "idle") {
    const el = $("feedback-line");
    el.textContent = text;
    el.dataset.state = kind;
  }

  function setBusy(isBusy, activeLabel = null) {
    state.busy = isBusy;
    const hasInput = Boolean(state.currentFile || state.currentSampleClass);
    $("dropzone").dataset.state = isBusy ? "loading" : "default";
    $("rerun-btn").disabled = isBusy || !hasInput;
    $("download-pdf-btn").disabled = isBusy || !hasInput;
    $("samples-grid").querySelectorAll("button").forEach((b) => { b.disabled = isBusy; });
    if (isBusy && activeLabel) setFeedback(activeLabel, "loading");
  }

  function clearSampleSelection() {
    $("samples-grid").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  }

  function updateViewLayout() {
    const isSplit = state.viewMode === "side-by-side";
    const hasImage = !$("img-primary-base").hidden;
    $("scan-grid").dataset.view = state.viewMode;
    $("view-overlay-btn").setAttribute("aria-pressed", String(!isSplit));
    $("view-split-btn").setAttribute("aria-pressed", String(isSplit));
    $("secondary-frame").hidden = !isSplit || !hasImage;
    $("img-primary-heat").hidden = isSplit || !hasImage;
    $("img-primary-heat").style.opacity = isSplit ? "0" : String(state.opacity);
    $("caption-primary-left").textContent = isSplit ? "Original axial MRI" : "Axial MRI + Grad-CAM";
  }

  function buildScanFormData({ file = state.currentFile, sampleClass = state.currentSampleClass } = {}) {
    if (!file && !sampleClass) return null;
    const fd = new FormData();
    if (file) fd.append("file", file);
    else fd.append("sample_class", sampleClass);
    fd.append("alpha", String(state.opacity));
    return fd;
  }

  function renderProbabilities(probabilities, topClass) {
    const list = $("prob-list");
    list.innerHTML = "";
    Object.entries(probabilities)
      .sort((a, b) => b[1].prob - a[1].prob)
      .forEach(([clsKey, item]) => {
        const pct = Math.max(0, Math.min(100, item.prob * 100)).toFixed(1);
        const row = document.createElement("div");
        row.className = `prob-row${clsKey === topClass ? " is-top" : ""}`;
        row.innerHTML = `<div class="prob-row__meta"><span></span><span class="mono-num">${pct}%</span></div><div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div>`;
        row.querySelector("span").textContent = item.label;
        list.appendChild(row);
      });
  }

  function renderPrediction(data) {
    $("diagnosis-block").hidden = false;
    $("clear-btn").hidden = false;
    $("dropzone").dataset.state = "success";
    const stage = $("diag-stage");
    stage.textContent = data.display_label;
    stage.dataset.severity = data.predicted_class === "NonDemented" ? "healthy" : "impaired";
    $("diag-confidence").textContent = `${(data.confidence * 100).toFixed(2)}%`;

    renderProbabilities(data.probabilities, data.predicted_class);
    $("empty-primary").hidden = true;
    $("img-primary-base").src = data.original_data_url;
    $("img-primary-base").hidden = false;
    $("img-primary-heat").src = data.heatmap_only_data_url;
    $("img-secondary-heat").src = data.overlay_data_url;
    $("img-secondary-heat").hidden = false;
    $("caption-primary-right").textContent = `${data.image_width} × ${data.image_height} px`;
    $("tel-latency").textContent = `${data.inference_ms.toFixed(1)} ms`;

    updateViewLayout();
    setFeedback("", "idle");
  }

  async function runPrediction(target = {}) {
    const body = buildScanFormData(target);
    if (state.busy || !body) return;
    setBusy(true, "Running ResNet34 forward pass and Grad-CAM…");
    try {
      const res = await fetch("/api/predict", { method: "POST", body });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.detail || "The server could not process this image.");
      renderPrediction(payload);
    } catch (err) {
      $("dropzone").dataset.state = "error";
      setFeedback(`Scan failed: ${err.message} Upload a valid JPEG or PNG MRI slice and try again.`, "error");
    } finally {
      setBusy(false);
    }
  }

  async function downloadPdfReport() {
    const body = buildScanFormData();
    const btn = $("download-pdf-btn");
    if (state.busy || !body) return;
    btn.dataset.state = "loading";
    btn.textContent = "Exporting…";
    setBusy(true);
    try {
      const res = await fetch("/api/report", { method: "POST", body });
      if (!res.ok) {
        const errPayload = await res.json().catch(() => ({}));
        throw new Error(errPayload.detail || "PDF generation failed.");
      }
      const url = URL.createObjectURL(await res.blob());
      const link = Object.assign(document.createElement("a"), { href: url, download: "alzheimer_mri_report.pdf" });
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      btn.dataset.state = "success";
      setFeedback("", "idle");
    } catch (err) {
      btn.dataset.state = "error";
      setFeedback(`PDF export failed: ${err.message} Run the scan again and retry.`, "error");
    } finally {
      btn.textContent = "Export PDF";
      setBusy(false);
    }
  }

  function handleSelectedFile(file) {
    if (!file) return;
    if (!["image/jpeg", "image/png"].includes(file.type) && !/\.(jpe?g|png)$/i.test(file.name)) {
      $("dropzone").dataset.state = "error";
      setFeedback("Unsupported file type. Only JPEG and PNG axial MRI images are supported.", "error");
      return;
    }
    state.currentFile = file;
    state.currentSampleClass = null;
    $("dropzone-title").textContent = file.name;
    $("dropzone-hint").textContent = `${(file.size / 1024).toFixed(1)} KB · ready`;
    clearSampleSelection();
    runPrediction({ file, sampleClass: null });
  }

  function resetWorkbench() {
    state.currentFile = null;
    state.currentSampleClass = null;
    $("mri-file-input").value = "";
    $("dropzone").dataset.state = "default";
    $("dropzone-title").textContent = DEFAULT_DROP_TITLE;
    $("dropzone-hint").textContent = DEFAULT_DROP_HINT;
    $("download-pdf-btn").removeAttribute("data-state");
    clearSampleSelection();

    ["diagnosis-block", "clear-btn", "img-primary-base", "img-primary-heat", "img-secondary-heat", "secondary-frame"]
      .forEach((id) => { $(id).hidden = true; });
    $("empty-primary").hidden = false;
    $("tel-latency").textContent = "—";
    $("caption-primary-right").textContent = "layer4[-1]";
    setFeedback("", "idle");
    updateViewLayout();
  }

  async function loadInitialState() {
    try {
      const [status, samples] = await Promise.all([
        fetch("/api/status").then((r) => r.json()),
        fetch("/api/samples").then((r) => r.json()),
      ]);
      const isTrained = status.model_mode === "trained";
      $("model-status-pill").dataset.mode = status.model_mode;
      $("model-status-text").textContent = isTrained ? `Trained · ${(status.val_acc * 100).toFixed(1)}% val` : "Preview · untrained weights";
      $("preview-notice").hidden = isTrained;
      $("tel-arch").textContent = status.arch;
      $("tel-device").textContent = status.device.toUpperCase();
      $("tel-valacc").textContent = isTrained ? `${(status.val_acc * 100).toFixed(2)}%` : "Pending";
      if (status.total_params) $("spec-params").textContent = `torchvision.models.resnet34 (${status.total_params.toLocaleString()} params)`;
      if (status.dataset_counts) {
        Object.entries(status.dataset_counts).forEach(([cls, count]) => {
          const cell = document.querySelector(`[data-cls="${cls}"]`);
          if (cell) cell.textContent = `${count.toLocaleString()} scans`;
        });
      }

      const grid = $("samples-grid");
      grid.innerHTML = "";
      if (samples.items?.length) {
        samples.items.forEach((item) => {
          const btn = Object.assign(document.createElement("button"), {
            type: "button", className: "btn btn--sample", textContent: item.display_label,
          });
          btn.setAttribute("aria-pressed", "false");
          btn.dataset.sampleClass = item.class_name;
          btn.addEventListener("click", () => {
            state.currentFile = null;
            state.currentSampleClass = item.class_name;
            $("mri-file-input").value = "";
            $("dropzone-title").textContent = `Sample: ${item.filename}`;
            $("dropzone-hint").textContent = `${item.display_label} preset from dataset/`;
            clearSampleSelection();
            btn.setAttribute("aria-pressed", "true");
            runPrediction({ file: null, sampleClass: item.class_name });
          });
          grid.appendChild(btn);
        });
      } else {
        grid.innerHTML = '<span class="samples__label">No dataset/ samples found — upload a scan above.</span>';
      }
    } catch {
      $("model-status-text").textContent = "Backend unreachable";
      setFeedback("Could not load model status. Start the FastAPI server and reload.", "error");
    }
  }

  $("mri-file-input").addEventListener("change", (e) => handleSelectedFile(e.target.files?.[0]));
  $("dropzone").addEventListener("dragover", (e) => { e.preventDefault(); $("dropzone").classList.add("is-dragover"); });
  $("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("is-dragover"));
  $("dropzone").addEventListener("drop", (e) => {
    e.preventDefault();
    $("dropzone").classList.remove("is-dragover");
    handleSelectedFile(e.dataTransfer?.files?.[0]);
  });
  $("view-overlay-btn").addEventListener("click", () => { state.viewMode = "overlay"; updateViewLayout(); });
  $("view-split-btn").addEventListener("click", () => { state.viewMode = "side-by-side"; updateViewLayout(); });
  $("heatmap-opacity").addEventListener("input", (e) => {
    const pct = Number(e.target.value);
    state.opacity = pct / 100;
    $("opacity-value").textContent = `${pct}%`;
    if (state.viewMode === "overlay") $("img-primary-heat").style.opacity = String(state.opacity);
  });
  $("rerun-btn").addEventListener("click", () => runPrediction());
  $("download-pdf-btn").addEventListener("click", downloadPdfReport);
  $("clear-btn").addEventListener("click", resetWorkbench);

  updateViewLayout();
  loadInitialState();
})();
