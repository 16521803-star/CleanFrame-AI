(() => {
  const state = {
    videoId: null,
    info: null,
    currentTime: 0,
    frameImg: null,
    regions: [], // [{x, y, w, h, label?, confidence?}]
    activeIndex: -1,
    scale: 1,
    dragging: null, // {type: 'move'|'create'|'resize', handle?, startX, startY, orig}
    pollTimer: null,
  };

  // DOM elements
  const uploadSection = document.getElementById("upload-section");
  const studioSection = document.getElementById("studio-section");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const btnBrowse = document.getElementById("btn-browse");
  const uploadLoading = document.getElementById("upload-loading");
  const uploadLoadingText = document.getElementById("upload-loading-text");
  const btnNewVideo = document.getElementById("btn-new-video");

  const metaFilename = document.getElementById("meta-filename");
  const metaBadge = document.getElementById("meta-badge");
  const detectBanner = document.getElementById("detect-banner");
  const detectBannerText = document.getElementById("detect-banner-text");

  const tabEdit = document.getElementById("tab-edit");
  const tabPreview = document.getElementById("tab-preview");
  const editorWrap = document.getElementById("editor-wrap");
  const previewWrap = document.getElementById("preview-wrap");
  const previewLoading = document.getElementById("preview-loading");
  const previewBefore = document.getElementById("preview-before");
  const previewAfter = document.getElementById("preview-after");
  const compareContainer = document.getElementById("compare-container");
  const compareBeforeWrap = document.getElementById("compare-before-wrap");
  const compareDivider = document.getElementById("compare-divider");

  const canvas = document.getElementById("frame-canvas");
  const ctx = canvas.getContext("2d");
  const timelineSlider = document.getElementById("timeline-slider");
  const timelineTime = document.getElementById("timeline-time");

  const detectProfile = document.getElementById("detect-profile");
  const detectSens = document.getElementById("detect-sensitivity");
  const sensVal = document.getElementById("sens-val");
  const detectCornerOnly = document.getElementById("detect-corner-only");
  const btnAutoDetect = document.getElementById("btn-auto-detect");

  const regionList = document.getElementById("region-list");
  const regionInputs = document.getElementById("region-inputs");
  const inpX = document.getElementById("inp-x");
  const inpY = document.getElementById("inp-y");
  const inpW = document.getElementById("inp-w");
  const inpH = document.getElementById("inp-h");

  const inpaintOptions = document.getElementById("inpaint-options");
  const optSmartMask = document.getElementById("opt-smart-mask");
  const optRadius = document.getElementById("opt-radius");
  const radiusVal = document.getElementById("radius-val");
  const optStripMeta = document.getElementById("opt-strip-meta");

  const btnPreviewFrame = document.getElementById("btn-preview-frame");
  const btnProcess = document.getElementById("btn-process");
  const progressBox = document.getElementById("progress-box");
  const progressMsg = document.getElementById("progress-msg");
  const progressPct = document.getElementById("progress-pct");
  const progressFill = document.getElementById("progress-fill");

  const resultCard = document.getElementById("result-card");
  const resultVideo = document.getElementById("result-video");
  const resultElapsed = document.getElementById("result-elapsed");
  const btnDownload = document.getElementById("btn-download");
  const btnReprocess = document.getElementById("btn-reprocess");

  function getSelectedMode() {
    const checked = document.querySelector('input[name="mode"]:checked');
    return checked ? checked.value : "delogo";
  }

  function clampRegion(r) {
    if (!state.info) return r;
    const W = state.info.width;
    const H = state.info.height;
    const x = Math.max(0, Math.min(Math.round(r.x), W - 8));
    const y = Math.max(0, Math.min(Math.round(r.y), H - 8));
    const w = Math.max(8, Math.min(Math.round(r.w), W - x));
    const h = Math.max(8, Math.min(Math.round(r.h), H - y));
    return { ...r, x, y, w, h };
  }

  // ---------- Upload ----------
  btnBrowse.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleFileUpload(fileInput.files[0]);
    }
  });

  btnNewVideo.addEventListener("click", () => {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.videoId = null;
    state.regions = [];
    state.activeIndex = -1;
    fileInput.value = "";
    studioSection.classList.add("hidden");
    btnNewVideo.classList.add("hidden");
    resultCard.classList.add("hidden");
    progressBox.classList.add("hidden");
    uploadSection.classList.remove("hidden");
    dropzone.classList.remove("hidden");
    uploadLoading.classList.add("hidden");
  });

  async function handleFileUpload(file) {
    dropzone.classList.add("hidden");
    uploadLoading.classList.remove("hidden");
    uploadLoadingText.textContent = "Đang tải video & tự động quét nhận dạng watermark...";

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch("/api/upload?auto_detect=true", {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Tải lên thất bại." }));
        throw new Error(err.detail || "Tải lên thất bại.");
      }
      const data = await res.json();
      state.videoId = data.video_id;
      state.info = data.info;
      state.currentTime = Math.min(0.5, Math.max(0, (data.info.duration || 0) * 0.1));

      metaFilename.textContent = data.filename;
      metaBadge.textContent = `${data.info.width}×${data.info.height} • ${Math.round(data.info.fps)}fps • ${data.info.duration.toFixed(1)}s`;

      timelineSlider.max = Math.max(0.1, data.info.duration || 0.1).toFixed(1);
      timelineSlider.value = state.currentTime.toFixed(1);
      timelineTime.textContent = `${state.currentTime.toFixed(1)}s / ${(data.info.duration || 0).toFixed(1)}s`;

      if (data.detected && data.detected.length > 0) {
        state.regions = data.detected.map((d) => clampRegion(d));
        state.activeIndex = 0;
        const top = data.detected[0];
        showDetectBanner(
          `✨ Đã tự động nhận dạng ${data.detected.length} vùng watermark (${top.label}, độ tin cậy ${Math.round(top.confidence * 100)}%). Anh có thể kéo chỉnh lại nếu cần.`,
          false
        );
      } else {
        // Default to Meta AI bottom-right preset so user has an immediate box
        applyPreset("br", true);
        showDetectBanner(
          "Không tìm thấy watermark tĩnh nổi bật — đã đặt sẵn khung mẫu Meta AI (Góc dưới phải). Anh có thể kéo chỉnh hoặc tăng Độ nhạy rồi quét lại.",
          true
        );
      }

      uploadSection.classList.add("hidden");
      studioSection.classList.remove("hidden");
      btnNewVideo.classList.remove("hidden");
      resultCard.classList.add("hidden");
      progressBox.classList.add("hidden");
      switchTab("edit");

      await loadFrame(state.currentTime);
      renderRegionList();
      syncCoordInputs();
    } catch (err) {
      alert(err.message);
      dropzone.classList.remove("hidden");
      uploadLoading.classList.add("hidden");
    }
  }

  function showDetectBanner(msg, isWarn) {
    detectBanner.classList.remove("hidden", "warn");
    if (isWarn) detectBanner.classList.add("warn");
    detectBannerText.textContent = msg;
  }

  // ---------- Frame & Canvas Rendering ----------
  async function loadFrame(t) {
    if (!state.videoId) return;
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        state.frameImg = img;
        setupCanvasSize();
        drawCanvas();
        resolve();
      };
      img.onerror = () => resolve();
      img.src = `/api/frame/${state.videoId}?t=${encodeURIComponent(t.toFixed(2))}&_=${Date.now()}`;
    });
  }

  function setupCanvasSize() {
    if (!state.info) return;
    const maxW = Math.min(editorWrap.clientWidth - 2 || 820, 900);
    const maxH = Math.round(window.innerHeight * 0.62);
    const scale = Math.min(maxW / state.info.width, maxH / state.info.height, 1);
    state.scale = scale > 0 ? scale : 1;
    canvas.width = Math.round(state.info.width * state.scale);
    canvas.height = Math.round(state.info.height * state.scale);
  }

  window.addEventListener("resize", () => {
    if (state.frameImg) {
      setupCanvasSize();
      drawCanvas();
    }
  });

  function isRegionActiveAt(r, t) {
    if (r.start_t != null && t < r.start_t - 0.01) return false;
    if (r.end_t != null && t > r.end_t + 0.01) return false;
    return true;
  }

  function serializeRegions() {
    return state.regions.map((r) => ({
      x: r.x,
      y: r.y,
      w: r.w,
      h: r.h,
      start_t: r.start_t ?? null,
      end_t: r.end_t ?? null,
      template_match: Boolean(r.template_match),
      tmpl_x: r.tmpl_x ?? null,
      tmpl_y: r.tmpl_y ?? null,
      tmpl_w: r.tmpl_w ?? null,
      tmpl_h: r.tmpl_h ?? null,
    }));
  }

  function drawCanvas() {
    if (!state.frameImg) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(state.frameImg, 0, 0, canvas.width, canvas.height);

    const s = state.scale;
    state.regions.forEach((r, idx) => {
      const x = r.x * s;
      const y = r.y * s;
      const w = r.w * s;
      const h = r.h * s;
      const isSelected = idx === state.activeIndex;
      const isActiveNow = isRegionActiveAt(r, state.currentTime);

      ctx.save();
      if (!isActiveNow) {
        ctx.setLineDash([5, 4]);
      }

      // Translucent fill
      if (isActiveNow) {
        ctx.fillStyle = isSelected ? "rgba(59, 130, 246, 0.24)" : "rgba(16, 185, 129, 0.18)";
        ctx.strokeStyle = isSelected ? "#38bdf8" : "#34d399";
        ctx.lineWidth = isSelected ? 2.5 : 1.8;
      } else {
        ctx.fillStyle = "rgba(148, 163, 184, 0.08)";
        ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
        ctx.lineWidth = 1.2;
      }
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
      ctx.restore();

      // Label tag
      const tag = `#${idx + 1}`;
      ctx.fillStyle = isActiveNow ? (isSelected ? "#0284c7" : "#059669") : "#475569";
      ctx.fillRect(x, Math.max(0, y - 18), 28, 18);
      ctx.fillStyle = "#fff";
      ctx.font = "bold 11px Segoe UI, sans-serif";
      ctx.fillText(tag, x + 6, Math.max(13, y - 5));

      // Corner resize handles for selected box
      if (isSelected) {
        const handles = getHandlePoints(r);
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#0284c7";
        ctx.lineWidth = 2;
        for (const pt of Object.values(handles)) {
          ctx.beginPath();
          ctx.arc(pt.x * s, pt.y * s, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
    });
  }

  function getHandlePoints(r) {
    return {
      nw: { x: r.x, y: r.y },
      ne: { x: r.x + r.w, y: r.y },
      sw: { x: r.x, y: r.y + r.h },
      se: { x: r.x + r.w, y: r.y + r.h },
    };
  }

  function canvasEventToVideoCoords(e) {
    const rect = canvas.getBoundingClientRect();
    const cx = (e.clientX - rect.left) * (canvas.width / rect.width);
    const cy = (e.clientY - rect.top) * (canvas.height / rect.height);
    return { x: cx / state.scale, y: cy / state.scale };
  }

  function hitTest(vx, vy) {
    const tol = 10 / state.scale;
    // Check active box handles first
    if (state.activeIndex >= 0 && state.regions[state.activeIndex]) {
      const handles = getHandlePoints(state.regions[state.activeIndex]);
      for (const [name, pt] of Object.entries(handles)) {
        if (Math.hypot(vx - pt.x, vy - pt.y) <= tol) {
          return { type: "resize", index: state.activeIndex, handle: name };
        }
      }
    }
    // Check inside any box (top-most first)
    for (let i = state.regions.length - 1; i >= 0; i--) {
      const r = state.regions[i];
      if (vx >= r.x && vx <= r.x + r.w && vy >= r.y && vy <= r.y + r.h) {
        return { type: "move", index: i };
      }
    }
    return { type: "create" };
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (!state.info) return;
    canvas.setPointerCapture(e.pointerId);
    const { x, y } = canvasEventToVideoCoords(e);
    const hit = hitTest(x, y);

    if (hit.type === "resize") {
      state.dragging = {
        type: "resize",
        handle: hit.handle,
        startX: x,
        startY: y,
        orig: { ...state.regions[hit.index] },
      };
    } else if (hit.type === "move") {
      state.activeIndex = hit.index;
      state.dragging = {
        type: "move",
        startX: x,
        startY: y,
        orig: { ...state.regions[hit.index] },
      };
      renderRegionList();
      syncCoordInputs();
      drawCanvas();
    } else {
      // Draw a new box
      const newBox = clampRegion({ x, y, w: 12, h: 12, label: "Vùng tự chọn" });
      state.regions.push(newBox);
      state.activeIndex = state.regions.length - 1;
      state.dragging = {
        type: "create",
        startX: x,
        startY: y,
      };
      renderRegionList();
      syncCoordInputs();
      drawCanvas();
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!state.info) return;
    const { x, y } = canvasEventToVideoCoords(e);

    if (!state.dragging) {
      const hit = hitTest(x, y);
      if (hit.type === "resize") {
        canvas.style.cursor = hit.handle === "nw" || hit.handle === "se" ? "nwse-resize" : "nesw-resize";
      } else if (hit.type === "move") {
        canvas.style.cursor = "move";
      } else {
        canvas.style.cursor = "crosshair";
      }
      return;
    }

    const d = state.dragging;
    const idx = state.activeIndex;
    if (idx < 0) return;

    if (d.type === "move") {
      const dx = x - d.startX;
      const dy = y - d.startY;
      const nx = Math.max(0, Math.min(state.info.width - d.orig.w, Math.round(d.orig.x + dx)));
      const ny = Math.max(0, Math.min(state.info.height - d.orig.h, Math.round(d.orig.y + dy)));
      const ddx = nx - d.orig.x;
      const ddy = ny - d.orig.y;
      state.regions[idx] = {
        ...state.regions[idx],
        x: nx,
        y: ny,
        tmpl_x: d.orig.tmpl_x != null ? d.orig.tmpl_x + ddx : null,
        tmpl_y: d.orig.tmpl_y != null ? d.orig.tmpl_y + ddy : null,
      };
    } else if (d.type === "create") {
      const x0 = Math.min(d.startX, x);
      const y0 = Math.min(d.startY, y);
      const w = Math.abs(x - d.startX);
      const h = Math.abs(y - d.startY);
      state.regions[idx] = clampRegion({ ...state.regions[idx], x: x0, y: y0, w, h, template_match: false });
    } else if (d.type === "resize") {
      let { x: rx, y: ry, w: rw, h: rh } = d.orig;
      const x2 = rx + rw;
      const y2 = ry + rh;
      if (d.handle.includes("w")) rx = Math.min(x, x2 - 12);
      if (d.handle.includes("e")) rw = Math.max(12, x - rx);
      else rw = x2 - rx;
      if (d.handle.includes("n")) ry = Math.min(y, y2 - 12);
      if (d.handle.includes("s")) rh = Math.max(12, y - ry);
      else rh = y2 - ry;
      state.regions[idx] = clampRegion({ ...state.regions[idx], x: rx, y: ry, w: rw, h: rh, template_match: false });
    }

    syncCoordInputs();
    drawCanvas();
  });

  canvas.addEventListener("pointerup", () => {
    if (state.dragging) {
      // Drop tiny accidental clicks when creating
      if (state.dragging.type === "create" && state.activeIndex >= 0) {
        const r = state.regions[state.activeIndex];
        if (r.w < 16 && r.h < 16) {
          state.regions.splice(state.activeIndex, 1);
          state.activeIndex = state.regions.length - 1;
        }
      }
      state.dragging = null;
      renderRegionList();
      syncCoordInputs();
      drawCanvas();
    }
  });

  // ---------- Timeline ----------
  let scrubTimer = null;
  timelineSlider.addEventListener("input", () => {
    const t = parseFloat(timelineSlider.value);
    state.currentTime = t;
    timelineTime.textContent = `${t.toFixed(1)}s / ${(state.info?.duration || 0).toFixed(1)}s`;
    if (scrubTimer) clearTimeout(scrubTimer);
    scrubTimer = setTimeout(() => {
      loadFrame(t);
    }, 120);
  });

  // ---------- Auto Detect ----------
  detectSens.addEventListener("input", () => {
    sensVal.textContent = `${detectSens.value}%`;
  });

  btnAutoDetect.addEventListener("click", async () => {
    if (!state.videoId) return;
    btnAutoDetect.disabled = true;
    btnAutoDetect.textContent = "Đang quét khung hình...";
    try {
      const res = await fetch(`/api/detect/${state.videoId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sensitivity: parseInt(detectSens.value, 10) / 100,
          corner_only: detectCornerOnly.checked,
          profile: detectProfile ? detectProfile.value : "auto",
        }),
      });
      const data = await res.json();
      if (data.detected && data.detected.length > 0) {
        state.regions = data.detected.map((d) => clampRegion(d));
        state.activeIndex = 0;
        const top = data.detected[0];
        showDetectBanner(
          `✨ Tìm thấy ${data.detected.length} vùng watermark (${top.label}, độ tin cậy ${Math.round(top.confidence * 100)}%).`,
          false
        );
      } else {
        showDetectBanner(
          "Chưa nhận diện được watermark rõ ràng ở mức nhạy này. Thử tăng Độ nhạy hoặc bỏ chọn 'Ưu tiên 4 góc'.",
          true
        );
      }
      renderRegionList();
      syncCoordInputs();
      drawCanvas();
    } catch (err) {
      alert("Lỗi khi tự động nhận dạng: " + err.message);
    } finally {
      btnAutoDetect.disabled = false;
      btnAutoDetect.textContent = "✨ Tự động quét lại Watermark";
    }
  });

  // ---------- Presets & Region Inputs ----------
  function applyPreset(code, replaceAll = false) {
    if (!state.info) return;
    const W = state.info.width;
    const H = state.info.height;
    // Meta AI logo is typically ~20% width x ~6.5% height near corner
    const bw = Math.round(W * (W > H ? 0.16 : 0.27));
    const bh = Math.round(H * (W > H ? 0.09 : 0.06));
    const padX = Math.round(W * 0.025);
    const padY = Math.round(H * 0.025);

    let x = W - bw - padX;
    let y = H - bh - padY;
    let label = "Meta AI (Dưới phải)";

    if (code === "bl") {
      x = padX;
      y = H - bh - padY;
      label = "Góc dưới trái";
    } else if (code === "tr") {
      x = W - bw - padX;
      y = padY;
      label = "Góc trên phải";
    } else if (code === "tl") {
      x = padX;
      y = padY;
      label = "Góc trên trái";
    } else if (code === "sub") {
      x = Math.round(W * 0.08);
      y = Math.round(H * 0.82);
      const sw = Math.round(W * 0.84);
      const sh = Math.round(H * 0.10);
      const subBox = clampRegion({ x, y, w: sw, h: sh, label: "Phụ đề tĩnh (Dưới)" });
      if (replaceAll || state.regions.length === 0) {
        state.regions = [subBox];
        state.activeIndex = 0;
      } else if (state.activeIndex >= 0) {
        state.regions[state.activeIndex] = subBox;
      } else {
        state.regions.push(subBox);
        state.activeIndex = state.regions.length - 1;
      }
      renderRegionList();
      syncCoordInputs();
      drawCanvas();
      return;
    }

    const box = clampRegion({ x, y, w: bw, h: bh, label });
    if (replaceAll || state.regions.length === 0) {
      state.regions = [box];
      state.activeIndex = 0;
    } else if (state.activeIndex >= 0) {
      state.regions[state.activeIndex] = box;
    } else {
      state.regions.push(box);
      state.activeIndex = state.regions.length - 1;
    }
    renderRegionList();
    syncCoordInputs();
    drawCanvas();
  }

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset, false));
  });

  function renderRegionList() {
    regionList.innerHTML = "";
    if (state.regions.length === 0) {
      regionList.innerHTML = '<div style="font-size:0.8rem;color:var(--muted);">Chưa có vùng chọn — kéo chuột trên ảnh để vẽ khung.</div>';
      regionInputs.classList.add("hidden");
      return;
    }
    regionInputs.classList.remove("hidden");

    state.regions.forEach((r, idx) => {
      const div = document.createElement("div");
      div.className = "region-item" + (idx === state.activeIndex ? " active" : "");
      const title = r.label ? `#${idx + 1} ${r.label}` : `Vùng #${idx + 1}`;
      div.innerHTML = `
        <span><strong>${title}</strong> <span class="mono" style="color:var(--muted)">(${r.w}×${r.h})</span></span>
        <button class="region-del" title="Xóa vùng này">✕</button>
      `;
      div.addEventListener("click", () => {
        state.activeIndex = idx;
        renderRegionList();
        syncCoordInputs();
        // Jump timeline to the middle of this segment if it's time-bounded
        if (r.start_t != null && r.end_t != null && !isRegionActiveAt(r, state.currentTime)) {
          const mid = Math.min(state.info?.duration || r.end_t, (r.start_t + r.end_t) / 2);
          state.currentTime = mid;
          timelineSlider.value = mid.toFixed(1);
          timelineTime.textContent = `${mid.toFixed(1)}s / ${(state.info?.duration || 0).toFixed(1)}s`;
          loadFrame(mid);
        } else {
          drawCanvas();
        }
      });
      div.querySelector(".region-del").addEventListener("click", (e) => {
        e.stopPropagation();
        state.regions.splice(idx, 1);
        state.activeIndex = Math.min(state.activeIndex, state.regions.length - 1);
        renderRegionList();
        syncCoordInputs();
        drawCanvas();
      });
      regionList.appendChild(div);
    });
  }

  function syncCoordInputs() {
    const r = state.regions[state.activeIndex];
    if (!r) {
      regionInputs.classList.add("hidden");
      return;
    }
    regionInputs.classList.remove("hidden");
    inpX.value = r.x;
    inpY.value = r.y;
    inpW.value = r.w;
    inpH.value = r.h;
  }

  [inpX, inpY, inpW, inpH].forEach((inp) => {
    inp.addEventListener("input", () => {
      if (state.activeIndex < 0) return;
      const cur = state.regions[state.activeIndex];
      state.regions[state.activeIndex] = clampRegion({
        ...cur,
        x: parseInt(inpX.value, 10) || 0,
        y: parseInt(inpY.value, 10) || 0,
        w: parseInt(inpW.value, 10) || 16,
        h: parseInt(inpH.value, 10) || 16,
      });
      drawCanvas();
    });
  });

  // ---------- Mode Options ----------
  document.querySelectorAll('input[name="mode"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      const m = getSelectedMode();
      inpaintOptions.classList.toggle("hidden", !m.startsWith("inpaint"));
    });
  });

  optRadius.addEventListener("input", () => {
    radiusVal.textContent = `${optRadius.value}px`;
  });

  // ---------- Tabs & Before/After Preview ----------
  function switchTab(tab) {
    if (tab === "edit") {
      tabEdit.classList.add("active");
      tabPreview.classList.remove("active");
      editorWrap.classList.remove("hidden");
      previewWrap.classList.add("hidden");
    } else {
      tabEdit.classList.remove("active");
      tabPreview.classList.add("active");
      editorWrap.classList.add("hidden");
      previewWrap.classList.remove("hidden");
    }
  }

  tabEdit.addEventListener("click", () => switchTab("edit"));
  tabPreview.addEventListener("click", () => runFramePreview());
  btnPreviewFrame.addEventListener("click", () => runFramePreview());

  async function runFramePreview() {
    if (!state.videoId || state.regions.length === 0) {
      alert("Vui lòng chọn ít nhất 1 vùng watermark trước khi xem trước.");
      return;
    }
    switchTab("preview");
    previewLoading.classList.remove("hidden");

    const mode = getSelectedMode();
    previewBefore.src = `/api/frame/${state.videoId}?t=${encodeURIComponent(state.currentTime.toFixed(2))}`;

    try {
      const res = await fetch(`/api/preview/${state.videoId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          time_sec: state.currentTime,
          regions: serializeRegions(),
          mode,
          smart_mask: optSmartMask.checked,
          inpaint_radius: parseInt(optRadius.value, 10),
        }),
      });
      if (!res.ok) throw new Error("Không tạo được ảnh xem trước.");
      const blob = await res.blob();
      previewAfter.src = URL.createObjectURL(blob);

      // For crop mode, dimensions change so hide split slider overlay
      const isCrop = mode === "crop";
      compareBeforeWrap.classList.toggle("hidden", isCrop);
      compareDivider.classList.toggle("hidden", isCrop);
      document.querySelector(".label-before").classList.toggle("hidden", isCrop);
      setCompareSplit(50);
    } catch (err) {
      alert(err.message);
      switchTab("edit");
    } finally {
      previewLoading.classList.add("hidden");
    }
  }

  function setCompareSplit(pct) {
    const p = Math.max(0, Math.min(100, pct));
    compareBeforeWrap.style.width = `${p}%`;
    compareDivider.style.left = `${p}%`;
  }

  let comparing = false;
  compareContainer.addEventListener("pointerdown", (e) => {
    comparing = true;
    compareContainer.setPointerCapture(e.pointerId);
    updateCompareFromPointer(e);
  });
  compareContainer.addEventListener("pointermove", (e) => {
    if (comparing) updateCompareFromPointer(e);
  });
  compareContainer.addEventListener("pointerup", () => {
    comparing = false;
  });

  function updateCompareFromPointer(e) {
    const rect = compareContainer.getBoundingClientRect();
    const pct = ((e.clientX - rect.left) / rect.width) * 100;
    setCompareSplit(pct);
  }

  // ---------- Process Full Video ----------
  btnProcess.addEventListener("click", async () => {
    if (!state.videoId || state.regions.length === 0) {
      alert("Vui lòng chọn ít nhất 1 vùng watermark để xóa.");
      return;
    }

    btnProcess.disabled = true;
    resultCard.classList.add("hidden");
    progressBox.classList.remove("hidden");
    progressFill.style.width = "4%";
    progressPct.textContent = "0%";
    progressMsg.textContent = "Đang gửi yêu cầu xử lý...";

    try {
      const res = await fetch(`/api/process/${state.videoId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          regions: serializeRegions(),
          mode: getSelectedMode(),
          smart_mask: optSmartMask.checked,
          inpaint_radius: parseInt(optRadius.value, 10),
          strip_metadata: optStripMeta.checked,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Lỗi khởi tạo xử lý." }));
        throw new Error(err.detail || "Lỗi khởi tạo xử lý.");
      }
      const { job_id } = await res.json();
      pollJob(job_id);
    } catch (err) {
      alert(err.message);
      btnProcess.disabled = false;
      progressBox.classList.add("hidden");
    }
  });

  function pollJob(jobId) {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/api/status/${jobId}`);
        const job = await res.json();
        progressFill.style.width = `${Math.max(4, job.progress)}%`;
        progressPct.textContent = `${Math.round(job.progress)}%`;
        progressMsg.textContent = job.message || "Đang xử lý...";

        if (job.status === "done") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          btnProcess.disabled = false;

          resultElapsed.textContent = `Xong trong ${job.elapsed}s`;
          resultVideo.src = `${job.stream_url}?_=${Date.now()}`;
          btnDownload.href = job.download_url;
          btnDownload.setAttribute("download", job.output_name);
          resultCard.classList.remove("hidden");
          resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
        } else if (job.status === "error") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          btnProcess.disabled = false;
          alert(job.error || "Xử lý video thất bại.");
        }
      } catch (err) {
        // Keep polling transiently
      }
    }, 500);
  }

  btnReprocess.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  // ==================== NAVIGATION & BATCH MODE ====================
  const navSingle = document.getElementById("nav-single");
  const navBatch = document.getElementById("nav-batch");
  const batchSection = document.getElementById("batch-section");

  const batchDropzone = document.getElementById("batch-dropzone");
  const batchFileInput = document.getElementById("batch-file-input");
  const btnBatchAdd = document.getElementById("btn-batch-add");
  const btnBatchClear = document.getElementById("btn-batch-clear");
  const batchList = document.getElementById("batch-list");
  const batchSummary = document.getElementById("batch-summary");
  const batchSummaryText = document.getElementById("batch-summary-text");
  const batchSummaryElapsed = document.getElementById("batch-summary-elapsed");
  const batchSummaryFill = document.getElementById("batch-summary-fill");

  const batchOutputDir = document.getElementById("batch-output-dir");
  const btnPickFolder = document.getElementById("btn-pick-folder");
  const btnOpenFolder = document.getElementById("btn-open-folder");
  const batchOverwrite = document.getElementById("batch-overwrite");
  const batchProfile = document.getElementById("batch-profile");
  const batchMode = document.getElementById("batch-mode");
  const batchSens = document.getElementById("batch-sensitivity");
  const batchSensVal = document.getElementById("batch-sens-val");
  const batchRadius = document.getElementById("batch-radius");
  const batchRadiusVal = document.getElementById("batch-radius-val");
  const batchSmartMask = document.getElementById("batch-smart-mask");
  const batchStripMeta = document.getElementById("batch-strip-meta");
  const btnBatchStart = document.getElementById("btn-batch-start");
  const btnBatchCancel = document.getElementById("btn-batch-cancel");

  const batchState = {
    items: [], // [{video_id, filename, info, status, progress, message, output_file}]
    batchId: null,
    pollTimer: null,
    running: false,
  };

  function switchAppMode(mode) {
    if (mode === "batch") {
      navBatch.classList.add("active");
      navSingle.classList.remove("active");
      uploadSection.classList.add("hidden");
      studioSection.classList.add("hidden");
      btnNewVideo.classList.add("hidden");
      batchSection.classList.remove("hidden");
      if (!batchOutputDir.value) {
        fetch("/api/default-output-dir")
          .then((r) => r.json())
          .then((d) => {
            if (d.path && !batchOutputDir.value) batchOutputDir.value = d.path;
          })
          .catch(() => {});
      }
    } else {
      navSingle.classList.add("active");
      navBatch.classList.remove("active");
      batchSection.classList.add("hidden");
      if (state.videoId) {
        studioSection.classList.remove("hidden");
        btnNewVideo.classList.remove("hidden");
      } else {
        uploadSection.classList.remove("hidden");
      }
    }
  }

  navSingle.addEventListener("click", () => switchAppMode("single"));
  navBatch.addEventListener("click", () => switchAppMode("batch"));

  batchSens.addEventListener("input", () => {
    batchSensVal.textContent = `${batchSens.value}%`;
  });
  batchRadius.addEventListener("input", () => {
    batchRadiusVal.textContent = `${batchRadius.value}px`;
  });

  // ==================== IN-BROWSER FOLDER PICKER MODAL ====================
  const folderModal = document.getElementById("folder-modal");
  const folderClose = document.getElementById("folder-close");
  const folderCancel = document.getElementById("folder-cancel");
  const folderSelectBtn = document.getElementById("folder-select-btn");
  const folderUpBtn = document.getElementById("folder-up");
  const folderNewBtn = document.getElementById("folder-new-btn");
  const folderCurrentPath = document.getElementById("folder-current-path");
  const folderShortcuts = document.getElementById("folder-shortcuts");
  const folderDrives = document.getElementById("folder-drives");
  const folderEntries = document.getElementById("folder-entries");

  let browsingPath = "";
  let browsingParent = "";

  async function loadFolderBrowser(targetPath) {
    const res = await fetch(`/api/browse-folders?path=${encodeURIComponent(targetPath || "")}`);
    if (!res.ok) return;
    const data = await res.json();
    browsingPath = data.current;
    browsingParent = data.parent;
    folderCurrentPath.value = data.current;
    folderUpBtn.disabled = !data.parent;

    folderShortcuts.innerHTML = "";
    (data.shortcuts || []).forEach((sc) => {
      const b = document.createElement("button");
      b.className = "folder-chip";
      b.textContent = sc.label;
      b.addEventListener("click", () => loadFolderBrowser(sc.path));
      folderShortcuts.appendChild(b);
    });

    folderDrives.innerHTML = "";
    (data.drives || []).forEach((drv) => {
      const b = document.createElement("button");
      b.className = "folder-chip";
      b.textContent = `💽 ${drv}`;
      b.addEventListener("click", () => loadFolderBrowser(drv));
      folderDrives.appendChild(b);
    });

    folderEntries.innerHTML = "";
    if (!data.folders || data.folders.length === 0) {
      folderEntries.innerHTML = '<div style="padding:14px;text-align:center;font-size:0.82rem;color:var(--muted);">Không có thư mục con nào. Anh có thể bấm "+ Mới" để tạo thư mục hoặc chọn ngay thư mục này.</div>';
    } else {
      data.folders.forEach((f) => {
        const row = document.createElement("div");
        row.className = "folder-row";
        row.innerHTML = `<span>📁</span><span>${f.name}</span>`;
        row.addEventListener("click", () => loadFolderBrowser(f.path));
        folderEntries.appendChild(row);
      });
    }
  }

  btnPickFolder.addEventListener("click", async () => {
    folderModal.classList.remove("hidden");
    await loadFolderBrowser(batchOutputDir.value.trim());
  });

  folderUpBtn.addEventListener("click", () => {
    if (browsingParent) loadFolderBrowser(browsingParent);
  });

  folderNewBtn.addEventListener("click", async () => {
    const name = prompt("Nhập tên thư mục mới:");
    if (!name || !name.trim()) return;
    const res = await fetch("/api/create-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ parent: browsingPath, name: name.trim() }),
    });
    if (res.ok) {
      const data = await res.json();
      await loadFolderBrowser(data.path);
    } else {
      const err = await res.json().catch(() => ({ detail: "Không tạo được thư mục." }));
      alert(err.detail);
    }
  });

  folderSelectBtn.addEventListener("click", () => {
    if (browsingPath) batchOutputDir.value = browsingPath;
    folderModal.classList.add("hidden");
  });

  folderClose.addEventListener("click", () => folderModal.classList.add("hidden"));
  folderCancel.addEventListener("click", () => folderModal.classList.add("hidden"));
  folderModal.addEventListener("click", (e) => {
    if (e.target === folderModal) folderModal.classList.add("hidden");
  });

  btnOpenFolder.addEventListener("click", async () => {
    const p = batchOutputDir.value.trim();
    if (!p) return alert("Vui lòng nhập hoặc chọn đường dẫn thư mục trước.");
    try {
      const res = await fetch("/api/open-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: p }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Thư mục chưa tồn tại." }));
        alert(err.detail);
      }
    } catch (err) {
      alert("Lỗi mở thư mục: " + err.message);
    }
  });

  btnBatchAdd.addEventListener("click", () => batchFileInput.click());
  batchDropzone.addEventListener("click", () => batchFileInput.click());
  batchDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    batchDropzone.classList.add("dragover");
  });
  batchDropzone.addEventListener("dragleave", () => batchDropzone.classList.remove("dragover"));
  batchDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    batchDropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      uploadBatchFiles(e.dataTransfer.files);
    }
  });
  batchFileInput.addEventListener("change", () => {
    if (batchFileInput.files && batchFileInput.files.length > 0) {
      uploadBatchFiles(batchFileInput.files);
      batchFileInput.value = "";
    }
  });

  btnBatchClear.addEventListener("click", () => {
    if (batchState.running) return;
    batchState.items = [];
    batchSummary.classList.add("hidden");
    renderBatchList();
  });

  async function uploadBatchFiles(fileList) {
    if (batchState.running) return;
    const form = new FormData();
    for (const f of fileList) {
      form.append("files", f);
    }
    btnBatchAdd.disabled = true;
    btnBatchStart.disabled = true;
    const origText = btnBatchAdd.textContent;
    btnBatchAdd.textContent = `Đang tải ${fileList.length} video...`;

    try {
      const res = await fetch("/api/batch/upload", { method: "POST", body: form });
      if (!res.ok) throw new Error("Tải danh sách video thất bại.");
      const data = await res.json();
      for (const up of data.uploaded || []) {
        batchState.items.push({
          video_id: up.video_id,
          filename: up.filename,
          info: up.info,
          status: "queued",
          progress: 0,
          message: "Sẵn sàng xử lý",
          output_file: null,
        });
      }
      if (data.errors && data.errors.length > 0) {
        alert("Một số file lỗi không thể đọc:\n" + data.errors.map((e) => `- ${e.filename}: ${e.error}`).join("\n"));
      }
      renderBatchList();
    } catch (err) {
      alert(err.message);
    } finally {
      btnBatchAdd.disabled = false;
      btnBatchAdd.textContent = origText;
      updateBatchButtons();
    }
  }

  function statusLabel(st) {
    switch (st) {
      case "queued": return "Chờ xử lý";
      case "detecting": return "Đang quét AI";
      case "processing": return "Đang xóa";
      case "done": return "✅ Hoàn tất";
      case "skipped": return "⚠️ Bỏ qua";
      case "error": return "❌ Lỗi";
      case "cancelled": return "Đã hủy";
      default: return st;
    }
  }

  function updateBatchButtons() {
    btnBatchStart.disabled = batchState.running || batchState.items.length === 0;
    btnBatchClear.disabled = batchState.running;
    btnBatchAdd.disabled = batchState.running;
    btnBatchCancel.classList.toggle("hidden", !batchState.running);
  }

  function renderBatchList() {
    batchList.innerHTML = "";
    if (batchState.items.length === 0) {
      batchList.innerHTML = '<div style="text-align:center;padding:18px;font-size:0.84rem;color:var(--muted);">Chưa có video nào trong hàng đợi.</div>';
      updateBatchButtons();
      return;
    }

    batchState.items.forEach((it, idx) => {
      const card = document.createElement("div");
      card.className = "batch-item";
      const meta = it.info ? `${it.info.width}×${it.info.height} • ${it.info.duration.toFixed(1)}s` : "";
      const showDel = !batchState.running;
      card.innerHTML = `
        <div class="batch-item-top">
          <div style="min-width:0;">
            <div class="batch-item-name" title="${it.filename}">${idx + 1}. ${it.filename}</div>
            <div class="batch-item-meta">${meta}</div>
          </div>
          <div style="display:flex;align-items:center;gap:6px;">
            <span class="status-pill ${it.status}">${statusLabel(it.status)}</span>
            ${showDel ? '<button class="region-del" title="Xóa khỏi hàng đợi">✕</button>' : ""}
          </div>
        </div>
        <div class="batch-item-msg">${it.message || ""}</div>
        <div class="progress-track">
          <div class="progress-fill" style="width:${Math.max(0, Math.min(100, it.progress || 0))}%"></div>
        </div>
      `;
      if (showDel) {
        card.querySelector(".region-del").addEventListener("click", () => {
          batchState.items.splice(idx, 1);
          renderBatchList();
        });
      }
      batchList.appendChild(card);
    });
    updateBatchButtons();
  }

  btnBatchStart.addEventListener("click", async () => {
    if (batchState.items.length === 0 || batchState.running) return;
    batchState.running = true;
    updateBatchButtons();
    batchSummary.classList.remove("hidden");
    batchSummaryText.textContent = `Đang khởi chạy ${batchState.items.length} video...`;
    batchSummaryFill.style.width = "2%";

    try {
      const res = await fetch("/api/batch/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_ids: batchState.items.map((i) => i.video_id),
          output_dir: batchOutputDir.value.trim(),
          mode: batchMode.value,
          profile: batchProfile ? batchProfile.value : "auto",
          sensitivity: parseInt(batchSens.value, 10) / 100,
          smart_mask: batchSmartMask.checked,
          inpaint_radius: parseInt(batchRadius.value, 10),
          strip_metadata: batchStripMeta.checked,
          overwrite: batchOverwrite.checked,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Không thể bắt đầu xử lý hàng loạt." }));
        throw new Error(err.detail);
      }
      const data = await res.json();
      batchState.batchId = data.batch_id;
      batchOutputDir.value = data.output_dir;
      pollBatch(data.batch_id);
    } catch (err) {
      alert(err.message);
      batchState.running = false;
      updateBatchButtons();
    }
  });

  btnBatchCancel.addEventListener("click", async () => {
    if (!batchState.batchId) return;
    btnBatchCancel.disabled = true;
    await fetch(`/api/batch/cancel/${batchState.batchId}`, { method: "POST" }).catch(() => {});
  });

  function pollBatch(batchId) {
    if (batchState.pollTimer) clearInterval(batchState.pollTimer);
    batchState.pollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/api/batch/status/${batchId}`);
        const b = await res.json();

        // Sync items
        const byId = new Map(b.items.map((x) => [x.video_id, x]));
        batchState.items.forEach((it) => {
          const upd = byId.get(it.video_id);
          if (upd) {
            it.status = upd.status;
            it.progress = upd.progress;
            it.message = upd.message;
            it.output_file = upd.output_file;
          }
        });

        const avgPct = b.items.reduce((acc, x) => acc + (x.progress || 0), 0) / Math.max(1, b.total);
        batchSummaryFill.style.width = `${Math.max(3, Math.round(avgPct))}%`;
        batchSummaryElapsed.textContent = `${b.elapsed}s`;
        batchSummaryText.textContent =
          b.status === "done"
            ? `✅ Hoàn tất ${b.succeeded}/${b.total} video (Bỏ qua: ${b.skipped}, Lỗi: ${b.failed})`
            : b.status === "cancelled"
            ? `⏹ Đã dừng (${b.succeeded}/${b.total} video hoàn tất)`
            : `Đang xử lý: ${b.completed}/${b.total} video xong...`;

        if (b.status === "done" || b.status === "cancelled") {
          clearInterval(batchState.pollTimer);
          batchState.pollTimer = null;
          batchState.running = false;
          btnBatchCancel.disabled = false;
        }
        renderBatchList();
      } catch (err) {
        // transient
      }
    }, 600);
  }

  // ==================== LAN QR MOBILE SHARE ====================
  const btnBatchQr = document.getElementById("btn-batch-qr");
  const btnSingleQr = document.getElementById("btn-single-qr");
  const qrModal = document.getElementById("qr-modal");
  const qrClose = document.getElementById("qr-close");
  const qrBox = document.getElementById("qr-box");
  const qrSubtitle = document.getElementById("qr-subtitle");
  const qrUrlInput = document.getElementById("qr-url-input");
  const qrCopyBtn = document.getElementById("qr-copy-btn");

  async function openQrModal(folderPath) {
    try {
      const res = await fetch("/api/lan-share", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: folderPath || "" }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Không tạo được mã QR." }));
        throw new Error(err.detail);
      }
      const data = await res.json();
      qrBox.innerHTML = data.qr_svg;
      qrUrlInput.value = data.url;
      qrSubtitle.textContent = `Thư mục: ${data.folder} (${data.file_count} video)`;
      qrModal.classList.remove("hidden");
    } catch (err) {
      alert(err.message);
    }
  }

  btnBatchQr.addEventListener("click", () => openQrModal(batchOutputDir.value.trim()));
  btnSingleQr.addEventListener("click", () => openQrModal(""));

  qrClose.addEventListener("click", () => qrModal.classList.add("hidden"));
  qrModal.addEventListener("click", (e) => {
    if (e.target === qrModal) qrModal.classList.add("hidden");
  });
  qrCopyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(qrUrlInput.value);
      qrCopyBtn.textContent = "Đã copy!";
      setTimeout(() => (qrCopyBtn.textContent = "Copy"), 1500);
    } catch {
      qrUrlInput.select();
      document.execCommand("copy");
    }
  });
})();
