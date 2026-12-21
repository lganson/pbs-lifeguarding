(() => {
  const qc = {
    fps: 30.0,
    tracks: [],
    activeTrackId: null,
    correctionMode: 1, // 1 = positive, 0 = negative
    pendingPoints: [],
  };

  function getEls() {
    return {
      video: document.getElementById("pbs-qc-video"),
      canvas: document.getElementById("pbs-qc-canvas"),
      status: document.getElementById("pbs-qc-status"),
    };
  }

  function getRenderedRect(videoEl) {
    const rect = videoEl.getBoundingClientRect();
    const vw = videoEl.videoWidth || rect.width;
    const vh = videoEl.videoHeight || rect.height;
    if (!vw || !vh || !rect.width || !rect.height) {
      return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
    }
    const videoRatio = vw / vh;
    const boxRatio = rect.width / rect.height;
    let renderW = rect.width;
    let renderH = rect.height;
    let offsetX = 0;
    let offsetY = 0;
    if (videoRatio > boxRatio) {
      renderH = rect.width / videoRatio;
      offsetY = (rect.height - renderH) / 2;
    } else {
      renderW = rect.height * videoRatio;
      offsetX = (rect.width - renderW) / 2;
    }
    return { left: rect.left + offsetX, top: rect.top + offsetY, width: renderW, height: renderH };
  }

  function interpolateBox(keyframes, timeS) {
    if (!keyframes || keyframes.length === 0) return null;
    if (timeS <= keyframes[0].video_time_s) return keyframes[0];
    const last = keyframes[keyframes.length - 1];
    if (timeS >= last.video_time_s) return last;
    for (let i = 0; i < keyframes.length - 1; i++) {
      const a = keyframes[i];
      const b = keyframes[i + 1];
      if (a.video_time_s <= timeS && timeS <= b.video_time_s) {
        const span = Math.max(0.0001, b.video_time_s - a.video_time_s);
        const t = (timeS - a.video_time_s) / span;
        return {
          x_norm: a.x_norm + t * (b.x_norm - a.x_norm),
          y_norm: a.y_norm + t * (b.y_norm - a.y_norm),
          w_norm: a.w_norm + t * (b.w_norm - a.w_norm),
          h_norm: a.h_norm + t * (b.h_norm - a.h_norm),
          visible: a.visible && b.visible,
        };
      }
    }
    return last;
  }

  function drawOverlay() {
    const { video, canvas } = getEls();
    if (!video || !canvas) return;
    const cRect = canvas.getBoundingClientRect();
    canvas.width = cRect.width;
    canvas.height = cRect.height;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const vRect = getRenderedRect(video);
    const relLeft = vRect.left - cRect.left;
    const relTop = vRect.top - cRect.top;
    const now = video.currentTime || 0;

    for (const trk of qc.tracks) {
      const box = interpolateBox(trk.keyframes, now);
      if (!box || !box.visible) continue;
      const isSelected = trk.id === qc.activeTrackId;
      const x = relLeft + box.x_norm * vRect.width;
      const y = relTop + box.y_norm * vRect.height;
      const w = box.w_norm * vRect.width;
      const h = box.h_norm * vRect.height;

      ctx.lineWidth = isSelected ? 2.5 : 1.5;
      ctx.strokeStyle = isSelected ? "#facc15" : "#38bdf8";
      ctx.strokeRect(x, y, w, h);

      ctx.fillStyle = isSelected ? "rgba(250, 204, 21, 0.9)" : "rgba(56, 189, 248, 0.85)";
      const labelText = trk.label || `Track #${trk.id}`;
      ctx.font = "11px ui-monospace, monospace";
      const tw = ctx.measureText(labelText).width + 8;
      ctx.fillRect(x, Math.max(0, y - 16), tw, 16);
      ctx.fillStyle = "#09090b";
      ctx.fillText(labelText, x + 4, Math.max(12, y - 4));
    }

    const curFrame = Math.round(now * qc.fps);
    for (const pt of qc.pendingPoints) {
      if (Math.abs(pt.frame_idx - curFrame) > 3) continue;
      const px = relLeft + pt.x_norm * vRect.width;
      const py = relTop + pt.y_norm * vRect.height;
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 1 ? "#22c55e" : "#ef4444";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
  }

  function wireQcListeners() {
    const { video, canvas } = getEls();
    if (!video || !canvas || video.dataset.pbsQcWired === "1") return;
    video.dataset.pbsQcWired = "1";

    video.addEventListener("timeupdate", drawOverlay);
    video.addEventListener("seeked", drawOverlay);
    video.addEventListener("loadedmetadata", drawOverlay);
    window.addEventListener("resize", drawOverlay);

    canvas.addEventListener("click", (ev) => {
      if (!qc.activeTrackId) {
        const { status } = getEls();
        if (status) status.textContent = "Select or generate a track first.";
        return;
      }
      const vRect = getRenderedRect(video);
      if (
        ev.clientX < vRect.left ||
        ev.clientX > vRect.left + vRect.width ||
        ev.clientY < vRect.top ||
        ev.clientY > vRect.top + vRect.height
      ) {
        return;
      }
      const xNorm = Math.min(1, Math.max(0, (ev.clientX - vRect.left) / vRect.width));
      const yNorm = Math.min(1, Math.max(0, (ev.clientY - vRect.top) / vRect.height));
      const frameIdx = Math.max(0, Math.round((video.currentTime || 0) * qc.fps));
      const point = {
        frame_idx: frameIdx,
        x_norm: Number(xNorm.toFixed(4)),
        y_norm: Number(yNorm.toFixed(4)),
        label: qc.correctionMode,
      };
      qc.pendingPoints.push(point);
      drawOverlay();
      if (typeof window.emitEvent === "function") {
        window.emitEvent("pbs-qc-point", point);
      }
      const { status } = getEls();
      if (status) {
        const kind = point.label === 1 ? "+" : "-";
        status.textContent = `Queued ${kind} correction @ f${frameIdx} (${point.x_norm}, ${point.y_norm})`;
      }
    });
  }

  window.pbsTrackingQc = {
    configure(opts) {
      qc.fps = opts.fps || 30.0;
      qc.tracks = opts.tracks || [];
      qc.activeTrackId = opts.activeTrackId || null;
      qc.pendingPoints = opts.pendingPoints || [];
      wireQcListeners();
      drawOverlay();
    },
    setCorrectionMode(mode) {
      qc.correctionMode = mode ? 1 : 0;
    },
    setVideoSource(videoId) {
      const { video } = getEls();
      if (!video || !videoId) return;
      video.src = `/api/videos/${videoId}/stream`;
      video.load();
      drawOverlay();
    },
    stepFrame(deltaFrames) {
      const { video } = getEls();
      if (!video) return;
      const step = deltaFrames / Math.max(1.0, qc.fps);
      video.pause();
      video.currentTime = Math.max(0, (video.currentTime || 0) + step);
      drawOverlay();
    },
  };
})();
