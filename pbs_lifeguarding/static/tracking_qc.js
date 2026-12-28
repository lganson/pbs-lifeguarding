(() => {
  const qc = {
    fps: 30.0,
    tracks: [],
    activeTrackId: null,
    activeOnly: false,
    showBoxes: true,
    seedBox: null,
    toolMode: "box", // "box" | "seed" | "include" | "exclude"
    correctionMode: 1, // 1 = include (positive), 0 = exclude (negative)
    pendingPoints: [],
    drag: null, // { kind: "draw"|"move"|"resize"|"seed", handle, startX, startY, origBox, curBox }
  };

  function getEls() {
    return {
      video: document.getElementById("pbs-qc-video"),
      canvas: document.getElementById("pbs-qc-canvas"),
      status: document.getElementById("pbs-qc-status"),
    };
  }

  function setStatus(msg) {
    const { status } = getEls();
    if (status) status.textContent = msg;
  }

  function clampBox(x, y, w, h) {
    const wc = Math.max(0.01, Math.min(1.0, w));
    const hc = Math.max(0.01, Math.min(1.0, h));
    const xc = Math.max(0.0, Math.min(1.0 - wc, x));
    const yc = Math.max(0.0, Math.min(1.0 - hc, y));
    return {
      x_norm: Number(xc.toFixed(4)),
      y_norm: Number(yc.toFixed(4)),
      w_norm: Number(wc.toFixed(4)),
      h_norm: Number(hc.toFixed(4)),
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
    const EPS = 0.05;
    const first = keyframes[0];
    const last = keyframes[keyframes.length - 1];
    if (timeS < first.video_time_s - EPS || timeS > last.video_time_s + EPS) {
      return null;
    }
    if (timeS <= first.video_time_s) return first;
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

  function getActiveTrack() {
    if (!qc.activeTrackId) return null;
    return qc.tracks.find((t) => t.id === qc.activeTrackId) || null;
  }

  function getCorners(x, y, w, h) {
    return {
      nw: { x, y },
      ne: { x: x + w, y },
      sw: { x, y: y + h },
      se: { x: x + w, y: y + h },
    };
  }

  function hitTestCorner(px, py, x, y, w, h) {
    const corners = getCorners(x, y, w, h);
    for (const [name, c] of Object.entries(corners)) {
      if (Math.hypot(px - c.x, py - c.y) <= 10) {
        return name;
      }
    }
    return null;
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

    if (qc.showBoxes) {
      for (const trk of qc.tracks) {
        const isSelected = trk.id === qc.activeTrackId;
        if (qc.activeOnly && !isSelected) continue;
        let box =
          isSelected && qc.drag && qc.drag.kind !== "seed" && qc.drag.curBox
            ? qc.drag.curBox
            : interpolateBox(trk.keyframes, now);
        if (!box || box.visible === false) continue;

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

        if (isSelected && qc.toolMode === "box") {
          const corners = getCorners(x, y, w, h);
          for (const c of Object.values(corners)) {
            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = "#d97706";
            ctx.lineWidth = 2;
            ctx.fillRect(c.x - 5, c.y - 5, 10, 10);
            ctx.strokeRect(c.x - 5, c.y - 5, 10, 10);
          }
        }
      }
    }

    const curFrame = Math.round(now * qc.fps);
    const activeSeed =
      qc.drag && qc.drag.kind === "seed" && qc.drag.curBox
        ? { ...qc.drag.curBox, frame_idx: curFrame }
        : qc.seedBox;
    if (activeSeed) {
      const sx = relLeft + activeSeed.x_norm * vRect.width;
      const sy = relTop + activeSeed.y_norm * vRect.height;
      const sw = activeSeed.w_norm * vRect.width;
      const sh = activeSeed.h_norm * vRect.height;
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = "#22d3ee";
      ctx.strokeRect(sx, sy, sw, sh);
      ctx.restore();
      ctx.fillStyle = "rgba(34, 211, 238, 0.9)";
      ctx.font = "11px ui-monospace, monospace";
      const sLabel = `SEED @ f${activeSeed.frame_idx}`;
      const stw = ctx.measureText(sLabel).width + 8;
      ctx.fillRect(sx, Math.max(0, sy - 16), stw, 16);
      ctx.fillStyle = "#09090b";
      ctx.fillText(sLabel, sx + 4, Math.max(12, sy - 4));
    }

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

  function clientToNorm(ev, video) {
    const vRect = getRenderedRect(video);
    const nx = Math.min(1, Math.max(0, (ev.clientX - vRect.left) / Math.max(1, vRect.width)));
    const ny = Math.min(1, Math.max(0, (ev.clientY - vRect.top) / Math.max(1, vRect.height)));
    return { nx, ny, vRect };
  }

  function emitBoxUpdate(frameIdx, box, visible) {
    const payload = {
      frame_idx: frameIdx,
      x_norm: box.x_norm,
      y_norm: box.y_norm,
      w_norm: box.w_norm,
      h_norm: box.h_norm,
      visible: !!visible,
    };
    if (typeof window.emitEvent === "function") {
      window.emitEvent("pbs-qc-box-updated", payload);
    }
    const visText = payload.visible ? "VISIBLE" : "HIDDEN";
    setStatus(
      `Saved box @ f${frameIdx} (${payload.x_norm}, ${payload.y_norm}, ${payload.w_norm}x${payload.h_norm}) [${visText}]`
    );
  }

  function wireQcListeners() {
    const { video, canvas } = getEls();
    if (!video || !canvas || video.dataset.pbsQcWired === "1") return;
    video.dataset.pbsQcWired = "1";

    video.addEventListener("timeupdate", drawOverlay);
    video.addEventListener("seeked", drawOverlay);
    video.addEventListener("loadedmetadata", drawOverlay);
    window.addEventListener("resize", drawOverlay);

    canvas.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;
      const { nx, ny, vRect } = clientToNorm(ev, video);
      if (
        ev.clientX < vRect.left ||
        ev.clientX > vRect.left + vRect.width ||
        ev.clientY < vRect.top ||
        ev.clientY > vRect.top + vRect.height
      ) {
        return;
      }

      const trk = getActiveTrack();
      if (qc.toolMode === "seed" || (qc.toolMode === "box" && !trk)) {
        ev.preventDefault();
        video.pause();
        qc.drag = {
          kind: "seed",
          handle: null,
          startX: nx,
          startY: ny,
          origBox: null,
          curBox: { x_norm: nx, y_norm: ny, w_norm: 0.01, h_norm: 0.01, visible: true },
        };
        return;
      }

      if (!trk) {
        setStatus("Select or generate a track first.");
        return;
      }

      if (qc.toolMode !== "box") {
        const frameIdx = Math.max(0, Math.round((video.currentTime || 0) * qc.fps));
        const point = {
          frame_idx: frameIdx,
          x_norm: Number(nx.toFixed(4)),
          y_norm: Number(ny.toFixed(4)),
          label: qc.toolMode === "include" ? 1 : 0,
        };
        qc.pendingPoints.push(point);
        drawOverlay();
        if (typeof window.emitEvent === "function") {
          window.emitEvent("pbs-qc-point", point);
        }
        const kind = point.label === 1 ? "+ Include" : "- Exclude";
        setStatus(`Queued ${kind} point @ f${frameIdx} (${point.x_norm}, ${point.y_norm})`);
        return;
      }

      if (!qc.showBoxes) {
        setStatus("Boxes hidden — enable 'Show Boxes' to edit.");
        return;
      }

      ev.preventDefault();
      video.pause();
      const cRect = canvas.getBoundingClientRect();
      const px = ev.clientX - cRect.left;
      const py = ev.clientY - cRect.top;
      const relLeft = vRect.left - cRect.left;
      const relTop = vRect.top - cRect.top;
      const existing = interpolateBox(trk.keyframes, video.currentTime || 0);

      if (existing && existing.visible !== false) {
        const bx = relLeft + existing.x_norm * vRect.width;
        const by = relTop + existing.y_norm * vRect.height;
        const bw = existing.w_norm * vRect.width;
        const bh = existing.h_norm * vRect.height;
        const corner = hitTestCorner(px, py, bx, by, bw, bh);
        if (corner) {
          qc.drag = {
            kind: "resize",
            handle: corner,
            startX: nx,
            startY: ny,
            origBox: { ...existing },
            curBox: { ...existing, visible: true },
          };
          return;
        }
        if (px >= bx && px <= bx + bw && py >= by && py <= by + bh) {
          qc.drag = {
            kind: "move",
            handle: null,
            startX: nx,
            startY: ny,
            origBox: { ...existing },
            curBox: { ...existing, visible: true },
          };
          return;
        }
      }

      qc.drag = {
        kind: "draw",
        handle: null,
        startX: nx,
        startY: ny,
        origBox: null,
        curBox: { x_norm: nx, y_norm: ny, w_norm: 0.01, h_norm: 0.01, visible: true },
      };
    });

    window.addEventListener("mousemove", (ev) => {
      if (!qc.drag) return;
      const { nx, ny } = clientToNorm(ev, video);
      const d = qc.drag;
      if (d.kind === "draw" || d.kind === "seed") {
        const x = Math.min(d.startX, nx);
        const y = Math.min(d.startY, ny);
        const w = Math.abs(nx - d.startX);
        const h = Math.abs(ny - d.startY);
        d.curBox = { ...clampBox(x, y, w, h), visible: true };
      } else if (d.kind === "move" && d.origBox) {
        const dx = nx - d.startX;
        const dy = ny - d.startY;
        d.curBox = {
          ...clampBox(d.origBox.x_norm + dx, d.origBox.y_norm + dy, d.origBox.w_norm, d.origBox.h_norm),
          visible: true,
        };
      } else if (d.kind === "resize" && d.origBox) {
        let x1 = d.origBox.x_norm;
        let y1 = d.origBox.y_norm;
        let x2 = d.origBox.x_norm + d.origBox.w_norm;
        let y2 = d.origBox.y_norm + d.origBox.h_norm;
        if (d.handle.includes("w")) x1 = Math.min(x2 - 0.01, nx);
        if (d.handle.includes("e")) x2 = Math.max(x1 + 0.01, nx);
        if (d.handle.includes("n")) y1 = Math.min(y2 - 0.01, ny);
        if (d.handle.includes("s")) y2 = Math.max(y1 + 0.01, ny);
        d.curBox = { ...clampBox(x1, y1, x2 - x1, y2 - y1), visible: true };
      }
      drawOverlay();
    });

    window.addEventListener("mouseup", () => {
      if (!qc.drag) return;
      const d = qc.drag;
      qc.drag = null;
      if (!d.curBox) return;
      if ((d.kind === "draw" || d.kind === "seed") && d.curBox.w_norm < 0.015 && d.curBox.h_norm < 0.015) {
        drawOverlay();
        return;
      }
      const frameIdx = Math.max(0, Math.round((video.currentTime || 0) * qc.fps));
      const clamped = clampBox(d.curBox.x_norm, d.curBox.y_norm, d.curBox.w_norm, d.curBox.h_norm);
      if (d.kind === "seed") {
        qc.seedBox = { frame_idx: frameIdx, ...clamped };
        if (typeof window.emitEvent === "function") {
          window.emitEvent("pbs-qc-seed-drawn", qc.seedBox);
        }
        setStatus(
          `Seed box ready @ f${frameIdx} (${clamped.x_norm}, ${clamped.y_norm}, ${clamped.w_norm}x${clamped.h_norm})`
        );
      } else {
        emitBoxUpdate(frameIdx, clamped, true);
      }
      drawOverlay();
    });

    window.addEventListener("keydown", (ev) => {
      const tag = (ev.target && ev.target.tagName) || "";
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        (ev.target && ev.target.isContentEditable)
      ) {
        return;
      }
      if (ev.code === "Space") {
        ev.preventDefault();
        if (video.paused) {
          video.play().catch(() => {});
        } else {
          video.pause();
        }
      } else if (ev.code === "ArrowLeft") {
        ev.preventDefault();
        window.pbsTrackingQc.stepFrame(ev.shiftKey ? -10 : -1);
      } else if (ev.code === "ArrowRight") {
        ev.preventDefault();
        window.pbsTrackingQc.stepFrame(ev.shiftKey ? 10 : 1);
      } else if ((ev.key === "Delete" || ev.key === "Backspace") && qc.activeTrackId) {
        ev.preventDefault();
        const frameIdx = Math.max(0, Math.round((video.currentTime || 0) * qc.fps));
        if (typeof window.emitEvent === "function") {
          window.emitEvent("pbs-qc-delete-keyframe", { frame_idx: frameIdx });
        }
      }
    });
  }

  window.pbsTrackingQc = {
    configure(opts) {
      qc.fps = opts.fps || 30.0;
      qc.tracks = opts.tracks || [];
      qc.activeTrackId = opts.activeTrackId || null;
      qc.pendingPoints = opts.pendingPoints || [];
      if (typeof opts.activeOnly === "boolean") qc.activeOnly = opts.activeOnly;
      if (typeof opts.showBoxes === "boolean") qc.showBoxes = opts.showBoxes;
      if (opts.seedBox !== undefined) qc.seedBox = opts.seedBox;
      if (opts.toolMode) qc.toolMode = opts.toolMode;
      wireQcListeners();
      drawOverlay();
    },
    setActiveOnly(flag) {
      qc.activeOnly = !!flag;
      drawOverlay();
    },
    setShowBoxes(flag) {
      qc.showBoxes = !!flag;
      drawOverlay();
    },
    clearSeedBox() {
      qc.seedBox = null;
      drawOverlay();
    },
    setToolMode(mode) {
      qc.toolMode = mode || "box";
      qc.correctionMode = mode === "exclude" ? 0 : 1;
      drawOverlay();
    },
    setCorrectionMode(mode) {
      qc.correctionMode = mode ? 1 : 0;
      qc.toolMode = mode ? "include" : "exclude";
      drawOverlay();
    },
    toggleVisibility() {
      const { video } = getEls();
      const trk = getActiveTrack();
      if (!video || !trk) {
        setStatus("Select or generate a track first.");
        return;
      }
      const now = video.currentTime || 0;
      const frameIdx = Math.max(0, Math.round(now * qc.fps));
      const cur = interpolateBox(trk.keyframes, now) || {
        x_norm: 0.4,
        y_norm: 0.4,
        w_norm: 0.2,
        h_norm: 0.2,
        visible: true,
      };
      const nextVis = cur.visible === false;
      emitBoxUpdate(
        frameIdx,
        clampBox(cur.x_norm, cur.y_norm, cur.w_norm, cur.h_norm),
        nextVis
      );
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
    seekTo(timeS) {
      const { video } = getEls();
      if (!video) return;
      video.pause();
      video.currentTime = Math.max(0, Number(timeS) || 0);
      drawOverlay();
    },
  };
})();
