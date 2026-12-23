(() => {
  const state = {
    sessionId: null,
    allowPause: true,
    allowRewind: true,
    allowScrub: true,
    isLocked: false,
    isRecording: false,
    maxWatchedTime: 0,
    recordingStartMs: 0,
    telemetryBuffer: [],
    telemetryTimer: null,
    mediaRecorder: null,
    audioChunks: [],
    audioStream: null,
    recognition: null,
    utteranceStartRecMs: null,
    utteranceStartVideoS: null,
    markers: [],
    transcriptSegments: [],
  };

  function getElements() {
    return {
      video: document.getElementById("pbs-video"),
      canvas: document.getElementById("pbs-overlay-canvas"),
      status: document.getElementById("pbs-live-status"),
      transcriptFeed: document.getElementById("pbs-live-transcript"),
      transcriptInterim: document.getElementById("pbs-live-interim"),
    };
  }

  function setInterimTranscript(text) {
    const { transcriptInterim } = getElements();
    if (transcriptInterim) transcriptInterim.textContent = text || "";
  }

  function renderLiveTranscript(segments) {
    state.transcriptSegments = segments || [];
    const { transcriptFeed } = getElements();
    if (!transcriptFeed) return;
    transcriptFeed.innerHTML = "";
    if (state.transcriptSegments.length === 0) {
      const empty = document.createElement("div");
      empty.className = "text-xs text-zinc-500";
      empty.textContent = "Spoken commentary will appear here live while recording...";
      transcriptFeed.appendChild(empty);
      return;
    }
    for (const seg of state.transcriptSegments) {
      const row = document.createElement("div");
      row.className = "text-xs text-zinc-800 leading-relaxed";
      const ts = document.createElement("span");
      ts.className = "pbs-mono text-zinc-500 mr-2";
      const tVal = typeof seg.start_video_s === "number" ? seg.start_video_s.toFixed(1) : "0.0";
      ts.textContent = `[${tVal}s]`;
      const body = document.createElement("span");
      body.textContent = seg.text || "";
      row.appendChild(ts);
      row.appendChild(body);
      transcriptFeed.appendChild(row);
    }
    transcriptFeed.scrollTop = transcriptFeed.scrollHeight;
  }

  async function saveFinalUtterance(text, startVideoS, endVideoS, startRecMs, endRecMs) {
    const cleaned = (text || "").trim();
    if (!cleaned || !state.sessionId) return;
    const optimistic = {
      start_video_s: startVideoS,
      end_video_s: endVideoS,
      start_rec_ms: startRecMs,
      end_rec_ms: endRecMs,
      text: cleaned,
    };
    state.transcriptSegments.push(optimistic);
    renderLiveTranscript(state.transcriptSegments);

    try {
      const resp = await fetch(`/api/sessions/${state.sessionId}/transcripts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(optimistic),
      });
      if (resp.ok) {
        const saved = await resp.json();
        const idx = state.transcriptSegments.indexOf(optimistic);
        if (idx !== -1) {
          state.transcriptSegments[idx] = saved;
        }
        renderLiveTranscript(state.transcriptSegments);
        if (typeof window.emitEvent === "function") {
          window.emitEvent("pbs-transcript-saved", saved);
        }
      } else {
        console.warn("Failed to persist live transcript segment:", resp.status);
      }
    } catch (err) {
      console.error("Failed to persist live transcript segment", err);
    }
  }

  function startSpeechRecognition() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      setInterimTranscript(
        "Live speech preview unavailable in this browser; full audio is still recorded for ASR."
      );
      return;
    }
    const rec = new SpeechRec();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = "en-US";
    state.utteranceStartRecMs = null;
    state.utteranceStartVideoS = null;

    rec.onresult = (event) => {
      const { video } = getElements();
      const nowVideoS = Number(((video && video.currentTime) || 0).toFixed(3));
      const nowRecMs = getRecordingMs();
      if (state.utteranceStartRecMs === null) {
        state.utteranceStartRecMs = nowRecMs;
        state.utteranceStartVideoS = nowVideoS;
      }

      let interimText = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const transcript = (res[0] && res[0].transcript) || "";
        if (res.isFinal) {
          const sVideo = state.utteranceStartVideoS ?? nowVideoS;
          const sRec = state.utteranceStartRecMs ?? nowRecMs;
          state.utteranceStartRecMs = null;
          state.utteranceStartVideoS = null;
          saveFinalUtterance(
            transcript,
            sVideo,
            Math.max(sVideo, nowVideoS),
            sRec,
            Math.max(sRec, nowRecMs)
          );
        } else {
          interimText += transcript;
        }
      }
      setInterimTranscript(interimText.trim());
    };

    rec.onerror = (event) => {
      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        setInterimTranscript("Speech recognition blocked; full audio is still recorded for ASR.");
      }
    };

    rec.onend = () => {
      if (state.isRecording && state.recognition === rec) {
        try {
          rec.start();
        } catch (_err) {
          // Ignore restart race if already stopping
        }
      }
    };

    state.recognition = rec;
    try {
      rec.start();
      setInterimTranscript("Listening...");
    } catch (err) {
      console.warn("SpeechRecognition start failed:", err);
    }
  }

  function stopSpeechRecognition() {
    if (state.recognition) {
      const rec = state.recognition;
      state.recognition = null;
      try {
        rec.stop();
      } catch (_err) {
        // Ignore stop errors
      }
    }
    setInterimTranscript("");
  }

  function getRecordingMs() {
    return state.isRecording ? Math.max(0, Math.round(performance.now() - state.recordingStartMs)) : 0;
  }

  function updateStatus(msg) {
    const { status } = getElements();
    if (status) status.textContent = msg;
  }

  function getRenderedVideoRect(videoEl) {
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

  function drawMarkers() {
    const { video, canvas } = getElements();
    if (!video || !canvas) return;
    const cRect = canvas.getBoundingClientRect();
    canvas.width = cRect.width;
    canvas.height = cRect.height;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const vRect = getRenderedVideoRect(video);
    const relLeft = vRect.left - cRect.left;
    const relTop = vRect.top - cRect.top;

    for (const m of state.markers) {
      const px = relLeft + m.x_norm * vRect.width;
      const py = relTop + m.y_norm * vRect.height;
      const isRecent = Math.abs((video.currentTime || 0) - m.video_time_s) <= 2.0;
      ctx.beginPath();
      ctx.arc(px, py, isRecent ? 10 : 6, 0, Math.PI * 2);
      ctx.fillStyle = isRecent ? "rgba(250, 204, 21, 0.35)" : "rgba(24, 24, 27, 0.35)";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = isRecent ? "#facc15" : "#a1a1aa";
      ctx.stroke();
    }
  }

  function pushTelemetry(playbackState) {
    const { video } = getElements();
    if (!video || !state.sessionId || !state.isRecording) return;
    state.telemetryBuffer.push({
      recording_ms: getRecordingMs(),
      video_time_s: Number((video.currentTime || 0).toFixed(4)),
      state: playbackState,
    });
  }

  async function flushTelemetry() {
    if (!state.sessionId || state.telemetryBuffer.length === 0) return;
    const batch = state.telemetryBuffer.splice(0, state.telemetryBuffer.length);
    try {
      await fetch(`/api/sessions/${state.sessionId}/telemetry`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ events: batch }),
      });
    } catch (err) {
      console.error("Telemetry upload failed", err);
    }
  }

  function wireVideoListeners() {
    const { video, canvas } = getElements();
    if (!video || !canvas || video.dataset.pbsWired === "1") return;
    video.dataset.pbsWired = "1";

    video.addEventListener("timeupdate", () => {
      if (video.currentTime > state.maxWatchedTime) {
        state.maxWatchedTime = video.currentTime;
      }
      drawMarkers();
    });

    video.addEventListener("seeking", () => {
      if (!state.allowScrub && state.isRecording) {
        if (Math.abs(video.currentTime - state.maxWatchedTime) > 0.35) {
          video.currentTime = state.maxWatchedTime;
        }
        return;
      }
      if (!state.allowRewind && video.currentTime < state.maxWatchedTime - 0.25) {
        video.currentTime = state.maxWatchedTime;
      }
    });

    video.addEventListener("pause", () => {
      if (!state.allowPause && state.isRecording && !video.ended) {
        video.play().catch(() => {});
        return;
      }
      pushTelemetry("paused");
    });

    video.addEventListener("play", () => pushTelemetry("playing"));
    video.addEventListener("seeked", () => pushTelemetry("seeking"));
    video.addEventListener("ended", () => pushTelemetry("ended"));

    canvas.addEventListener("click", async (ev) => {
      if (!state.sessionId) {
        updateStatus("Create/start an expert session before marking locations.");
        return;
      }
      if (state.isLocked) {
        updateStatus("Session is finalized and locked.");
        return;
      }
      const vRect = getRenderedVideoRect(video);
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
      const payload = {
        x_norm: Number(xNorm.toFixed(4)),
        y_norm: Number(yNorm.toFixed(4)),
        video_time_s: Number((video.currentTime || 0).toFixed(3)),
        recording_ms: getRecordingMs(),
        note: "",
      };
      const resp = await fetch(`/api/sessions/${state.sessionId}/clicks`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (resp.ok) {
        const saved = await resp.json();
        state.markers.push(saved);
        drawMarkers();
        window.dispatchEvent(new CustomEvent("pbs-click-saved", { detail: saved }));
        if (typeof window.emitEvent === "function") {
          window.emitEvent("pbs-click-saved", saved);
        }
        updateStatus(`Marked (${payload.x_norm}, ${payload.y_norm}) @ ${payload.video_time_s}s`);
      }
    });

    window.addEventListener("resize", drawMarkers);
  }

  window.pbsAnnotator = {
    configure(opts) {
      state.sessionId = opts.sessionId;
      state.allowPause = !!opts.allowPause;
      state.allowRewind = !!opts.allowRewind;
      state.allowScrub = !!opts.allowScrub;
      state.isLocked = !!opts.isLocked;
      state.markers = opts.markers || [];
      renderLiveTranscript(opts.transcriptSegments || []);
      wireVideoListeners();
      drawMarkers();
    },
    setVideoSource(videoId) {
      const { video } = getElements();
      if (!video || !videoId) return;
      video.src = `/api/videos/${videoId}/stream`;
      video.load();
      state.maxWatchedTime = 0;
      state.markers = [];
      renderLiveTranscript([]);
      drawMarkers();
    },
    async startRecording() {
      const { video } = getElements();
      wireVideoListeners();
      state.isRecording = true;
      state.recordingStartMs = performance.now();
      state.maxWatchedTime = video ? video.currentTime || 0 : 0;
      startSpeechRecognition();

      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder) {
        try {
          state.audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
          state.audioChunks = [];
          state.mediaRecorder = new MediaRecorder(state.audioStream);
          state.mediaRecorder.ondataavailable = (e) => {
            if (e.data && e.data.size > 0) state.audioChunks.push(e.data);
          };
          state.mediaRecorder.start(1000);
          updateStatus("RECORDING MIC + TELEMETRY");
        } catch (err) {
          console.warn("Mic unavailable, continuing with telemetry only:", err);
          updateStatus("RECORDING TELEMETRY (NO MIC)");
        }
      } else {
        updateStatus("RECORDING TELEMETRY (NO MIC API)");
      }

      if (state.telemetryTimer) clearInterval(state.telemetryTimer);
      state.telemetryTimer = setInterval(() => {
        const { video: v } = getElements();
        pushTelemetry(v && !v.paused ? "playing" : "paused");
        flushTelemetry();
      }, 1000);

      if (video) {
        video.play().catch(() => {});
      }
    },
    async stopRecording() {
      const { video } = getElements();
      state.isRecording = false;
      stopSpeechRecognition();
      if (video && !video.paused) video.pause();
      if (state.telemetryTimer) {
        clearInterval(state.telemetryTimer);
        state.telemetryTimer = null;
      }
      await flushTelemetry();

      if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
        await new Promise((resolve) => {
          state.mediaRecorder.onstop = resolve;
          state.mediaRecorder.stop();
        });
        const blob = new Blob(state.audioChunks, { type: "audio/webm" });
        if (blob.size > 0 && state.sessionId) {
          const fd = new FormData();
          fd.append("file", blob, "session_audio.webm");
          const audioResp = await fetch(`/api/sessions/${state.sessionId}/audio`, {
            method: "POST",
            body: fd,
          });
          if (audioResp.ok && typeof window.emitEvent === "function") {
            window.emitEvent("pbs-audio-saved", { session_id: state.sessionId });
          }
        }
      }
      if (state.audioStream) {
        state.audioStream.getTracks().forEach((t) => t.stop());
        state.audioStream = null;
      }
      updateStatus("SESSION SAVED — READY FOR REVIEW");
    },
    jumpTo(timeS) {
      const { video } = getElements();
      if (!video) return;
      if (!state.allowRewind && timeS < state.maxWatchedTime - 0.25) return;
      video.currentTime = timeS;
      drawMarkers();
    },
    setMarkers(markers) {
      state.markers = markers || [];
      drawMarkers();
    },
  };
})();
