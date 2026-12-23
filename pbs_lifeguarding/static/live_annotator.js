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
    audioCtx: null,
    meterNodes: null,
    meterRaf: null,
    recognition: null,
    speechFatalError: false,
    speechRetryCount: 0,
    lastSpeechError: null,
    speechRestartTimer: null,
    chunkFallbackActive: false,
    chunkRecorder: null,
    chunkStopTimer: null,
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
      micSelect: document.getElementById("pbs-mic-select"),
      micLevelBar: document.getElementById("pbs-mic-level-bar"),
    };
  }

  async function populateMicDevices() {
    const { micSelect } = getElements();
    if (!micSelect || !navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const inputs = devices.filter((d) => d.kind === "audioinput");
      const prev = micSelect.value;
      micSelect.innerHTML = "";
      const defOpt = document.createElement("option");
      defOpt.value = "";
      defOpt.textContent = "Default Microphone";
      micSelect.appendChild(defOpt);
      inputs.forEach((d, idx) => {
        const opt = document.createElement("option");
        opt.value = d.deviceId;
        opt.textContent = d.label || `Microphone ${idx + 1}`;
        micSelect.appendChild(opt);
      });
      if (prev && inputs.some((d) => d.deviceId === prev)) {
        micSelect.value = prev;
      }
    } catch (err) {
      console.warn("Could not enumerate audio devices:", err);
    }
  }

  function startMicMeter(stream) {
    stopMicMeter();
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx || !stream) return;
    try {
      const ctx = new AudioCtx();
      const resumeCtx = () => {
        if (ctx.state === "suspended") {
          ctx.resume().catch(() => {});
        }
      };
      resumeCtx();
      window.addEventListener("pointerdown", resumeCtx, { passive: true });
      window.addEventListener("keydown", resumeCtx, { passive: true });

      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      const zeroGain = ctx.createGain();
      zeroGain.gain.value = 0;

      source.connect(analyser);
      analyser.connect(zeroGain);
      zeroGain.connect(ctx.destination);

      const data = new Float32Array(analyser.fftSize);
      state.audioCtx = ctx;
      state.meterNodes = { source, analyser, zeroGain, resumeCtx };

      const tick = () => {
        if (!state.isRecording || state.audioCtx !== ctx) return;
        resumeCtx();
        analyser.getFloatTimeDomainData(data);
        let peak = 0;
        for (let i = 0; i < data.length; i++) {
          const v = Math.abs(data[i]);
          if (v > peak) peak = v;
        }
        const pct = Math.min(100, Math.round(peak * 300));
        const { micLevelBar } = getElements();
        if (micLevelBar) {
          micLevelBar.style.width = `${pct}%`;
          micLevelBar.style.backgroundColor = pct > 10 ? "#16a34a" : "#a1a1aa";
        }
        state.meterRaf = requestAnimationFrame(tick);
      };
      state.meterRaf = requestAnimationFrame(tick);
    } catch (err) {
      console.warn("Mic meter unavailable:", err);
    }
  }

  function stopMicMeter() {
    if (state.meterRaf) {
      cancelAnimationFrame(state.meterRaf);
      state.meterRaf = null;
    }
    if (state.meterNodes) {
      const { source, analyser, zeroGain, resumeCtx } = state.meterNodes;
      window.removeEventListener("pointerdown", resumeCtx);
      window.removeEventListener("keydown", resumeCtx);
      try {
        source.disconnect();
        analyser.disconnect();
        zeroGain.disconnect();
      } catch (_err) {
        // Ignore disconnect errors
      }
      state.meterNodes = null;
    }
    if (state.audioCtx) {
      state.audioCtx.close().catch(() => {});
      state.audioCtx = null;
    }
    const { micLevelBar } = getElements();
    if (micLevelBar) micLevelBar.style.width = "0%";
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
      row.className =
        "text-xs text-zinc-800 leading-relaxed cursor-pointer hover:bg-zinc-200/70 rounded px-1.5 py-0.5";
      const startSec = typeof seg.start_video_s === "number" ? seg.start_video_s : 0;
      row.title = `Jump video to ${startSec.toFixed(1)}s`;
      row.addEventListener("click", () => {
        if (window.pbsAnnotator) window.pbsAnnotator.jumpTo(startSec);
      });
      const ts = document.createElement("span");
      ts.className = "pbs-mono text-zinc-500 mr-2";
      ts.textContent = `[${startSec.toFixed(1)}s]`;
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

  function stopChunkFallback() {
    state.chunkFallbackActive = false;
    if (state.chunkStopTimer) {
      clearTimeout(state.chunkStopTimer);
      state.chunkStopTimer = null;
    }
    if (state.chunkRecorder && state.chunkRecorder.state !== "inactive") {
      try {
        state.chunkRecorder.stop();
      } catch (_err) {
        // Ignore stop errors
      }
    }
    state.chunkRecorder = null;
  }

  function recordNextChunk() {
    if (
      !state.chunkFallbackActive ||
      !state.isRecording ||
      !state.sessionId ||
      !state.audioStream ||
      !window.MediaRecorder
    ) {
      return;
    }
    const { video } = getElements();
    const startVideoS = Number(((video && video.currentTime) || 0).toFixed(3));
    const startRecMs = getRecordingMs();
    const chunkParts = [];
    const chunkRec = new MediaRecorder(state.audioStream);
    state.chunkRecorder = chunkRec;

    chunkRec.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunkParts.push(e.data);
    };

    chunkRec.onstop = async () => {
      if (state.chunkRecorder === chunkRec) state.chunkRecorder = null;
      if (!state.chunkFallbackActive || !state.sessionId) return;
      const { video: v } = getElements();
      const endVideoS = Number(((v && v.currentTime) || startVideoS).toFixed(3));
      const blob = new Blob(chunkParts, { type: "audio/webm" });
      if (blob.size > 0) {
        const fd = new FormData();
        fd.append("file", blob, "chunk.webm");
        fd.append("start_video_s", String(startVideoS));
        fd.append("end_video_s", String(Math.max(startVideoS, endVideoS)));
        fd.append("start_rec_ms", String(startRecMs));
        try {
          const resp = await fetch(`/api/sessions/${state.sessionId}/transcribe-chunk`, {
            method: "POST",
            body: fd,
          });
          if (resp.status === 503) {
            stopChunkFallback();
            setInterimTranscript(
              "Browser speech dropped & local Whisper is not installed (run `uv sync --extra asr`). Full audio is still recording."
            );
            return;
          }
          if (resp.ok) {
            const newSegs = await resp.json();
            if (Array.isArray(newSegs) && newSegs.length > 0) {
              state.transcriptSegments.push(...newSegs);
              renderLiveTranscript(state.transcriptSegments);
              if (typeof window.emitEvent === "function") {
                window.emitEvent("pbs-transcript-saved", newSegs[newSegs.length - 1]);
              }
            }
          }
        } catch (err) {
          console.warn("Chunked ASR fallback error:", err);
        }
      }
      if (state.chunkFallbackActive && state.isRecording) {
        recordNextChunk();
      }
    };

    chunkRec.start();
    state.chunkStopTimer = setTimeout(() => {
      if (chunkRec.state !== "inactive") {
        try {
          chunkRec.stop();
        } catch (_err) {
          // Ignore stop errors
        }
      }
    }, 5000);
  }

  function startChunkFallback() {
    if (state.chunkFallbackActive || !state.isRecording || !state.sessionId || !state.audioStream) {
      return;
    }
    state.chunkFallbackActive = true;
    recordNextChunk();
  }

  function startSpeechRecognition() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      setInterimTranscript(
        "Browser speech preview unavailable; using local chunked ASR fallback if enabled."
      );
      startChunkFallback();
      return;
    }
    const rec = new SpeechRec();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = "en-US";
    state.speechFatalError = false;
    state.lastSpeechError = null;
    state.utteranceStartRecMs = null;
    state.utteranceStartVideoS = null;

    rec.onaudiostart = () => {
      if (state.isRecording && !state.speechFatalError) {
        setInterimTranscript("Listening (mic active)...");
      }
    };

    rec.onspeechstart = () => {
      if (state.isRecording && !state.speechFatalError) {
        setInterimTranscript("Speech detected...");
      }
    };

    rec.onresult = (event) => {
      state.speechRetryCount = 0;
      state.lastSpeechError = null;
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
      setInterimTranscript(interimText.trim() || "Listening...");
    };

    rec.onerror = (event) => {
      const errCode = event.error || "unknown";
      console.warn("SpeechRecognition error:", errCode);
      if (errCode === "no-speech") {
        setInterimTranscript("Listening (waiting for speech)...");
        return;
      }
      if (errCode === "not-allowed" || errCode === "service-not-allowed") {
        state.speechFatalError = true;
        setInterimTranscript("Speech recognition blocked; trying local chunked ASR fallback...");
        startChunkFallback();
        return;
      }
      if (errCode === "audio-capture") {
        state.speechFatalError = true;
        setInterimTranscript(
          "No mic signal detected by SpeechRecognition. Check selected mic & Chrome mic permissions."
        );
        return;
      }
      state.lastSpeechError = errCode;
      state.speechRetryCount += 1;
      if (state.speechRetryCount >= 3) {
        state.speechFatalError = true;
        setInterimTranscript(
          `Speech recognition dropped (${errCode} after 3 retries); switching to local chunked ASR fallback...`
        );
        startChunkFallback();
      } else {
        setInterimTranscript(
          `Speech hiccup (${errCode}) — reconnecting (${state.speechRetryCount}/3)...`
        );
      }
    };

    rec.onend = () => {
      if (state.recognition !== rec) return;
      state.recognition = null;
      if (state.isRecording && !state.speechFatalError) {
        const delayMs = state.lastSpeechError
          ? 1000 * Math.pow(2, Math.max(0, state.speechRetryCount - 1))
          : 300;
        state.speechRestartTimer = setTimeout(() => {
          if (state.isRecording && !state.speechFatalError) {
            startSpeechRecognition();
          }
        }, delayMs);
      }
    };

    state.recognition = rec;
    try {
      rec.start();
      setInterimTranscript("Starting speech recognition...");
    } catch (err) {
      console.warn("SpeechRecognition start failed:", err);
      setInterimTranscript("SpeechRecognition failed to start; full audio is still recorded.");
    }
  }

  function stopSpeechRecognition() {
    if (state.speechRestartTimer) {
      clearTimeout(state.speechRestartTimer);
      state.speechRestartTimer = null;
    }
    state.speechFatalError = false;
    state.speechRetryCount = 0;
    state.lastSpeechError = null;
    stopChunkFallback();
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
      populateMicDevices();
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
      const { video, micSelect } = getElements();
      wireVideoListeners();
      state.isRecording = true;
      state.recordingStartMs = performance.now();
      state.maxWatchedTime = video ? video.currentTime || 0 : 0;

      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder) {
        try {
          const selectedId = micSelect && micSelect.value ? micSelect.value : undefined;
          const audioConstraint = selectedId ? { deviceId: { exact: selectedId } } : true;
          state.audioStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint });
          const track = state.audioStream.getAudioTracks()[0];
          if (track) {
            track.onended = () => {
              if (state.isRecording) {
                updateStatus("MIC DISCONNECTED — TELEMETRY ONLY");
                setInterimTranscript("Microphone disconnected mid-session.");
              }
            };
            track.onmute = () => {
              if (state.isRecording) {
                setInterimTranscript("Microphone muted by OS/browser.");
              }
            };
            track.onunmute = () => {
              if (state.isRecording) {
                setInterimTranscript("Microphone unmuted.");
              }
            };
          }
          populateMicDevices();
          startMicMeter(state.audioStream);
          state.audioChunks = [];
          state.mediaRecorder = new MediaRecorder(state.audioStream);
          state.mediaRecorder.ondataavailable = (e) => {
            if (e.data && e.data.size > 0) state.audioChunks.push(e.data);
          };
          state.mediaRecorder.start(1000);
          updateStatus("RECORDING MIC + TELEMETRY");
        } catch (err) {
          const errName = (err && err.name) || "Error";
          const errMsg = (err && err.message) || String(err);
          console.warn("Mic unavailable, continuing with telemetry only:", err);
          updateStatus(`NO MIC (${errName})`);
          setInterimTranscript(`Mic error (${errName}): ${errMsg}`);
        }
      } else {
        updateStatus("RECORDING TELEMETRY (NO MIC API)");
      }

      setTimeout(() => {
        if (state.isRecording) startSpeechRecognition();
      }, 150);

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
      stopMicMeter();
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
    restartSpeech() {
      if (!state.isRecording) {
        setInterimTranscript("Start recording before restarting speech.");
        return;
      }
      stopSpeechRecognition();
      setTimeout(() => {
        if (state.isRecording) startSpeechRecognition();
      }, 100);
    },
  };
})();
