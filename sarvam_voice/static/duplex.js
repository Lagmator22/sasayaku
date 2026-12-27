/* Always-on Full-Duplex Voice Engine for Sasayaku.
 *
 * Uses raw Web Audio PCM + a 450 ms pre-roll ring buffer + adaptive room noise
 * floor calibration so:
 *  - First syllables are NEVER clipped (unlike MediaRecorder startup lag).
 *  - Background fan/AC hum NEVER triggers phantom empty clips.
 *  - Works identically on iOS Safari, Android Chrome, and desktop Chrome/Edge.
 *  - Dual-threshold echo-safe barge-in interrupts agent speech immediately.
 *  - Auto-starts hands-free on page load (if mic already granted) or first tap.
 */
window.createDuplexEngine = function createDuplexEngine(opts) {
  const TARGET_RATE = 16000;
  const PRE_ROLL_MS = 450;
  const SILENCE_MS = 700;
  const MIN_SPEECH_MS = 240;
  const MAX_UTT_MS = 25000;

  let active = false;
  let muted = false;
  let userStopped = false;
  let stream = null;
  let ctx = null;
  let srcNode = null;
  let procNode = null;
  let silentGain = null;

  let sampleRate = 48000;
  let preRoll = [];
  let preRollSamples = 0;
  let recorded = [];
  let recordedSamples = 0;
  let speaking = false;
  let voicedMs = 0;
  let silenceMs = 0;
  let uttMs = 0;
  let bargeStreakMs = 0;
  let noiseFloor = 0.008;
  let lastLevelAt = 0;

  function downsampleToWav(chunks, totalSamples, inRate) {
    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    const ratio = inRate / TARGET_RATE;
    const outLen = Math.max(1, Math.floor(totalSamples / ratio));
    const view = new DataView(new ArrayBuffer(44 + outLen * 2));
    const put = (at, s) => { for (let i = 0; i < s.length; i++) view.setUint8(at + i, s.charCodeAt(i)); };
    put(0, "RIFF"); view.setUint32(4, 36 + outLen * 2, true); put(8, "WAVEfmt ");
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, TARGET_RATE, true); view.setUint32(28, TARGET_RATE * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    put(36, "data"); view.setUint32(40, outLen * 2, true);

    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = merged[idx] || 0;
      const s1 = merged[Math.min(idx + 1, totalSamples - 1)] || s0;
      const sample = s0 + (s1 - s0) * frac;
      const clamped = Math.max(-1, Math.min(1, sample));
      view.setInt16(44 + i * 2, clamped < 0 ? clamped * 32768 : clamped * 32767, true);
    }
    return new Blob([view], { type: "audio/wav" });
  }

  function flushUtterance(force = false) {
    if (!speaking) return;
    const chunks = recorded;
    const total = recordedSamples;
    const hadVoice = voicedMs >= MIN_SPEECH_MS || (force && voicedMs >= 120);
    speaking = false;
    recorded = [];
    recordedSamples = 0;
    voicedMs = 0;
    silenceMs = 0;
    uttMs = 0;
    if (hadVoice && total > sampleRate * 0.25 && !opts.isBusy()) {
      const wav = downsampleToWav(chunks, total, sampleRate);
      opts.onUtterance(wav);
    } else {
      opts.onState?.("listening");
    }
  }

  const isAppleTouch = /iPad|iPhone|iPod/.test(navigator.userAgent)
    || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);

  let lastFrameAt = 0;
  let watchdogTimer = null;
  let starting = false;

  function teardownGraph() {
    if (watchdogTimer) { clearTimeout(watchdogTimer); watchdogTimer = null; }
    try { procNode?.disconnect(); } catch {}
    try { srcNode?.disconnect(); } catch {}
    try { silentGain?.disconnect(); } catch {}
    try { stream?.getTracks().forEach(t => t.stop()); } catch {}
    try { ctx?.close(); } catch {}
    procNode = srcNode = silentGain = stream = ctx = null;
  }

  async function ensureRunning() {
    if (!active || userStopped) return;
    if (ctx && ctx.state !== "running") {
      try { await ctx.resume(); } catch {}
    }
    const track = stream?.getAudioTracks?.()[0];
    if (!track || track.readyState === "ended") {
      // iPadOS AVAudioSession can end the mic track after media playback — re-acquire
      active = false;
      teardownGraph();
      start({ fromRecovery: true });
    }
  }

  async function start({ fromRecovery = false } = {}) {
    userStopped = false;
    if (starting) return false;
    if (active) {
      muted = false;
      await ensureRunning();
      opts.onState?.("listening");
      return true;
    }
    starting = true;
    opts.unlockAudio?.();

    // CRITICAL FOR iPadOS / iOS SAFARI:
    // Create & resume AudioContext SYNCHRONOUSLY inside the user tap gesture
    // BEFORE awaiting getUserMedia() — otherwise the permission popup expires
    // the gesture and Safari permanently suspends AudioContext while showing "Listening"!
    const Ctx = window.AudioContext || window.webkitAudioContext;
    let freshCtx = null;
    try {
      freshCtx = new Ctx();
      if (freshCtx.state !== "running") freshCtx.resume().catch(() => {});
    } catch {}

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch {
      starting = false;
      try { freshCtx?.close(); } catch {}
      opts.onError?.("Allow microphone access for hands-free Full-Duplex voice.");
      return false;
    }

    ctx = freshCtx || new Ctx();
    if (ctx.state !== "running") {
      try { await Promise.race([ctx.resume(), new Promise(r => setTimeout(r, 400))]); } catch {}
    }
    ctx.onstatechange = () => {
      if (active && !userStopped && ctx && ctx.state !== "running") {
        ctx.resume().catch(() => {});
      }
    };

    sampleRate = ctx.sampleRate || 48000;
    const maxPreRoll = Math.floor(sampleRate * (PRE_ROLL_MS / 1000));

    srcNode = ctx.createMediaStreamSource(stream);
    procNode = ctx.createScriptProcessor(2048, 1, 1);
    silentGain = ctx.createGain();
    // Non-zero -100 dB gain prevents iPadOS WebKit from pruning ScriptProcessorNode!
    silentGain.gain.value = 1e-5;
    lastFrameAt = 0;

    procNode.onaudioprocess = ev => {
      if (!active || muted) return;
      lastFrameAt = performance.now();
      const input = ev.inputBuffer.getChannelData(0);
      const copy = new Float32Array(input.length);
      copy.set(input);
      const frameMs = (copy.length / sampleRate) * 1000;

      let sum = 0;
      for (let i = 0; i < copy.length; i++) sum += copy[i] * copy[i];
      const rms = Math.sqrt(sum / copy.length);

      const agentSpeaking = Boolean(opts.isAgentSpeaking?.());
      // Echo-proof dual threshold: while Sasayaku is speaking out of speakers,
      // require loud sustained human speech (>= 280 ms above high threshold)
      // so speaker playback NEVER self-triggers barge-in and cuts off replies!
      const thresh = agentSpeaking
        ? Math.max(0.12, noiseFloor * 8.0)
        : Math.max(0.016, noiseFloor * 2.6);

      const nowMs = performance.now();
      if (nowMs - lastLevelAt >= 90) {
        lastLevelAt = nowMs;
        opts.onLevel?.(rms, !agentSpeaking && rms > thresh);
      }

      // Update adaptive room noise floor only when quiet & agent not speaking
      if (!speaking && !agentSpeaking && rms < thresh) {
        noiseFloor = noiseFloor * 0.94 + rms * 0.06;
        noiseFloor = Math.max(0.003, Math.min(0.025, noiseFloor));
      }

      if (opts.isBusy()) {
        bargeStreakMs = 0;
        preRoll.push(copy);
        preRollSamples += copy.length;
        while (preRollSamples > maxPreRoll && preRoll.length > 1) {
          preRollSamples -= preRoll.shift().length;
        }
        return;
      }

      if (agentSpeaking && !speaking) {
        if (rms > thresh) {
          bargeStreakMs += frameMs;
          if (bargeStreakMs < 280) {
            preRoll.push(copy);
            preRollSamples += copy.length;
            while (preRollSamples > maxPreRoll && preRoll.length > 1) {
              preRollSamples -= preRoll.shift().length;
            }
            return;
          }
          // Sustained human voice over speaker -> intentional barge-in!
          bargeStreakMs = 0;
          opts.onBargeIn?.();
        } else {
          bargeStreakMs = 0;
          // Discard speaker echo from pre-roll so echo isn't sent to STT
          preRoll = [];
          preRollSamples = 0;
          return;
        }
      } else {
        bargeStreakMs = 0;
      }

      if (rms > thresh) {
        silenceMs = 0;
        if (!speaking) {
          speaking = true;
          voicedMs = frameMs;
          uttMs = frameMs;
          // Prepend 450 ms pre-roll so the opening syllable is NEVER cut off
          recorded = preRoll.slice();
          recordedSamples = preRollSamples;
          recorded.push(copy);
          recordedSamples += copy.length;
          preRoll = [];
          preRollSamples = 0;
          opts.onState?.("hearing");
        } else {
          voicedMs += frameMs;
          uttMs += frameMs;
          recorded.push(copy);
          recordedSamples += copy.length;
          if (uttMs >= MAX_UTT_MS) flushUtterance(true);
        }
      } else if (speaking) {
        silenceMs += frameMs;
        uttMs += frameMs;
        recorded.push(copy);
        recordedSamples += copy.length;
        if (silenceMs >= SILENCE_MS || uttMs >= MAX_UTT_MS) {
          flushUtterance(false);
        }
      } else {
        preRoll.push(copy);
        preRollSamples += copy.length;
        while (preRollSamples > maxPreRoll && preRoll.length > 1) {
          preRollSamples -= preRoll.shift().length;
        }
      }
    };

    srcNode.connect(procNode);
    procNode.connect(silentGain);
    silentGain.connect(ctx.destination);

    active = true;
    muted = false;
    starting = false;
    opts.onState?.("listening");

    // iPadOS / iOS permission-popup watchdog: if Safari suspended AudioContext
    // during the "Allow Microphone?" popup so zero audio frames arrive within
    // 1.4s, try resuming once; if still suspended, reset cleanly instead of
    // hanging forever on "Listening"!
    watchdogTimer = setTimeout(async () => {
      if (!active || userStopped || lastFrameAt > 0) return;
      try { await Promise.race([ctx?.resume(), new Promise(r => setTimeout(r, 350))]); } catch {}
      setTimeout(() => {
        if (!active || userStopped || lastFrameAt > 0) return;
        // Still deaf — reset to idle so one tap starts a clean running AudioContext
        active = false;
        teardownGraph();
        opts.onState?.("idle");
        if (!fromRecovery) opts.onError?.("Permission granted — tap Start once to activate mic.");
      }, 450);
    }, 1200);

    return true;
  }

  function stop() {
    userStopped = true;
    active = false;
    muted = false;
    starting = false;
    speaking = false;
    recorded = [];
    preRoll = [];
    teardownGraph();
    opts.onState?.("idle");
  }

  // Resume suspended AudioContext on any tap (recovers iPadOS interruptions instantly)
  window.addEventListener("pointerdown", () => {
    if (active && ctx && ctx.state !== "running") ctx.resume().catch(() => {});
  }, { passive: true });

  // Auto-start hands-free Full-Duplex when permission is already granted on desktop/Android,
  // or on the first tap on iPad/iOS (Safari requires a live tap gesture for AudioContext).
  function autoEnable() {
    if (!isAppleTouch && navigator.permissions?.query) {
      navigator.permissions.query({ name: "microphone" }).then(st => {
        if (st.state === "granted" && !active && !userStopped) start();
      }).catch(() => {});
    }
    const wake = ev => {
      opts.unlockAudio?.();
      if (userStopped || active) return;
      if (ev?.target?.closest?.("#speak-btn, #talk, button, a, input")) return;
      start();
    };
    window.addEventListener("pointerdown", wake, { once: true, passive: true });
    window.addEventListener("keydown", wake, { once: true, passive: true });
  }

  return {
    start,
    stop,
    ensureRunning,
    autoEnable,
    flush: () => flushUtterance(true),
    isActive: () => active,
    isSpeaking: () => speaking,
  };
};
