/* Always-on Full-Duplex Voice Engine for Sasayaku.
 *
 * Production Web Audio architecture modeled on LiveKit / Pipecat:
 *  - Dedicated real-time AudioWorklet thread (with ScriptProcessor fallback).
 *  - Sets iOS/iPadOS `navigator.audioSession.type = "play-and-record"` so
 *    Safari never zeros out the mic when <audio> replies play.
 *  - Creates & resumes AudioContext synchronously inside the tap gesture
 *    BEFORE awaiting getUserMedia() so iPadOS permission popups don't suspend it.
 *  - 450 ms pre-roll PCM ring buffer + adaptive noise floor (0.006 min threshold
 *    so iPads on a desk pick up normal voices immediately).
 *  - Automatic silent-mic (all-zeros) & dead-track recovery: if iPadOS AEC
 *    outputs exact zeros for 1.6s, automatically retries plain `{ audio: true }`.
 *  - Dual-threshold echo-safe barge-in interrupts agent speech immediately.
 */
window.createDuplexEngine = function createDuplexEngine(opts) {
  const TARGET_RATE = 16000;
  const PRE_ROLL_MS = 380;
  const SILENCE_MS = 460;
  const MIN_SPEECH_MS = 140;
  const MAX_UTT_MS = 35000;

  const isAppleTouch = /iPad|iPhone|iPod/.test(navigator.userAgent)
    || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);

  const WORKLET_CODE = `
    class SasayakuMicProcessor extends AudioWorkletProcessor {
      constructor() {
        super();
        this._buf = new Float32Array(2048);
        this._off = 0;
      }
      process(inputs) {
        const ch = inputs && inputs[0] && inputs[0][0];
        if (!ch || !ch.length) return true;
        let i = 0;
        while (i < ch.length) {
          const take = Math.min(ch.length - i, this._buf.length - this._off);
          this._buf.set(ch.subarray(i, i + take), this._off);
          this._off += take;
          i += take;
          if (this._off >= this._buf.length) {
            const copy = new Float32Array(this._buf);
            this.port.postMessage(copy, [copy.buffer]);
            this._off = 0;
          }
        }
        return true;
      }
    }
    registerProcessor("sasayaku-mic", SasayakuMicProcessor);
  `;

  let active = false;
  let muted = false;
  let userStopped = false;
  let starting = false;
  let epoch = 0;              // goes up with every start and stop
  let stream = null;
  let ctx = null;
  let srcNode = null;
  let captureNode = null;
  let silentGain = null;
  let workletUrl = null;

  let sampleRate = 48000;
  let maxPreRoll = Math.floor(48000 * (PRE_ROLL_MS / 1000));
  let preRoll = [];
  let preRollSamples = 0;
  let recorded = [];
  let recordedSamples = 0;
  let speaking = false;
  let voicedMs = 0;
  let silenceMs = 0;
  let uttMs = 0;
  let bargeStreakMs = 0;
  let bargeGapMs = 0;
  let noiseFloor = 0.004;
  let lastLevelAt = 0;
  let lastFrameAt = 0;
  let lastPlaybackStartAt = 0;
  let lastPlaybackEndAt = 0;
  let gotNonZero = false;
  let watchdogTimer = null;
  let zeroCheckTimer = null;

  function setAppleAudioSession(mode) {
    try {
      if (navigator.audioSession) navigator.audioSession.type = mode;
    } catch {}
  }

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
    const hadVoice = voicedMs >= MIN_SPEECH_MS || (force && voicedMs >= 100);
    speaking = false;
    recorded = [];
    recordedSamples = 0;
    voicedMs = 0;
    silenceMs = 0;
    uttMs = 0;
    if (hadVoice && total > sampleRate * 0.16 && !opts.isBusy()) {
      const wav = downsampleToWav(chunks, total, sampleRate);
      opts.onUtterance(wav);
    } else {
      opts.onState?.("listening");
    }
  }

  function handleAudioFrame(copy) {
    if (!active || muted || !copy || !copy.length) return;
    lastFrameAt = performance.now();
    const frameMs = (copy.length / sampleRate) * 1000;

    let sum = 0;
    let peak = 0;
    for (let i = 0; i < copy.length; i++) {
      const v = copy[i];
      const av = v < 0 ? -v : v;
      if (av > peak) peak = av;
      sum += v * v;
    }
    if (peak > 1e-6) gotNonZero = true;
    const rms = Math.sqrt(sum / copy.length);

    const agentSpeaking = Boolean(opts.isAgentSpeaking?.());
    // 380ms AEC convergence grace right after playback starts + 650ms post-playback acoustic tail guard
    // so laptop/phone speakers NEVER self-interrupt Sasayaku's own voice!
    const inOnsetGrace = agentSpeaking && (lastFrameAt - lastPlaybackStartAt) < 380;
    const inEchoTail = !agentSpeaking && (lastFrameAt - lastPlaybackEndAt) < 650;
    const thresh = (agentSpeaking || inEchoTail)
      ? Math.max(0.048, noiseFloor * 5.2)
      : Math.max(0.006, noiseFloor * 2.2);

    const nowMs = lastFrameAt;
    if (nowMs - lastLevelAt >= 90) {
      lastLevelAt = nowMs;
      opts.onLevel?.(rms, rms > thresh * 0.65);
    }

    if (!speaking && !agentSpeaking && rms < thresh) {
      noiseFloor = noiseFloor * 0.94 + rms * 0.06;
      noiseFloor = Math.max(0.0015, Math.min(0.018, noiseFloor));
    }

    if (opts.isBusy()) {
      bargeStreakMs = 0;
      bargeGapMs = 0;
      preRoll.push(copy);
      preRollSamples += copy.length;
      while (preRollSamples > maxPreRoll && preRoll.length > 1) {
        preRollSamples -= preRoll.shift().length;
      }
      return;
    }

    if (agentSpeaking && !speaking) {
      if (inOnsetGrace) {
        bargeStreakMs = 0;
        bargeGapMs = 0;
        return;
      }
      if (rms > thresh) {
        bargeGapMs = 0;
        bargeStreakMs += frameMs;
        preRoll.push(copy);
        preRollSamples += copy.length;
        while (preRollSamples > maxPreRoll && preRoll.length > 1) {
          preRollSamples -= preRoll.shift().length;
        }
        if (bargeStreakMs < 200) return;
        // Confirmed human barge-in! Stop playback immediately & capture from preRoll.
        bargeStreakMs = 0;
        bargeGapMs = 0;
        opts.onBargeIn?.();
      } else if (bargeStreakMs > 0 && bargeGapMs < 90) {
        // Tolerate brief inter-syllable dips without resetting streak or dropping audio
        bargeGapMs += frameMs;
        preRoll.push(copy);
        preRollSamples += copy.length;
        while (preRollSamples > maxPreRoll && preRoll.length > 1) {
          preRollSamples -= preRoll.shift().length;
        }
        return;
      } else {
        bargeStreakMs = 0;
        bargeGapMs = 0;
        preRoll.push(copy);
        preRollSamples += copy.length;
        while (preRollSamples > maxPreRoll && preRoll.length > 1) {
          preRollSamples -= preRoll.shift().length;
        }
        return;
      }
    } else {
      bargeStreakMs = 0;
      bargeGapMs = 0;
    }

    if (rms > thresh) {
      silenceMs = 0;
      if (!speaking) {
        speaking = true;
        voicedMs = frameMs;
        uttMs = frameMs;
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
      // Adaptive pause tolerance: give speakers room for natural pauses between
      // two sentences (e.g., "Who are you... and what is your purpose?"),
      // without feeling sluggish after a long multi-sentence turn.
      const adaptiveSilenceMs = voicedMs < 950
        ? SILENCE_MS + 60
        : (voicedMs > 2400 ? SILENCE_MS - 40 : SILENCE_MS);
      if (silenceMs >= adaptiveSilenceMs || uttMs >= MAX_UTT_MS) {
        flushUtterance(false);
      }
    } else {
      preRoll.push(copy);
      preRollSamples += copy.length;
      while (preRollSamples > maxPreRoll && preRoll.length > 1) {
        preRollSamples -= preRoll.shift().length;
      }
    }
  }

  function teardownGraph() {
    if (watchdogTimer) { clearTimeout(watchdogTimer); watchdogTimer = null; }
    if (zeroCheckTimer) { clearTimeout(zeroCheckTimer); zeroCheckTimer = null; }
    try { captureNode?.port?.close?.(); } catch {}
    try { captureNode?.disconnect(); } catch {}
    try { srcNode?.disconnect(); } catch {}
    try { silentGain?.disconnect(); } catch {}
    try { stream?.getTracks().forEach(t => t.stop()); } catch {}
    try { ctx?.close(); } catch {}
    if (workletUrl) { try { URL.revokeObjectURL(workletUrl); } catch {} workletUrl = null; }
    captureNode = srcNode = silentGain = stream = ctx = null;
  }

  async function ensureRunning() {
    if (!active || userStopped || starting) return;
    setAppleAudioSession("play-and-record");
    if (ctx && ctx.state !== "running") {
      try { await ctx.resume(); } catch {}
    }
    const track = stream?.getAudioTracks?.()[0];
    if (!track || track.readyState === "ended") {
      active = false;
      teardownGraph();
      start({ fromRecovery: true, simpleConstraints: isAppleTouch });
    }
  }

  async function start({ fromRecovery = false, simpleConstraints = false } = {}) {
    userStopped = false;
    if (starting) return false;
    if (active) {
      muted = false;
      await ensureRunning();
      opts.onState?.("listening");
      return true;
    }
    starting = true;
    const mine = ++epoch;
    // Stopped (or started again) while we waited for the browser: let go of
    // this microphone. Going on would leave a mic open that nobody can see,
    // and a second voice answering.
    const outdated = (mic, context) => {
      if (mine === epoch) return false;
      try { mic?.getTracks().forEach(t => t.stop()); } catch {}
      try { context?.close(); } catch {}
      return true;
    };

    // 1. Tell iPadOS/iOS Safari we want simultaneous mic + speaker BEFORE opening streams
    setAppleAudioSession("play-and-record");

    // 2. On non-Apple browsers unlock <audio> right away; on iPadOS wait until AFTER
    //    getUserMedia so playing SILENT_WAV doesn't fight AVAudioSession for the mic!
    if (!isAppleTouch) opts.unlockAudio?.();

    // 3. Create & resume AudioContext SYNCHRONOUSLY inside the user tap gesture
    //    BEFORE awaiting getUserMedia() so the permission popup doesn't suspend it.
    const Ctx = window.AudioContext || window.webkitAudioContext;
    let freshCtx = null;
    try {
      freshCtx = new Ctx();
      if (freshCtx.state !== "running") freshCtx.resume().catch(() => {});
    } catch {}

    const constraints = simpleConstraints
      ? { audio: true }
      : {
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        };

    let mic = null;
    try {
      mic = await navigator.mediaDevices.getUserMedia(constraints);
    } catch {
      // Fallback to plain `{ audio: true }` if strict constraints rejected
      try {
        mic = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch {
        if (outdated(null, freshCtx)) return false;
        starting = false;
        try { freshCtx?.close(); } catch {}
        opts.onError?.("Allow microphone access for hands-free Full-Duplex voice.");
        return false;
      }
    }

    const context = freshCtx || new Ctx();
    if (context.state !== "running") {
      try { await Promise.race([context.resume(), new Promise(r => setTimeout(r, 450))]); } catch {}
    }
    if (outdated(mic, context)) return false;
    stream = mic;
    ctx = context;
    ctx.onstatechange = () => {
      if (active && !userStopped && ctx && ctx.state !== "running") {
        ctx.resume().catch(() => {});
      }
    };

    sampleRate = ctx.sampleRate || 48000;
    maxPreRoll = Math.floor(sampleRate * (PRE_ROLL_MS / 1000));
    lastFrameAt = 0;
    gotNonZero = false;
    noiseFloor = 0.004;

    srcNode = ctx.createMediaStreamSource(stream);
    silentGain = ctx.createGain();
    silentGain.gain.value = 1e-5; // non-zero -100 dB so WebKit never prunes audio graph

    // Prefer dedicated-thread AudioWorklet (much more reliable on iPadOS Safari 17/18!)
    let wiredWorklet = false;
    if (ctx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
      try {
        workletUrl = URL.createObjectURL(new Blob([WORKLET_CODE], { type: "application/javascript" }));
        await context.audioWorklet.addModule(workletUrl);
        if (outdated(mic, context)) return false;
        const node = new AudioWorkletNode(ctx, "sasayaku-mic");
        node.port.onmessage = ev => handleAudioFrame(ev.data);
        srcNode.connect(node);
        node.connect(silentGain);
        silentGain.connect(ctx.destination);
        captureNode = node;
        wiredWorklet = true;
      } catch {
        if (workletUrl) { try { URL.revokeObjectURL(workletUrl); } catch {} workletUrl = null; }
      }
    }

    if (outdated(mic, context)) return false;
    if (!wiredWorklet) {
      const node = ctx.createScriptProcessor(2048, 1, 1);
      node.onaudioprocess = ev => {
        const input = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(input.length);
        copy.set(input);
        handleAudioFrame(copy);
      };
      srcNode.connect(node);
      node.connect(silentGain);
      silentGain.connect(ctx.destination);
      captureNode = node;
    }

    active = true;
    muted = false;
    starting = false;
    opts.onState?.("listening");

    // Watchdog 1: Suspended AudioContext after iPadOS permission popup (zero frames)
    watchdogTimer = setTimeout(async () => {
      if (!active || userStopped || lastFrameAt > 0) return;
      try { await Promise.race([ctx?.resume(), new Promise(r => setTimeout(r, 400))]); } catch {}
      setTimeout(() => {
        if (!active || userStopped || lastFrameAt > 0) return;
        active = false;
        teardownGraph();
        opts.onState?.("idle");
        if (!fromRecovery) opts.onError?.("Permission granted — tap Start once to activate mic.");
      }, 450);
    }, 1200);

    // Watchdog 2: iPadOS Safari silent-mic bug (frames arrive, but ALL exact zeros!)
    // Automatically retries once with plain `{ audio: true }` (no hardware AEC lock).
    zeroCheckTimer = setTimeout(() => {
      if (!active || userStopped || gotNonZero) return;
      if (!simpleConstraints) {
        active = false;
        teardownGraph();
        start({ fromRecovery: true, simpleConstraints: true });
      }
    }, 1800);

    return true;
  }

  function stop() {
    epoch++;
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

  window.addEventListener("pointerdown", () => {
    if (active && ctx && ctx.state !== "running") ctx.resume().catch(() => {});
  }, { passive: true });

  function autoEnable() {
    if (!isAppleTouch && navigator.permissions?.query) {
      navigator.permissions.query({ name: "microphone" }).then(st => {
        if (st.state === "granted" && !active && !userStopped) start();
      }).catch(() => {});
    }
    const wake = ev => {
      if (!isAppleTouch) opts.unlockAudio?.();
      if (userStopped || active) return;
      if (ev?.target?.closest?.("#speak-btn, #talk, button, a, input")) return;
      start();
    };
    window.addEventListener("pointerdown", wake, { once: true, passive: true });
    window.addEventListener("keydown", wake, { once: true, passive: true });
  }

  function notifyPlaybackStart() {
    lastPlaybackStartAt = performance.now();
    bargeStreakMs = 0;
    bargeGapMs = 0;
    if (!active || userStopped) return;
    setAppleAudioSession("play-and-record");
    if (ctx && ctx.state !== "running") {
      ctx.resume().catch(() => {});
    }
  }

  function notifyPlaybackEnd() {
    lastPlaybackEndAt = performance.now();
    // Flush any residual speaker echo from preRoll
    preRoll = [];
    preRollSamples = 0;
    bargeStreakMs = 0;
    bargeGapMs = 0;
  }

  return {
    start,
    stop,
    ensureRunning,
    notifyPlaybackStart,
    notifyPlaybackEnd,
    autoEnable,
    flush: () => flushUtterance(true),
    isActive: () => active,
    isStarting: () => starting,
    isSpeaking: () => speaking,
  };
};
