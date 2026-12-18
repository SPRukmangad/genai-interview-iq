// Interview IQ - browser voice client
// Pipeline per turn:  mic -> voice activity detection -> record -> /api/turn (Whisper + interviewer)
//                     -> sentences -> /api/tts -> play (interruptible)

const $ = (id) => document.getElementById(id);

const S = {
  minutes: 30, voice: "female", patienceMs: 2000,
  session: null, stages: [], stageIndex: 0,
  state: "idle",               // idle | speaking | listening | thinking | ended
  captions: true,
  started: 0, timerId: null,
};

// ---------------------------------------------------------------- setup UI

function segmented(id, key) {
  $(id).querySelectorAll("button").forEach((b) => b.onclick = () => {
    $(id).querySelectorAll("button").forEach((x) => x.classList.remove("on"));
    b.classList.add("on");
    S[key] = isNaN(+b.dataset.v) ? b.dataset.v : +b.dataset.v;
  });
}
segmented("minutes", "minutes");
segmented("mode", "mode");
segmented("interrupt", "interruptMode");
S.interruptMode = "on";
segmented("coaching", "coachingMode");
S.mode = "interview"; S.coachingMode = "on"; S.focus = new Set();
$("mode").addEventListener("click", () => {
  $("topicsHint").textContent = S.mode === "drill" ? "(pick 1 to 4 topics to drill)" : "(optional: pick any to make sure they're covered)";
});
segmented("voice", "voice");
$("patience").oninput = (e) => { S.patienceMs = e.target.value * 1000; $("patienceVal").textContent = (+e.target.value).toFixed(1) + "s"; };

async function loadStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    $("topics").innerHTML = s.topics.map((t) => `<button>${escapeHtml(t)}</button>`).join("");
    $("topics").querySelectorAll("button").forEach((b) => b.onclick = () => {
      b.classList.toggle("on");
      b.classList.contains("on") ? S.focus.add(b.textContent) : S.focus.delete(b.textContent);
    });
    $("status").textContent = `Notes indexed: ${s.notes_files} files (${s.notes_chunks} chunks) · Resume: ${s.resume_loaded ? "loaded" : "not found"} · Voice: ${s.voice_engine}`;
    const h = await (await fetch("/api/history")).json();
    if (h.length) $("history").innerHTML = h.slice(0, 8).map((r) =>
      `<div class="item"><span>${r.date} · ${escapeHtml(r.role)}</span><span><b>${r.overall_score}/10</b> ${r.hire_signal || ""}</span></div>`).join("");
  } catch { $("status").textContent = "Server not reachable. Is it running?"; }
}
loadStatus();

function show(screen) {
  document.querySelectorAll(".screen").forEach((s) => s.classList.remove("active"));
  $(screen).classList.add("active");
}

function escapeHtml(t) { return String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

// ---------------------------------------------------------------- audio plumbing

let ctx, micStream, micAnalyser, outAnalyser, recorder, chunks = [];
let noiseFloor = 0.01, threshold = 0.03;

async function initAudio() {
  ctx = new AudioContext();
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const src = ctx.createMediaStreamSource(micStream);
  micAnalyser = ctx.createAnalyser(); micAnalyser.fftSize = 1024;
  src.connect(micAnalyser);
  outAnalyser = ctx.createAnalyser(); outAnalyser.fftSize = 512;
  outAnalyser.connect(ctx.destination);

  // Calibrate background noise for one second
  const samples = [];
  const t0 = performance.now();
  while (performance.now() - t0 < 1000) { samples.push(rms(micAnalyser)); await sleep(50); }
  noiseFloor = samples.reduce((a, b) => a + b, 0) / samples.length;
  threshold = Math.max(0.022, noiseFloor * 3.5);
}

function rms(analyser) {
  const buf = new Float32Array(analyser.fftSize);
  analyser.getFloatTimeDomainData(buf);
  let sum = 0; for (const v of buf) sum += v * v;
  return Math.sqrt(sum / buf.length);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function startRecorder() {
  chunks = [];
  recorder = new MediaRecorder(micStream, { mimeType: "audio/webm;codecs=opus" });
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.start(250);
}
function stopRecorder() {
  return new Promise((resolve) => {
    if (!recorder || recorder.state === "inactive") return resolve(new Blob(chunks, { type: "audio/webm" }));
    recorder.onstop = () => resolve(new Blob(chunks, { type: "audio/webm" }));
    recorder.stop();
  });
}

// ---------------------------------------------------------------- speaking (TTS playback)

let playing = null, speakToken = 0;
const ackBuffers = [];

async function ttsBuffer(text) {
  const r = await fetch("/api/tts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, voice: S.voice }) });
  return ctx.decodeAudioData(await r.arrayBuffer());
}

function playBuffer(buffer) {
  return new Promise((resolve) => {
    const src = ctx.createBufferSource();
    src.buffer = buffer; src.connect(outAnalyser);
    src.onended = () => { playing = null; resolve(); };
    playing = src; src.start();
  });
}

async function speak(sentences, fullText) {
  const token = ++speakToken;
  setState("speaking");
  caption(fullText);
  addTranscript("ai", fullText);
  // Fetch all sentences at once; play them in order as each is ready
  const buffers = sentences.map((s) => ttsBuffer(s).catch(() => null));
  for (const p of buffers) {
    const b = await p;
    if (token !== speakToken) return false;   // interrupted
    if (b) await playBuffer(b);
    if (token !== speakToken) return false;
  }
  return true;
}

function stopSpeaking() { speakToken++; if (playing) { try { playing.stop(); } catch {} playing = null; } }

// ---------------------------------------------------------------- the conversation loop

let runMs = 0;   // consecutive loud frames: a real voice is sustained, a bump or click is not
let speechOn = false, speechStart = 0, lastVoice = 0, voicedMs = 0, bargeMs = 0, interruptedFlag = false, silenceHintShown = false, listenStart = 0;

function setState(state) {
  S.state = state;
  const orb = $("orb"), wrap = orb.parentElement;
  orb.className = "orb" + (state === "listening" ? " listening" : state === "thinking" ? " thinking" : "");
  wrap.classList.toggle("talking", state === "speaking");
  $("stateText").textContent = {
    speaking: `${S.interviewer} is speaking. Interrupt anytime.`,
    listening: "Listening… take your time.",
    thinking: `${S.interviewer} is thinking…`,
    ended: "Interview finished",
  }[state] || "";
}

function caption(text) { $("caption").textContent = text; }

function addTranscript(who, text) {
  const p = document.createElement("p");
  p.className = who === "ai" ? "ai" : "me";
  p.innerHTML = `<b>${who === "ai" ? S.interviewer : "You"}:</b> ${escapeHtml(text)}`;
  $("transcript").appendChild(p);
  $("transcript").scrollTop = 1e9;
}

function beginListening() {
  if (S.state === "ended") return;
  setState("listening");
  speechOn = interruptedFlag; voicedMs = interruptedFlag ? 300 : 0; runMs = 0; silenceHintShown = false;
  listenStart = performance.now();
  if (!interruptedFlag) { startRecorder(); speechStart = 0; }
  lastVoice = performance.now();
}

// 20 times a second: measure the mic and decide what is happening
function tick() {
  if (!micAnalyser || S.state === "ended") return;
  const level = rms(micAnalyser);
  const now = performance.now();
  $("micLevel").style.width = Math.min(100, (level / (threshold * 4)) * 100) + "%";

  // Orb follows whoever is talking
  const out = S.state === "speaking" ? rms(outAnalyser) * 4 : S.state === "listening" ? level / (threshold * 3) : 0;
  $("orb").style.setProperty("--level", Math.min(1, out).toFixed(3));

  if (S.state === "speaking") {
    // Barge-in: the candidate starts talking over the interviewer.
    // Needs a clearly louder, sustained voice so the interviewer's own
    // audio leaking from the speakers doesn't interrupt itself.
    bargeMs = S.allowInterrupt && level > threshold * 2.6 ? bargeMs + 50 : 0;
    if (bargeMs >= 450) {
      bargeMs = 0; stopSpeaking(); interruptedFlag = true;
      startRecorder(); speechStart = now; voicedMs = 300;
      beginListening();
    }
  } else if (S.state === "listening") {
    if (level > threshold) {
      runMs += 50; voicedMs += 50; lastVoice = now;
      if (!speechOn && runMs >= 250) { speechOn = true; speechStart = now - runMs; caption(""); }
    } else {
      runMs = 0;
      // Keep learning the room's background noise while nobody is talking
      if (!speechOn) {
        noiseFloor = noiseFloor * 0.97 + level * 0.03;
        threshold = Math.max(0.022, noiseFloor * 3.5);
      }
    }
    if (speechOn) {
      const talking = now - speechStart;
      if (talking > 600 && now - lastVoice > S.patienceMs) endTurn(false);
      else if (talking > 150000) endTurn(true);          // rambling past 2.5 minutes
    } else if (!silenceHintShown && now - listenStart > 25000) {
      silenceHintShown = true; caption("(Take your time. Answer whenever you're ready, or say 'can you repeat that?')");
    }
  }
}

async function endTurn(rambled) {
  if (S.state !== "listening" || !speechOn) return;
  const seconds = (performance.now() - speechStart) / 1000;

  // Under ~0.8s of actual voice is a cough, a click or noise, not an answer
  if (voicedMs < 800 && !rambled) {
    speechOn = false; voicedMs = 0; runMs = 0;
    await stopRecorder(); startRecorder();
    return;
  }

  setState("thinking");
  const blob = await stopRecorder();
  maybeAck();

  const form = new FormData();
  form.append("session_id", S.session);
  form.append("audio", blob, "answer.webm");
  form.append("seconds", seconds.toFixed(1));
  form.append("rambled", rambled);
  form.append("interrupted", interruptedFlag);
  interruptedFlag = false;

  let data;
  try {
    data = await (await fetch("/api/turn", { method: "POST", body: form })).json();
  } catch (e) {
    caption("Connection problem. Please answer again."); return beginListening();
  }
  if (data.retry) { $("heard").textContent = "I couldn't make out any words. Please say it again, a little closer to the mic."; return beginListening(); }

  addTranscript("me", data.heard);
  $("heard").textContent = `I heard: "${data.heard}"`;
  if (data.stage_index !== undefined) updateStages(data.stage_index);

  const completed = await speak(data.sentences, data.reply);
  if (data.finished) { if (completed) await sleep(600); return finish(); }
  if (completed) beginListening();
}

function maybeAck() {
  // A quick "Mm-hmm" hides thinking time, like a real person would
  if (ackBuffers.length && Math.random() < 0.6) {
    const src = ctx.createBufferSource();
    src.buffer = ackBuffers[Math.floor(Math.random() * ackBuffers.length)];
    src.connect(outAnalyser); src.start();
  }
}

// ---------------------------------------------------------------- stages & timer

function renderStages() {
  $("stages").innerHTML = S.stages.filter((s) => s !== "Wrap-up").map((s, i) =>
    `<span class="${i < S.stageIndex ? "done" : i === S.stageIndex ? "now" : ""}">${s}</span>`).join("");
}
function updateStages(i) { S.stageIndex = i; renderStages(); }
function startTimer() {
  S.started = Date.now();
  S.timerId = setInterval(() => {
    const s = Math.floor((Date.now() - S.started) / 1000);
    $("timer").textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")} / ${S.minutes}:00`;
  }, 1000);
}

// ---------------------------------------------------------------- start / end

$("startBtn").onclick = async () => {
  $("startBtn").disabled = true; $("startBtn").textContent = "Preparing your interviewer…";
  try {
    await initAudio();
    const data = await (await fetch("/api/start", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ role: $("role").value, minutes: S.minutes, voice: S.voice,
        mode: S.mode, coaching: S.coachingMode === "on", focus: [...S.focus] }),
    })).json();
    S.allowInterrupt = S.interruptMode === "on";
    S.session = data.session_id; S.interviewer = data.interviewer; S.stages = data.stages; S.stageIndex = 0;
    $("who").textContent = data.interviewer;
    $("transcript").innerHTML = "";
    show("interview"); renderStages(); startTimer();
    setInterval(tick, 50);
    ["Mm-hmm.", "Okay.", "Mm."].forEach((t) => ttsBuffer(t).then((b) => ackBuffers.push(b)).catch(() => {}));
    if (await speak(data.sentences, data.reply)) beginListening();
  } catch (e) {
    alert("Could not start: " + e.message + "\n\nAllow microphone access and make sure the server is running.");
  } finally {
    $("startBtn").disabled = false; $("startBtn").textContent = "Start interview";
  }
};

$("doneBtn").onclick = () => endTurn(false);
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && S.state === "listening" && document.activeElement.tagName !== "TEXTAREA") { e.preventDefault(); endTurn(false); }
});
$("captionBtn").onclick = () => { S.captions = !S.captions; $("caption").classList.toggle("off", !S.captions); $("captionBtn").textContent = "Captions: " + (S.captions ? "on" : "off"); };
$("transcriptBtn").onclick = () => $("transcript").classList.toggle("open");
$("endBtn").onclick = () => { if (confirm("End the interview and see your debrief?")) finish(); };
$("againBtn").onclick = () => location.reload();

async function finish() {
  if (S.state === "ended") return;
  stopSpeaking(); setState("ended"); clearInterval(S.timerId);
  if (recorder && recorder.state !== "inactive") recorder.stop();
  show("grading");
  try {
    const report = await (await fetch(`/api/end/${S.session}`, { method: "POST" })).json();
    renderReport(report);
  } catch (e) {
    $("report").innerHTML = `<p>Could not build the debrief: ${escapeHtml(e.message)}</p>`;
  }
  show("debrief");
}

// ---------------------------------------------------------------- debrief

const SIGNAL_COLORS = { "Strong hire": "#34d399", "Hire": "#6ea8ff", "Lean hire": "#a78bfa", "Lean no hire": "#fbbf24", "No hire": "#f87171" };
const list = (items) => (items || []).length ? `<ul>${items.map((i) => `<li>${escapeHtml(i)}</li>`).join("")}</ul>` : "";
const scoreColor = (s) => s >= 8 ? "#34d399" : s >= 6 ? "#6ea8ff" : s >= 4 ? "#fbbf24" : "#f87171";

function renderReport(r) {
  const sum = r.summary || {};
  const sig = sum.hire_signal || "";
  const pct = Math.round((r.overall_score || 0) * 10);
  $("report").innerHTML = `
    <div class="hero">
      <div class="ring-score" style="--p:0; --c:${scoreColor(r.overall_score)}"><div><b>${r.overall_score}</b><small>out of 10</small></div></div>
      <div>
        ${sig ? `<span class="signal" style="background:${SIGNAL_COLORS[sig] || "#6ea8ff"}22;color:${SIGNAL_COLORS[sig] || "#6ea8ff"}">${escapeHtml(sig)}</span>` : ""}
        <h1 style="font-size:24px">${escapeHtml(sum.headline || "Interview complete")}</h1>
        <p class="hint">${r.talk.answers} answers · average ${r.talk.avg_answer_seconds}s per answer · ${r.talk.total_fillers} filler words · ${r.minutes_taken} min</p>
        <div class="bars">${Object.entries(r.mode === "drill" ? {} : r.stage_scores).map(([k, v]) =>
          `<div class="b"><span>${escapeHtml(k)}</span><div class="track"><div class="fill" data-w="${v * 10}" style="background:${scoreColor(v)}"></div></div><b>${v}</b></div>`).join("")}</div>
      </div>
    </div>
    ${Object.keys(r.topic_scores || {}).length ? `<div class="panel" style="margin-top:18px"><h2>🧠 Topic mastery (weakest first)</h2><div class="bars">${Object.entries(r.topic_scores).map(([k, v]) =>
      `<div class="b"><span>${escapeHtml(k)}</span><div class="track"><div class="fill" data-w="${v * 10}" style="background:${scoreColor(v)}"></div></div><b>${v}</b></div>`).join("")}</div></div>` : ""}
    <div class="cols">
      <div class="panel"><h2>💪 Strengths</h2>${list(sum.strengths)}</div>
      <div class="panel"><h2>🎯 Improve next</h2>${list(sum.improve)}</div>
      <div class="panel"><h2>📚 Revise these topics</h2>${list(sum.revise_topics)}</div>
    </div>
    <h2>Answer by answer</h2>
    ${r.turns.map((t, i) => {
      const e = t.evaluation || {};
      const v = e.verdict || "ungraded";
      return `<div class="qa">
        <div class="head"><span class="tag">${escapeHtml(t.stage)}${e.topic ? " · " + escapeHtml(e.topic) : ""}</span>
          <span class="pill v-${v}">${v}${e.score != null ? " · " + e.score + "/10" : ""}</span></div>
        <div class="q">Q: ${escapeHtml(t.question)}</div>
        <div class="a">You (${t.answer_seconds}s): "${escapeHtml(t.answer)}"</div>
        ${(e.what_was_good || []).length ? `<div class="good"><h4>What landed</h4>${list(e.what_was_good)}</div>` : ""}
        ${(e.what_was_wrong || []).length ? `<div class="bad"><h4>Not quite right</h4>${list(e.what_was_wrong)}</div>` : ""}
        ${(e.missing_points || []).length ? `<div class="miss"><h4>A strong answer also covers</h4>${list(e.missing_points)}</div>` : ""}
        ${e.model_answer ? `<div class="model"><button class="hear" data-i="${i}">🔊 Hear it</button><h4>Strong answer</h4>${escapeHtml(e.model_answer)}
          <div>${(e.sources || []).map((s) => `<span class="src">📘 ${escapeHtml(s.replace(/^\[|\]$/g, ""))}</span>`).join("")}</div></div>` : ""}
        ${e.delivery_tip ? `<p class="hint">🗣️ ${escapeHtml(e.delivery_tip)}</p>` : ""}
      </div>`;
    }).join("")}`;

  requestAnimationFrame(() => document.querySelectorAll(".fill").forEach((f) => f.style.width = f.dataset.w + "%"));
  animateRing(pct);
  document.querySelectorAll(".hear").forEach((b) => b.onclick = async () => {
    b.textContent = "…"; const t = r.turns[+b.dataset.i].evaluation.model_answer;
    const parts = t.match(/[^.!?]+[.!?]*/g) || [t];
    for (const p of parts) await playBuffer(await ttsBuffer(p.trim()));
    b.textContent = "🔊 Hear it";
  });
}

function animateRing(target) {
  const el = document.querySelector(".ring-score"); let p = 0;
  const step = () => { p = Math.min(target, p + 2); el.style.setProperty("--p", p); if (p < target) requestAnimationFrame(step); };
  step();
}

// ---------------------------------------------------------------- microphone test

$("micTestBtn").onclick = async () => {
  const btn = $("micTestBtn"), out = $("micTestResult");
  try {
    btn.disabled = true;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    const testCtx = new AudioContext();
    const an = testCtx.createAnalyser(); an.fftSize = 1024;
    testCtx.createMediaStreamSource(stream).connect(an);
    const rec = new MediaRecorder(stream, { mimeType: "audio/webm;codecs=opus" }); const parts = [];
    rec.ondataavailable = (e) => e.data.size && parts.push(e.data);
    rec.start(250);
    let peak = 0, quiet = 1;
    for (let i = 5; i > 0; i--) {
      btn.textContent = `Speak now: "MCP connects agents to tools"... ${i}`;
      for (let j = 0; j < 20; j++) { const l = rms(an); peak = Math.max(peak, l); quiet = Math.min(quiet, l); await sleep(50); }
    }
    const blob = await new Promise((r) => { rec.onstop = () => r(new Blob(parts, { type: "audio/webm" })); rec.stop(); });
    stream.getTracks().forEach((t) => t.stop()); testCtx.close();
    btn.textContent = "Checking…";
    const form = new FormData(); form.append("audio", blob, "test.webm");
    const res = await (await fetch("/api/transcribe", { method: "POST", body: form })).json();
    const noisy = quiet > 0.02, soft = peak < 0.05;
    out.innerHTML = `<b>I heard:</b> "${escapeHtml(res.text || "(nothing clear)")}"<br>` +
      `Voice level: ${soft ? "⚠️ too quiet, move closer to the mic" : "✅ good"} · Background: ${noisy ? "⚠️ noisy, find a quieter spot or turn off TV/videos" : "✅ quiet"}`;
  } catch (e) {
    out.textContent = "Microphone test failed: " + e.message;
  } finally {
    btn.disabled = false; btn.textContent = "🎙️ Test my microphone";
  }
};
