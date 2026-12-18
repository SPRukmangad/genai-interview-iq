// Interview IQ - Learn mode, readiness dashboard and interview rating.
// Uses $, S, show, escapeHtml, sleep, animateRing-style helpers from app.js.

const L = { saved: false, topic: null, lesson: null, steps: [], i: 0, answers: {}, xp: 0, streak: 0, readiness: null };
const pctColor = (p) => p >= 80 ? "#34d399" : p >= 60 ? "#6ea8ff" : p >= 35 ? "#fbbf24" : p > 0 ? "#f87171" : "#3b4a70";
const STATUS_EMOJI = { "Interview-ready": "🟢", "Almost there": "🔵", "Learning": "🟡", "Weak": "🔴", "Not started": "⚪" };

// ---------------------------------------------------------------- navigation

const baseShow = show;
show = function (screen) {
  baseShow(screen);
  $("appbar").classList.toggle("hidden", ["interview", "grading", "lesson", "explain"].includes(screen));
  document.querySelectorAll("#nav button").forEach((b) => b.classList.toggle("on", b.dataset.screen === screen));
  window.scrollTo(0, 0);
};

function go(where) {
  if (where === "learn") openLearn();
  else if (where === "ready") openReadiness();
  else if (where === "home") openHome();
  else if (where === "drill") { show("setup"); $("mode").querySelector('[data-v="drill"]').click(); toast("Pick 1–4 topics, then press Start"); }
  else if (where === "mock") { show("setup"); $("mode").querySelector('[data-v="interview"]').click(); }
  else show("setup");
}
document.querySelectorAll("#nav button").forEach((b) => b.onclick = () => go(b.dataset.screen));
document.querySelectorAll("[data-go]").forEach((el) => el.onclick = () => go(el.dataset.go));

function toast(text) {
  const t = $("toast"); t.textContent = text; t.classList.add("show");
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), 3200);
}

async function getReadiness() {
  L.readiness = await (await fetch("/api/readiness")).json();
  $("readyPill").textContent = `${L.readiness.overall}% ready`;
  $("readyPill").style.borderColor = pctColor(L.readiness.overall);
  return L.readiness;
}

function nextCards(r, el) {
  el.innerHTML = r.next.map((n) => `
    <div class="next-card" data-topic="${escapeHtml(n.topic)}" data-action="${n.action}">
      <small>Up next · ${n.action === "drill" ? "🎙️ voice drill" : "📺 watch + quiz"}</small>
      <b>${escapeHtml(n.topic)}</b><span class="hint">${escapeHtml(n.why)}</span>
    </div>`).join("");
  el.querySelectorAll(".next-card").forEach((c) => c.onclick = () =>
    c.dataset.action === "drill" ? startDrill(c.dataset.topic) : openLesson(c.dataset.topic));
}

// ---------------------------------------------------------------- home

async function openHome() {
  show("home");
  const r = await getReadiness();
  $("homeRingVal").textContent = r.overall + "%";
  $("homeRing").style.setProperty("--c", pctColor(r.overall));
  $("homeRingText").textContent = `${STATUS_EMOJI[r.status]} ${r.status} · ${r.ready_topics}/${r.total_topics} topics ready`;
  let p = 0; const step = () => { p = Math.min(r.overall, p + 1); $("homeRing").style.setProperty("--p", p); if (p < r.overall) requestAnimationFrame(step); };
  step();
  nextCards(r, $("homeNext"));
}

const SUGGESTIONS = ["How the ReAct agent loop works", "How MCP host, client and server talk", "How hybrid search with RRF works",
  "How HNSW vector search works", "How self-attention works", "A2A task lifecycle between agents", "How LLM-as-judge evals work",
  "How a production RAG pipeline works", "How prompt injection attacks an agent", "How AgentCore Runtime, Memory and Gateway fit"];

function askBox(input, button) {
  const run = () => { const q = input.value.trim(); if (q.length >= 3) openExplainer(q); else toast("Type a concept to explain"); };
  button.onclick = run;
  input.onkeydown = (e) => { if (e.key === "Enter") run(); };
}

// ---------------------------------------------------------------- topic picker

async function openLearn() {
  show("learn");
  const r = await getReadiness();
  $("suggest").innerHTML = SUGGESTIONS.map((t) => `<button>▶ ${escapeHtml(t)}</button>`).join("");
  $("suggest").querySelectorAll("button").forEach((b) => b.onclick = () => openExplainer(b.textContent.slice(2)));
  nextCards(r, $("learnNext"));

  $("topicGrid").innerHTML = r.topics.map((t, i) => `
    <div class="tile" style="animation-delay:${i * 40}ms">
      <h3>${escapeHtml(t.topic)}</h3>
      <span class="status" style="color:${pctColor(t.score)}">${STATUS_EMOJI[t.status]} ${t.status} · ${t.score}%</span>
      <div class="meter"><div data-w="${t.score}" style="background:${pctColor(t.score)}"></div></div>
      <div class="meta">Quiz: ${t.quiz == null ? "–" : t.quiz + "%"} · Interview: ${t.interview == null ? "–" : t.interview + "%"}</div>
      <div class="acts">
        <button class="ghost" data-watch="${escapeHtml(t.topic)}">📺 Watch</button>
        <button class="ghost" data-learn="${escapeHtml(t.topic)}">📚 Learn</button>
        <button class="ghost" data-drill="${escapeHtml(t.topic)}">🎙️ Drill</button>
      </div>
    </div>`).join("");
  $("topicGrid").querySelectorAll("[data-watch]").forEach((b) => b.onclick = () => openExplainer(b.dataset.watch));
  $("topicGrid").querySelectorAll("[data-learn]").forEach((b) => b.onclick = () => openLesson(b.dataset.learn));
  $("topicGrid").querySelectorAll("[data-drill]").forEach((b) => b.onclick = () => startDrill(b.dataset.drill));
  requestAnimationFrame(() => document.querySelectorAll("#topicGrid .meter div").forEach((d) => d.style.width = d.dataset.w + "%"));
}

// Prepare the voice coach for a topic drill with coaching on
function startDrill(topic) {
  show("setup");
  $("mode").querySelector('[data-v="drill"]').click();
  $("coaching").querySelector('[data-v="on"]').click();
  S.focus = new Set([topic]);
  $("topics").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.textContent === topic));
  $("status").textContent = `Ready to drill "${topic}" by voice. Press Start interview.`;
  $("startBtn").scrollIntoView({ behavior: "smooth", block: "center" });
}

// ---------------------------------------------------------------- lesson

async function openLesson(topic) {
  L.topic = topic; L.i = 0; L.answers = {}; L.saved = false; L.xp = 0; L.streak = 0;
  show("lesson");
  $("lessonTitle").textContent = topic;
  $("xp").textContent = "⚡ 0 XP";
  $("dots").innerHTML = "";
  $("lessonStage").innerHTML = `<div class="card loading-card"><div class="orb thinking big"></div>
    <h2>Building your lesson from your notes…</h2><p class="hint">First time takes ~10 seconds. After that it opens instantly.</p></div>`;
  try {
    const res = await fetch(`/api/learn/${encodeURIComponent(topic)}`);
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    L.lesson = await res.json();
  } catch (e) {
    $("lessonStage").innerHTML = `<div class="card"><h2>Couldn't build the lesson</h2><p>${escapeHtml(e.message)}</p>
      <p class="hint">Probably the free-tier rate limit. Wait a minute and try again.</p></div>`;
    return;
  }
  const les = L.lesson;
  L.steps = [
    { kind: "intro" },
    ...les.cards.map((c) => ({ kind: "card", c })),
    ...(les.flow?.length ? [{ kind: "flow" }] : []),
    ...(les.pitfalls?.length ? [{ kind: "pitfalls" }] : []),
    ...les.quiz.map((q, n) => ({ kind: "quiz", q, n })),
    { kind: "result" },
  ];
  render(1);
}

function renderDots() {
  $("dots").innerHTML = L.steps.map((s, k) => {
    let cls = k < L.i ? "done" : k === L.i ? "now" : "";
    if (s.kind === "quiz" && L.answers[s.n] !== undefined) cls = L.answers[s.n] === s.q.answer ? "right" : "wrong";
    return `<span class="${cls}"></span>`;
  }).join("");
}

function render(direction) {
  const step = L.steps[L.i];
  const les = L.lesson;
  let html = "";

  if (step.kind === "intro") {
    html = `<div class="card"><span class="emoji">🎯</span><h2>${escapeHtml(les.topic)}</h2>
      <p class="simple">${escapeHtml(les.tagline || "")}</p>
      <p class="hint">${les.cards.length} concept cards → how it fits together → common traps → ${les.quiz.length}-question quiz.</p>
      <div>${(les.sources || []).map((s) => `<span class="src">📘 ${escapeHtml(s)}</span>`).join("")}</div>
      <button class="ghost" id="watchFirst" style="margin-top:14px">📺 Watch the animated explainer first</button></div>`;
  } else if (step.kind === "card") {
    const c = step.c;
    html = `<div class="card"><span class="emoji">${escapeHtml(c.emoji || "💡")}</span><h2>${escapeHtml(c.title)}</h2>
      <p class="simple">${escapeHtml(c.simple)}</p>
      ${c.analogy ? `<div class="analogy">${escapeHtml(c.analogy)}</div>` : ""}
      <ul class="points">${(c.points || []).map((p, k) => `<li style="animation-delay:${300 + k * 180}ms">${escapeHtml(p)}</li>`).join("")}</ul>
      ${c.say_it ? `<div class="say"><b>🎤 Say it:</b><span>${escapeHtml(c.say_it)}</span><button class="hear" data-say="1">🔊 Hear it</button></div>` : ""}</div>`;
  } else if (step.kind === "flow") {
    html = `<div class="card"><span class="emoji">🔗</span><h2>How it all fits together</h2><div class="flow">
      ${les.flow.map((f, k) => `${k ? `<div class="arrow" style="animation-delay:${k * 350 - 150}ms">↓</div>` : ""}
        <div class="step" style="animation-delay:${k * 350}ms">${escapeHtml(f)}</div>`).join("")}</div></div>`;
  } else if (step.kind === "pitfalls") {
    html = `<div class="card"><span class="emoji">⚠️</span><h2>Traps interviewers love</h2>
      <p class="hint">Tap each card to flip it.</p><div class="flips">
      ${les.pitfalls.map((p) => {
        let wrong = p.wrong, fix = p.right;
        if (!wrong) { const parts = String(p).split(/\s(?:→|->|–|—)\s|;\s/); wrong = parts[0]; fix = parts.slice(1).join(" ") || p; }
        return `<div class="flip"><div class="inner"><div class="face front">❌ ${escapeHtml(wrong)}</div>
          <div class="face back">✅ ${escapeHtml(fix)}</div></div></div>`;
      }).join("")}</div></div>`;
  } else if (step.kind === "quiz") {
    const q = step.q, picked = L.answers[step.n];
    html = `<div class="card quiz"><span class="tag">Question ${step.n + 1} of ${les.quiz.length}
        ${L.streak >= 2 ? ` · <span class="streak">🔥 ${L.streak} in a row</span>` : ""}</span>
      <div class="q">${escapeHtml(q.q)}</div>
      <div class="opts">${q.options.map((o, k) => {
        let cls = "";
        if (picked !== undefined) cls = k === q.answer ? "right" : k === picked ? "wrong" : "";
        return `<button class="opt ${cls}" data-k="${k}" ${picked !== undefined ? "disabled" : ""}><kbd>${k + 1}</kbd>${escapeHtml(o)}</button>`;
      }).join("")}</div>
      ${picked !== undefined ? `<div class="why">${picked === q.answer ? "✅ <b>Correct!</b> " : "❌ <b>Not quite.</b> "}${escapeHtml(q.why)}</div>` : ""}</div>`;
  } else {
    const total = les.quiz.length;
    const correct = les.quiz.filter((q, n) => L.answers[n] === q.answer).length;
    const pct = total ? Math.round(100 * correct / total) : 0;
    html = `<div class="card result">
      <div class="ring-score" style="--p:0; --c:${pctColor(pct)}"><div><b>${correct}/${total}</b><small>${pct}% · ⚡ ${L.xp} XP</small></div></div>
      <h2>${pct >= 85 ? "Nailed it! 🏆" : pct >= 60 ? "Solid. A couple of gaps to close." : "Good start. Review the cards and retry."}</h2>
      <p class="hint">How confident do you feel explaining this in an interview?</p>
      <div class="conf" id="conf">${["Lost", "Shaky", "Okay", "Good", "Nailed it"].map((t, k) =>
        `<button data-l="${k + 1}">${k + 1} · ${t}</button>`).join("")}</div>
      <div class="lesson-nav" style="justify-content:center;gap:10px">
        <button class="ghost" id="retryQuiz">🔁 Retry quiz</button>
        <button class="primary slim" id="drillNow">🎙️ Now say it out loud (voice drill)</button>
      </div></div>`;
  }

  $("lessonStage").innerHTML = html;
  const card = $("lessonStage").firstElementChild;
  card.classList.add(direction < 0 ? "in-left" : "in-right");
  renderDots();

  $("prevBtn").style.visibility = L.i === 0 ? "hidden" : "visible";
  $("nextBtn").style.visibility = step.kind === "result" ? "hidden" : "visible";
  $("nextBtn").disabled = step.kind === "quiz" && L.answers[step.n] === undefined;
  $("nextBtn").textContent = L.steps[L.i + 1]?.kind === "quiz" && step.kind !== "quiz" ? "Start the quiz →" : "Next →";

  card.querySelectorAll(".flip").forEach((f) => f.onclick = () => f.classList.toggle("open"));
  card.querySelectorAll(".opt").forEach((b) => b.onclick = () => answer(+b.dataset.k));
  const watch = card.querySelector("#watchFirst");
  if (watch) watch.onclick = () => openExplainer(L.topic, "lesson");
  const hear = card.querySelector("[data-say]");
  if (hear) hear.onclick = () => sayAloud(step.c.say_it, hear);

  if (step.kind === "result") finishQuiz(card);
}

function answer(k) {
  const step = L.steps[L.i];
  if (step.kind !== "quiz" || L.answers[step.n] !== undefined) return;
  L.answers[step.n] = k;
  if (k === step.q.answer) {
    L.streak++; L.xp += 10 + (L.streak >= 3 ? 5 : 0);
    $("xp").classList.add("bump"); setTimeout(() => $("xp").classList.remove("bump"), 250);
    if (L.streak >= 3) confetti(60);
  } else L.streak = 0;
  $("xp").textContent = `⚡ ${L.xp} XP`;
  render(0);
}

async function finishQuiz(card) {
  const les = L.lesson, total = les.quiz.length;
  const correct = les.quiz.filter((q, n) => L.answers[n] === q.answer).length;
  const pct = total ? Math.round(100 * correct / total) : 0;
  const el = card.querySelector(".ring-score"); let p = 0;
  const step = () => { p = Math.min(pct, p + 2); el.style.setProperty("--p", p); if (p < pct) requestAnimationFrame(step); };
  step();
  if (pct >= 85) confetti(160);
  if (Object.keys(L.answers).length === total && !L.saved) {
    L.saved = true;
    await fetch("/api/quiz", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic: L.topic, correct, total }) });
  }
  card.querySelectorAll("#conf button").forEach((b) => b.onclick = async () => {
    card.querySelectorAll("#conf button").forEach((x) => x.classList.remove("on")); b.classList.add("on");
    await fetch("/api/confidence", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic: L.topic, level: +b.dataset.l }) });
  });
  card.querySelector("#retryQuiz").onclick = () => {
    L.answers = {}; L.streak = 0; L.saved = false;
    L.i = L.steps.findIndex((s) => s.kind === "quiz"); render(1);
  };
  card.querySelector("#drillNow").onclick = () => startDrill(L.topic);
}

function move(delta) {
  const next = L.i + delta;
  if (next < 0 || next >= L.steps.length) return;
  const step = L.steps[L.i];
  if (delta > 0 && step.kind === "quiz" && L.answers[step.n] === undefined) return;
  L.i = next; render(delta);
}

$("prevBtn").onclick = () => move(-1);
$("nextBtn").onclick = () => move(1);
$("lessonBack").onclick = () => openLearn();
document.addEventListener("keydown", (e) => {
  if (!$("lesson").classList.contains("active")) return;
  if (e.key === "ArrowRight") move(1);
  else if (e.key === "ArrowLeft") move(-1);
  else if (/^[1-4]$/.test(e.key)) answer(+e.key - 1);
});

async function sayAloud(text, btn) {
  btn.textContent = "…";
  try {
    const r = await fetch("/api/tts", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, voice: S.voice }) });
    const audio = new Audio(URL.createObjectURL(await r.blob()));
    await audio.play();
    await new Promise((res) => audio.onended = res);
  } finally { btn.textContent = "🔊 Hear it"; }
}

// ---------------------------------------------------------------- confetti

function confetti(n) {
  const cv = $("confetti"), c = cv.getContext("2d");
  cv.width = innerWidth; cv.height = innerHeight;
  const colors = ["#6ea8ff", "#a78bfa", "#34d399", "#fbbf24", "#f87171"];
  const parts = Array.from({ length: n }, () => ({
    x: innerWidth / 2, y: innerHeight / 2, vx: (Math.random() - .5) * 16, vy: -Math.random() * 14 - 4,
    r: Math.random() * 6 + 3, col: colors[Math.floor(Math.random() * colors.length)], rot: Math.random() * 6,
  }));
  let frames = 0;
  (function tickConfetti() {
    c.clearRect(0, 0, cv.width, cv.height);
    for (const p of parts) {
      p.vy += .4; p.x += p.vx; p.y += p.vy; p.rot += .2;
      c.save(); c.translate(p.x, p.y); c.rotate(p.rot); c.fillStyle = p.col; c.fillRect(-p.r, -p.r / 2, p.r * 2, p.r); c.restore();
    }
    if (++frames < 110) requestAnimationFrame(tickConfetti); else c.clearRect(0, 0, cv.width, cv.height);
  })();
}

// ---------------------------------------------------------------- readiness

async function openReadiness() {
  show("ready");
  const r = await getReadiness();
  $("readyReport").innerHTML = `
    <div class="ready-hero">
      <div class="ring-score" style="--p:0; --c:${pctColor(r.overall)}"><div><b>${r.overall}%</b><small>interview ready</small></div></div>
      <div>
        <p class="big"><b>${STATUS_EMOJI[r.status]} ${r.status}</b></p>
        <p>${r.ready_topics} of ${r.total_topics} topics interview-ready · ${r.quizzes_taken} quizzes taken${r.average_rating ? ` · your average interview rating ${r.average_rating}★` : ""}</p>
        <p class="hint">Each topic: interview scores (latest counts most) × 65% + best recent quiz × 35%.
          Quiz alone caps at 60%, because knowing it on paper isn't the same as saying it under pressure.</p>
        <div class="next-strip">${r.next.map((n) => `<div class="next-card" data-topic="${escapeHtml(n.topic)}" data-action="${n.action}">
          <small>Do next · ${n.action === "drill" ? "🎙️ drill" : "📚 learn"}</small><b>${escapeHtml(n.topic)}</b></div>`).join("")}</div>
      </div>
    </div>
    <table class="ready-table">
      <tr><th>Topic</th><th>Readiness</th><th></th><th>Quiz</th><th>Interview</th><th>Confidence</th><th></th></tr>
      ${[...r.topics].sort((a, b) => a.score - b.score).map((t) => `<tr>
        <td>${STATUS_EMOJI[t.status]} ${escapeHtml(t.topic)}</td>
        <td><div class="meter"><div data-w="${t.score}" style="background:${pctColor(t.score)}"></div></div></td>
        <td><b>${t.score}%</b></td>
        <td>${t.quiz == null ? "–" : t.quiz + "%"} <small class="hint">(${t.quizzes_done})</small></td>
        <td>${t.interview == null ? "–" : t.interview + "%"} <small class="hint">(${t.interviews_done})</small></td>
        <td>${t.confidence ? "★".repeat(t.confidence) : "–"}</td>
        <td><button class="ghost" data-learn="${escapeHtml(t.topic)}">📚</button> <button class="ghost" data-drill="${escapeHtml(t.topic)}">🎙️</button></td>
      </tr>`).join("")}
    </table>`;
  const el = document.querySelector("#readyReport .ring-score"); let p = 0;
  const step = () => { p = Math.min(r.overall, p + 1); el.style.setProperty("--p", p); if (p < r.overall) requestAnimationFrame(step); };
  step();
  requestAnimationFrame(() => document.querySelectorAll("#readyReport .meter div").forEach((d) => d.style.width = d.dataset.w + "%"));
  document.querySelectorAll("#readyReport [data-learn]").forEach((b) => b.onclick = () => openLesson(b.dataset.learn));
  document.querySelectorAll("#readyReport [data-drill]").forEach((b) => b.onclick = () => startDrill(b.dataset.drill));
  document.querySelectorAll("#readyReport .next-card").forEach((c) => c.onclick = () =>
    c.dataset.action === "drill" ? startDrill(c.dataset.topic) : openLesson(c.dataset.topic));
}

// ---------------------------------------------------------------- rate an interview

document.querySelectorAll("#stars button").forEach((b) => {
  b.onmouseenter = () => document.querySelectorAll("#stars button").forEach((x) => x.classList.toggle("on", +x.dataset.s <= +b.dataset.s));
  b.onclick = async () => {
    S.rating = +b.dataset.s;
    await saveRating();
  };
});
$("stars").onmouseleave = () => document.querySelectorAll("#stars button").forEach((x) => x.classList.toggle("on", +x.dataset.s <= (S.rating || 0)));
$("rateComment").onchange = () => S.rating && saveRating();

async function saveRating() {
  if (!S.session) return;
  await fetch("/api/rate", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: S.session, stars: S.rating, comment: $("rateComment").value }) });
  $("rateMsg").textContent = `Saved: ${S.rating}★. Thanks! This helps tune the interviewer.`;
}

$("toReadyBtn").onclick = () => openReadiness();

askBox($("askInput"), $("askBtn"));
askBox($("homeAsk"), $("homeAskBtn"));
openHome();
