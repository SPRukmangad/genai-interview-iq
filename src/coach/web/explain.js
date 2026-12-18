// Interview IQ - animated, narrated diagram explainers.
// The server returns a "scene": nodes on a 5x4 grid and steps. Each step
// says something (narration) and changes the diagram (show nodes, draw
// arrows, send data packets along them, highlight). We draw it in SVG with
// pseudo-3D shapes and speak it with the browser's speech engine.

const X = { scene: null, i: 0, playing: false, token: 0, from: "learn", voiceOn: true, edges: {}, shown: new Set(), loops: [] };
const NS = "http://www.w3.org/2000/svg";

const KIND = {
  user:    { icon: "👤", color: "#34d399" },
  agent:   { icon: "🤖", color: "#a78bfa" },
  llm:     { icon: "🧠", color: "#f472b6" },
  tool:    { icon: "🛠️", color: "#fbbf24" },
  db:      { icon: "🗄️", color: "#38bdf8" },
  server:  { icon: "🖥️", color: "#6ea8ff" },
  doc:     { icon: "📄", color: "#e2e8f0" },
  process: { icon: "⚙️", color: "#818cf8" },
  memory:  { icon: "💾", color: "#2dd4bf" },
  layer:   { icon: "🧱", color: "#fb923c" },
};

const W = 150, H = 66, D = 14;                      // node size and 3D depth
const pos = (n) => ({ x: 110 + (n.col - 1) * 195, y: 95 + (n.row - 1) * 125 });

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function shade(hex, f) {
  const n = parseInt(hex.slice(1), 16);
  const c = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => Math.round(f < 0 ? v * (1 + f) : v + (255 - v) * f));
  return `rgb(${c.join(",")})`;
}

// ---------------------------------------------------------------- shapes

function box3d(g, x, y, w, h, color, fillAlpha = 0.22) {
  el("polygon", { points: `${x},${y} ${x + D},${y - D} ${x + w + D},${y - D} ${x + w},${y}`, fill: shade(color, -0.25), opacity: 0.9 }, g);
  el("polygon", { points: `${x + w},${y} ${x + w + D},${y - D} ${x + w + D},${y + h - D} ${x + w},${y + h}`, fill: shade(color, -0.55), opacity: 0.9 }, g);
  el("rect", { x, y, width: w, height: h, rx: 6, fill: color, "fill-opacity": fillAlpha, stroke: color, "stroke-width": 2 }, g);
}

function drawShape(g, n) {
  const { x, y } = pos(n), k = KIND[n.kind], c = k.color;
  const l = x - W / 2, t = y - H / 2;

  if (n.kind === "db" || n.kind === "memory") {
    const rx = W / 2 - 8, ry = 12;
    el("path", { d: `M${l + 8},${t + 6} v${H - 12} a${rx},${ry} 0 0 0 ${rx * 2},0 v${-(H - 12)}`, fill: c, "fill-opacity": 0.2, stroke: c, "stroke-width": 2 }, g);
    el("ellipse", { cx: x, cy: t + 6, rx, ry, fill: shade(c, -0.3), stroke: c, "stroke-width": 2 }, g);
  } else if (n.kind === "layer") {
    for (let k2 = 2; k2 >= 0; k2--) box3d(g, l + k2 * 7, t - 10 + k2 * 10, W - 14, H - 26, c, 0.16 + (2 - k2) * 0.08);
  } else if (n.kind === "llm") {
    const r = 40, pts = [...Array(6)].map((_, a) => `${x + (r + 34) * Math.cos(Math.PI / 3 * a)},${y + r * 0.85 * Math.sin(Math.PI / 3 * a)}`).join(" ");
    el("polygon", { points: pts, fill: c, "fill-opacity": 0.2, stroke: c, "stroke-width": 2 }, g);
  } else if (n.kind === "user") {
    el("rect", { x: l + 10, y: t, width: W - 20, height: H, rx: H / 2, fill: c, "fill-opacity": 0.2, stroke: c, "stroke-width": 2 }, g);
  } else if (n.kind === "doc") {
    el("path", { d: `M${l + 15},${t} h${W - 50} l20,20 v${H - 20} h${-(W - 30)} z`, fill: c, "fill-opacity": 0.14, stroke: c, "stroke-width": 2 }, g);
    el("path", { d: `M${l + W - 35},${t} v20 h20`, fill: "none", stroke: c, "stroke-width": 2 }, g);
  } else {
    box3d(g, l, t, W, H, c);
  }

  const label = el("text", { x, y: y + 6, "text-anchor": "middle", class: "node-label" }, g);
  label.textContent = `${k.icon} ${n.label}`;
}

// ---------------------------------------------------------------- scene building

function svg() { return $("scene"); }

function resetScene() {
  X.loops.forEach(clearInterval); X.loops = [];
  X.edges = {}; X.shown = new Set();
  const s = svg(); s.innerHTML = "";
  const defs = el("defs", {}, s);
  const m = el("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
  el("path", { d: "M0,0 L10,5 L0,10 z", fill: "#9fb6e8" }, m);
  const glow = el("filter", { id: "glow", x: "-50%", y: "-50%", width: "200%", height: "200%" }, defs);
  el("feGaussianBlur", { stdDeviation: 6, result: "b" }, glow);
  const merge = el("feMerge", {}, glow); el("feMergeNode", { in: "b" }, merge); el("feMergeNode", { in: "SourceGraphic" }, merge);
  // faint dotted floor grid for depth
  const grid = el("g", { class: "floor" }, s);
  for (let gx = 40; gx < 1000; gx += 40) for (let gy = 30; gy < 560; gy += 40) el("circle", { cx: gx, cy: gy, r: 1.2 }, grid);
  el("g", { id: "edgeLayer" }, s); el("g", { id: "nodeLayer" }, s); el("g", { id: "packetLayer" }, s);
}

function node(id) { return X.scene.nodes.find((n) => n.id === id); }

function showNode(id, animate) {
  if (X.shown.has(id)) return;
  const n = node(id); if (!n) return;
  X.shown.add(id);
  const g = el("g", { class: "node" + (animate ? " pop" : ""), "data-id": id }, $("nodeLayer"));
  drawShape(g, n);
}

function edgePath(a, b, bend) {
  const p = pos(node(a)), q = pos(node(b));
  const dx = q.x - p.x, dy = q.y - p.y, len = Math.hypot(dx, dy) || 1;
  const cut = (ux, uy) => Math.min(Math.abs(82 / (ux || 1e-6)), Math.abs(44 / (uy || 1e-6)));
  const ux = dx / len, uy = dy / len, c1 = cut(ux, uy), c2 = cut(ux, uy) + 6;
  const sx = p.x + ux * c1, sy = p.y + uy * c1, ex = q.x - ux * c2, ey = q.y - uy * c2;
  const mx = (sx + ex) / 2 - uy * bend, my = (sy + ey) / 2 + ux * bend;
  return { d: `M${sx},${sy} Q${mx},${my} ${ex},${ey}`, mx: (sx + 2 * mx + ex) / 4, my: (sy + 2 * my + ey) / 4 };
}

function connect(a, b, label, animate) {
  const key = `${a}>${b}`;
  if (X.edges[key]) return X.edges[key];
  showNode(a, animate); showNode(b, animate);
  const reverse = X.edges[`${b}>${a}`];
  const na = node(a), nb = node(b);
  // Arrows that skip over a column in the same row would cut through a box: arc them
  const skips = Math.abs(na.col - nb.col) > 1.7 && Math.abs(na.row - nb.row) < 0.6;
  const bend = reverse ? 26 : skips ? -55 : 0;
  if (reverse && !reverse.bent) {                     // two-way traffic: bend both arrows apart
    const r = edgePath(b, a, 26); reverse.path.setAttribute("d", r.d); reverse.bent = true;
    if (reverse.label) reverse.label.setAttribute("transform", `translate(${r.mx},${r.my - 8})`);
  }
  const { d, mx, my } = edgePath(a, b, bend);
  const g = el("g", { class: "edge" }, $("edgeLayer"));
  const path = el("path", { d, fill: "none", stroke: "#9fb6e8", "stroke-width": 2.2, "marker-end": "url(#arrow)" }, g);
  if (animate) {
    const L = path.getTotalLength();
    path.style.strokeDasharray = L; path.style.strokeDashoffset = L;
    requestAnimationFrame(() => { path.style.transition = "stroke-dashoffset 0.9s ease"; path.style.strokeDashoffset = 0; });
    setTimeout(() => { path.style.strokeDasharray = ""; }, 1000);
  }
  let lab = null;
  if (label) {
    lab = el("g", { transform: `translate(${mx},${my - 8})`, class: "edge-label" + (animate ? " fadein" : "") }, g);
    const t = el("text", { "text-anchor": "middle", y: 4 }, lab); t.textContent = label;
    const w = label.length * 7 + 14;
    lab.insertBefore(el("rect", { x: -w / 2, y: -10, width: w, height: 20, rx: 10 }), t);
  }
  return (X.edges[key] = { path, label: lab, bent: !!reverse });
}

function packet(a, b) {
  let e = X.edges[`${a}>${b}`], reverse = false;
  if (!e && X.edges[`${b}>${a}`]) { e = X.edges[`${b}>${a}`]; reverse = true; }
  if (!e) e = connect(a, b, "", true);
  const L = e.path.getTotalLength();
  const dot = el("circle", { r: 7, class: "packet", fill: KIND[node(a).kind].color, filter: "url(#glow)" }, $("packetLayer"));
  const t0 = performance.now(), dur = 1100;
  (function move(now) {
    const f = Math.min(1, (now - t0) / dur), ease = f < .5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
    const pt = e.path.getPointAtLength((reverse ? 1 - ease : ease) * L);
    dot.setAttribute("cx", pt.x); dot.setAttribute("cy", pt.y);
    if (f < 1) requestAnimationFrame(move); else dot.remove();
  })(t0);
}

function applyStep(step, animate) {
  step.show.forEach((id) => showNode(id, animate));
  step.connect.forEach(([a, b, label]) => connect(a, b, label, animate));
}

function focusNodes(ids) {
  document.querySelectorAll("#nodeLayer .node").forEach((g) => {
    g.classList.toggle("focus", ids.includes(g.dataset.id));
    g.classList.toggle("dim", ids.length > 0 && !ids.includes(g.dataset.id));
  });
}

// Draw everything up to step i instantly, then animate step i
function renderStep(i) {
  resetScene();
  X.scene.steps.slice(0, i).forEach((s) => applyStep(s, false));
  const step = X.scene.steps[i];
  applyStep(step, true);
  focusNodes(step.focus);

  $("sceneNote").textContent = step.note || "";
  $("sceneNote").classList.toggle("show", !!step.note);
  $("sceneNote").style.animation = "none"; void $("sceneNote").offsetWidth; $("sceneNote").style.animation = "";

  if (step.flow.length) {
    const run = () => step.flow.forEach(([a, b], k) => setTimeout(() => packet(a, b), 350 + k * 700));
    setTimeout(run, 500);
    X.loops.push(setInterval(run, 900 + step.flow.length * 700 + 1200));
  }
  document.querySelectorAll("#timeline span").forEach((s, k) => s.className = k < i ? "done" : k === i ? "now" : "");
}

// ---------------------------------------------------------------- narration

let bestVoice = null;
function pickVoice() {
  const voices = speechSynthesis.getVoices().filter((v) => v.lang.startsWith("en"));
  const score = (v) => (/natural|neural/i.test(v.name) ? 4 : 0) + (/online/i.test(v.name) ? 2 : 0) +
    (/google/i.test(v.name) ? 2 : 0) + (/en-(US|GB|IN)/.test(v.lang) ? 1 : 0) + (/aria|jenny|sonia|neerja|libby/i.test(v.name) ? 1 : 0);
  bestVoice = voices.sort((a, b) => score(b) - score(a))[0] || null;
}
if ("speechSynthesis" in window) { pickVoice(); speechSynthesis.onvoiceschanged = pickVoice; }

function showNarration(text, upto = -1) {
  const words = text.split(/(\s+)/);
  let chars = 0;
  $("narration").innerHTML = words.map((w) => {
    const start = chars; chars += w.length;
    return /\s/.test(w) ? w : `<span class="${start <= upto ? "said" : ""}">${escapeHtml(w)}</span>`;
  }).join("");
}

function narrate(text, token) {
  showNarration(text);
  const readMs = Math.max(2500, text.split(/\s+/).length * 380);
  if (!X.voiceOn || !("speechSynthesis" in window) || !bestVoice)
    return new Promise((r) => setTimeout(r, readMs));
  const started = performance.now();
  return new Promise((resolve) => {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.voice = bestVoice; u.rate = 1.0; u.pitch = 1.0;
    u.onboundary = (e) => { if (token === X.token) showNarration(text, e.charIndex); };
    // If speech fails or ends instantly (no voice installed), still give reading time
    const done = () => { clearTimeout(guard); setTimeout(resolve, Math.max(0, readMs * 0.8 - (performance.now() - started))); };
    const guard = setTimeout(done, readMs * 2.5 + 4000);  // some voices never fire onend
    u.onend = done; u.onerror = done;
    speechSynthesis.speak(u);
  });
}

// ---------------------------------------------------------------- player

async function playFrom(i) {
  const token = ++X.token;
  X.playing = true; $("xPlay").textContent = "⏸";
  $("explainEnd").innerHTML = "";
  for (X.i = i; X.i < X.scene.steps.length; X.i++) {
    renderStep(X.i);
    await narrate(X.scene.steps[X.i].say, token);
    if (token !== X.token) return;
    await sleep(700);
    if (token !== X.token) return;
  }
  X.i = X.scene.steps.length - 1;
  X.playing = false; $("xPlay").textContent = "▶";
  showEnd();
}

function stopPlayback() {
  X.token++; X.playing = false; $("xPlay").textContent = "▶";
  if ("speechSynthesis" in window) speechSynthesis.cancel();
}

function jump(i) {
  i = Math.max(0, Math.min(X.scene.steps.length - 1, i));
  if (X.playing) playFrom(i);
  else { X.i = i; renderStep(i); showNarration(X.scene.steps[i].say); }
}

function showEnd() {
  focusNodes([]);
  const topic = X.scene.subject in (window.TOPIC_SET || {}) ? X.scene.subject : null;
  $("explainEnd").innerHTML = `<div class="panel recap">
    <h2>🎤 Say it in the interview</h2><p class="simple">${escapeHtml(X.scene.recap || "")}</p>
    <div>${(X.scene.sources || []).map((s) => `<span class="src">📘 ${escapeHtml(s)}</span>`).join("")}</div>
    <div class="recap-acts">
      <button class="ghost" id="xAgain">🔁 Watch again</button>
      ${topic ? `<button class="ghost" id="xCards">📚 Cards + quiz</button>` : ""}
      ${topic ? `<button class="primary slim" id="xDrill">🎙️ Now say it out loud</button>` : ""}
      <button class="ghost" id="xRefresh" title="Ask the AI to redraw it">♻️ Redraw</button>
    </div></div>`;
  $("xAgain").onclick = () => playFrom(0);
  if (topic) { $("xCards").onclick = () => { stopPlayback(); openLesson(topic); }; $("xDrill").onclick = () => { stopPlayback(); startDrill(topic); }; }
  $("xRefresh").onclick = () => openExplainer(X.scene.subject, X.from, true);
  $("explainEnd").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function openExplainer(subject, from = null, refresh = false) {
  stopPlayback();
  X.from = from || (document.querySelector(".screen.active")?.id === "lesson" ? "lesson" : "learn");
  show("explain");
  $("explainTitle").textContent = subject;
  $("narration").textContent = ""; $("explainEnd").innerHTML = ""; $("timeline").innerHTML = "";
  $("sceneNote").classList.remove("show");
  resetScene();
  $("sceneLoading").classList.add("show");
  try {
    const res = await fetch("/api/explain", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ subject, refresh }) });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    X.scene = await res.json();
  } catch (e) {
    $("sceneLoading").classList.remove("show");
    $("narration").textContent = "Couldn't draw this one: " + e.message + " (Free-tier limit? Wait a minute and retry.)";
    return;
  }
  $("sceneLoading").classList.remove("show");
  $("explainTitle").textContent = X.scene.title || subject;
  $("timeline").innerHTML = X.scene.steps.map((_, k) => `<span data-k="${k}"></span>`).join("");
  $("timeline").querySelectorAll("span").forEach((s) => s.onclick = () => jump(+s.dataset.k));
  playFrom(0);
}

$("xPlay").onclick = () => X.playing ? stopPlayback() : playFrom(X.i);
$("xPrev").onclick = () => jump(X.i - 1);
$("xNext").onclick = () => jump(X.i + 1);
$("xReplay").onclick = () => playFrom(0);
$("x3d").onclick = () => { $("sceneWrap").classList.toggle("tilt"); $("x3d").classList.toggle("on"); };
$("xVoice").onclick = () => {
  X.voiceOn = !X.voiceOn; $("xVoice").textContent = X.voiceOn ? "🔊" : "🔇";
  if (!X.voiceOn && "speechSynthesis" in window) speechSynthesis.cancel();
};
$("explainBack").onclick = () => { stopPlayback(); X.from === "lesson" ? show("lesson") : openLearn(); };
document.addEventListener("keydown", (e) => {
  if (!$("explain").classList.contains("active") || e.target.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); $("xPlay").click(); }
  else if (e.key === "ArrowRight") jump(X.i + 1);
  else if (e.key === "ArrowLeft") jump(X.i - 1);
});

fetch("/api/status").then((r) => r.json()).then((s) => { window.TOPIC_SET = Object.fromEntries(s.topics.map((t) => [t, 1])); });
