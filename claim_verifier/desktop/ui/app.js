"use strict";
// The page draws; Python (app_gui.Api) does the work. Calls return promises.
const $ = (id) => document.getElementById(id);
const api = () => window.pywebview.api;
const state = { file: null, lm: null, tab: "file", lmBusy: null };

// ---- screens ------------------------------------------------------------------------
function show(screen) {
  for (const b of document.querySelectorAll("nav button"))
    b.dataset.screen === screen ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current");
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== `screen-${screen}`;
  if (screen === "history") loadHistory();
  if (screen === "settings") loadSettings();
}

let toastTimer = null;
function toast(msg, bad = false) {
  const t = $("toast");
  t.textContent = msg; t.className = "toast" + (bad ? " bad" : ""); t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, bad ? 7000 : 4500);
}
// "73.7%", or "0% of 1 judged" when some claims weren't judged (no-LLM runs, failed lookups).
function scoreText(run, long = false) {
  if (run.score === null || run.score === undefined) return long ? "no score" : "–";
  const judged = run.claims - ((run.counts || {})["NOT JUDGED"] || 0);
  if (judged < run.claims) return long ? `${run.score}% of ${judged} judged claims supported` : `${run.score}% of ${judged} judged`;
  return long ? `${run.score}% supported` : `${run.score}%`;
}
const fmtDate = (iso) => new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
for (const b of document.querySelectorAll("nav button")) b.addEventListener("click", () => show(b.dataset.screen));

// ---- LM Studio status -------------------------------------------------------------------
async function refreshLM() {
  const st = await api().lm_status();
  state.lm = st;
  const el = $("lm");
  el.classList.remove("ok", "warn", "bad");
  el.classList.add(st.ready ? "ok" : st.up ? "warn" : "bad");
  $("lm-text").textContent = st.ready ? `LM Studio: ${st.model}` : st.up ? "LM Studio: no model" : "LM Studio: offline";
  el.title = st.message + " Click to check again.";
  renderLMHelp(st);
  syncLLMToggle();
  fillModelList();
  return st;
}

function renderLMHelp(st) {
  const box = $("lm-help");
  if (st.ready) { box.hidden = true; box.innerHTML = ""; return; }
  box.hidden = false;
  box.className = "banner " + (st.up ? "warn" : "bad");
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  if (!st.up) {
    box.innerHTML = `<p><b>LM Studio isn't running</b>, so claims can't be judged yet.</p>
      <ol><li>Open LM Studio.</li><li>Open the Developer tab and turn on <b>Start server</b> (port 1234).</li>
      <li>Load a model, for example <code>${esc(st.configured || "qwen/qwen3-8b")}</code>.</li></ol>
      <div class="actions">
        ${st.lms ? '<button class="btn" id="lm-start" type="button">Start server (lms server start)</button>' : ""}
        <button class="btn" id="lm-recheck" type="button">Check again</button>
      </div>
      <p class="small muted">${st.lms ? "" : "The lms command wasn't found, so start the server from LM Studio. "}
      You can still check a report without the LLM: turn off <b>Judge with the LLM</b>. Missing sources are still found.</p>`;
  } else {
    box.innerHTML = `<p><b>${esc(st.message)}</b></p>
      <div class="actions">
        ${st.lms && st.configured ? `<button class="btn" id="lm-load" type="button">Load ${esc(st.configured)}</button>` : ""}
        <button class="btn" id="lm-recheck" type="button">Check again</button>
      </div>
      <p class="small muted">LM Studio may also load the model by itself on the first request.
      Or turn off <b>Judge with the LLM</b> to check without it.</p>`;
  }
  $("lm-recheck")?.addEventListener("click", refreshLM);
  $("lm-start")?.addEventListener("click", () => runLms("lm_start", "Starting the LM Studio server…", (s) => s.up, 20));
  $("lm-load")?.addEventListener("click", () => runLms("lm_load", "Loading the model. This can take a minute…", (s) => s.ready, 120));
  if (state.lmBusy) {
    for (const b of box.querySelectorAll("button")) b.disabled = true;
    box.insertAdjacentHTML("beforeend", `<p class="small" id="lm-busy">${escText(state.lmBusy)}</p>`);
  }
}

const sleep = (ms) => new Promise((res) => setTimeout(res, ms));
const escText = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

// Run an lms command, then keep checking until LM Studio answers: the server takes a few
// seconds to come up after "lms server start", so one check straight away isn't enough.
async function runLms(method, label, done, seconds) {
  state.lmBusy = label;
  renderLMHelp(state.lm);
  const r = await api()[method]();
  let st = await refreshLM();
  const t0 = Date.now();                          // by the clock: each status check takes time too
  while (r.ok && !done(st) && Date.now() - t0 < seconds * 1000) {
    await sleep(1000);
    state.lmBusy = `${label} Waiting for LM Studio (${Math.round((Date.now() - t0) / 1000)}s)…`;
    st = await refreshLM();
  }
  state.lmBusy = null;
  st = await refreshLM();
  if (done(st)) return toast(method === "lm_start" ? "LM Studio's server is running." : `${st.model} is loaded.`);
  const msg = r.ok ? `LM Studio didn't answer within ${seconds} seconds. Start it from the LM Studio app.` : r.message;
  $("lm-help").insertAdjacentHTML("beforeend", `<p class="small">${escText(msg)}</p>`);
}

function syncLLMToggle() {
  // When LM Studio is offline, default to no-LLM mode; the user can still turn it on.
  const t = $("use-llm");
  if (state.lm && !state.lm.up && !t.dataset.touched) t.checked = false;
  if (state.lm && state.lm.ready && !t.dataset.touched) t.checked = true;
  syncSecondOpinion();
}
$("use-llm").addEventListener("change", (e) => { e.target.dataset.touched = "1"; syncSecondOpinion(); });
function syncSecondOpinion() { $("second-opinion").disabled = !$("use-llm").checked; }
$("lm").addEventListener("click", refreshLM);

// ---- choosing the report ----------------------------------------------------------------
function setTab(tab) {
  state.tab = tab;
  for (const b of document.querySelectorAll("[data-tab]")) b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  $("tab-file").hidden = tab !== "file";
  $("tab-paste").hidden = tab !== "paste";
  updateCheck();
}
for (const b of document.querySelectorAll("[data-tab]")) b.addEventListener("click", () => setTab(b.dataset.tab));

function choose(file) {   // file: {kind: "path", path, name} or {kind: "bytes", name, data}
  state.file = file;
  $("chosen").hidden = !file;
  $("chosen-name").textContent = file ? file.name : "";
  updateCheck();
}
$("clear").addEventListener("click", () => choose(null));
$("browse").addEventListener("click", async () => {
  const r = await api().browse();
  if (r) choose({ kind: "path", path: r.path, name: r.name });
});

const drop = $("drop");
for (const ev of ["dragenter", "dragover"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const ev of ["dragleave", "drop"]) drop.addEventListener(ev, () => drop.classList.remove("over"));
window.addEventListener("dragover", (e) => e.preventDefault());   // never navigate to a dropped file
window.addEventListener("drop", (e) => e.preventDefault());
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  const f = e.dataTransfer.files[0];
  if (!f) return;
  if (!/\.(md|txt|pdf)$/i.test(f.name)) return showError(`Use a .md, .txt or .pdf file (got ${f.name}).`);
  const reader = new FileReader();
  reader.onload = () => choose({ kind: "bytes", name: f.name, data: reader.result.split(",")[1] });
  reader.readAsDataURL(f);
});
$("paste").addEventListener("input", updateCheck);

function updateCheck() {
  const ready = state.tab === "file" ? !!state.file : $("paste").value.trim().length > 0;
  $("check").disabled = !ready;
  $("check-hint").textContent = ready ? "" : state.tab === "file" ? "Choose a file or drop one above." : "Paste a report first.";
}

function showError(msg) { const e = $("check-error"); e.textContent = msg; e.hidden = !msg; }

// ---- Check and the run view ------------------------------------------------------------
const STAGES = ["extract", "resolve", "retrieve", "evidence", "judge", "report"];
const run = { timer: null, poller: null, started: 0, pairs: 0, done: 0, claims: 0 };
const escHtml = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function setStage(stage, detail) {
  const idx = STAGES.indexOf(stage);
  for (const li of document.querySelectorAll("#stages li")) {
    const i = STAGES.indexOf(li.dataset.stage);
    li.classList.toggle("done", i < idx || (stage === "finished"));
    li.classList.toggle("active", i === idx);
    if (i === idx && detail !== undefined) li.querySelector(".detail").textContent = detail;
    // Each claim passes through resolve..judge in turn: only the active row names it.
    else if (i !== idx && i >= 1 && i <= 4) li.querySelector(".detail").textContent = "";
  }
}

function showRun(on) {
  $("check-form").hidden = on;
  $("run").hidden = !on;
}

$("check").addEventListener("click", async () => {
  showError("");
  $("check-note").hidden = true;
  const source = state.tab === "paste" ? { kind: "paste", text: $("paste").value } : state.file;
  $("check").disabled = true;
  const r = await api().start_check(source, $("use-cache").checked, $("use-llm").checked, $("second-opinion").checked);
  if (!r.ok) { updateCheck(); return showError(r.error); }
  Object.assign(run, { started: Date.now(), pairs: 0, done: 0, claims: 0 });
  $("run-title").textContent = `Checking ${r.name}`;
  $("run-sub").textContent = `Use cache: ${$("use-cache").checked ? "on" : "off"} · LLM: ${$("use-llm").checked ? "on" : "off"} · saved as ${r.saved}`;
  for (const d of document.querySelectorAll("#stages .detail")) d.textContent = "";
  $("run-bar").style.width = "0";
  $("run-count").textContent = "Starting…";
  $("run-result").hidden = true;
  $("cancel").hidden = false;
  $("cancel").disabled = false;
  setStage("extract");
  showRun(true);
  run.timer = setInterval(() => { $("run-time").textContent = `${Math.round((Date.now() - run.started) / 1000)}s`; }, 500);
  run.poller = setInterval(pollRun, 300);
});

async function pollRun() {
  for (const e of await api().poll()) handleEvent(e);
}

function handleEvent(e) {
  if (e.type === "stage") setStage(e.stage);
  else if (e.type === "extracted") {
    Object.assign(run, { pairs: e.pairs, claims: e.claims });
    for (const li of document.querySelectorAll("#stages li"))
      if (li.dataset.stage === "extract") li.querySelector(".detail").textContent = `${e.claims} claims, ${e.citations} citations (${e.mode})`;
    $("run-count").textContent = `0 of ${e.claims} claims checked`;
  } else if (e.type === "pair") {
    setStage(e.stage, `claim ${e.claim} of ${e.of}, source [${e.key}]`);
  } else if (e.type === "verdict") {
    run.done = e.pair;
    $("run-bar").style.width = `${(100 * e.pair / Math.max(1, e.pairs)).toFixed(1)}%`;
    $("run-count").textContent = `Claim ${e.claim} of ${e.of} checked · ${e.pair} of ${e.pairs} claim–source pairs`;
  } else if (e.type === "finished") finishRun(e);
}

function finishRun(e) {
  clearInterval(run.poller); clearInterval(run.timer);
  $("cancel").hidden = true;
  const r = e.run, box = $("run-result");
  box.hidden = false;
  if (e.status === "done") {
    setStage("finished");
    $("run-bar").style.width = "100%";
    $("run-title").textContent = `Checked ${r.name}`;
    const counts = Object.entries(r.counts || {}).map(([k, n]) => `<span class="count">${escHtml(k)} ${n}</span>`).join("");
    const judged = r.claims - ((r.counts || {})["NOT JUDGED"] || 0);
    box.innerHTML = `<div class="result-card"><div class="score">${r.score === null ? "–" : r.score + "%"}</div>
      <div class="muted">of ${judged < r.claims ? `the ${judged} judged` : "judged"} claims supported · ${r.claims} claims · ${r.seconds}s</div>
      <div class="counts">${counts}</div>
      <div class="row"><button class="btn primary" id="view-report" type="button">View report</button>
      <button class="btn" id="again" type="button">Check another report</button></div></div>`;
    $("view-report").addEventListener("click", () => openReport(r.id, "check"));
    openReport(r.id, "check");
  } else {
    for (const li of document.querySelectorAll("#stages li")) li.classList.remove("active");
    $("run-count").textContent = run.pairs
      ? `Stopped after ${run.done} of ${run.pairs} claim–source pairs`
      : "Stopped before the claims were extracted";
    $("run-title").textContent = e.status === "cancelled" ? `Cancelled: ${r.name}` : `Check failed: ${r.name}`;
    box.innerHTML = `<div class="banner ${e.status === "cancelled" ? "warn" : "bad"}">
      <p>${e.status === "cancelled" ? "The check was stopped. Sources fetched so far stay in the cache, so a rerun is faster."
                                     : "The check stopped with an error:"}</p>
      ${r.error ? `<p><code>${escHtml(r.error)}</code></p>` : ""}
      <div class="actions"><button class="btn" id="again" type="button">Back</button></div></div>`;
  }
  $("again").addEventListener("click", () => { showRun(false); updateCheck(); });
}

$("cancel").addEventListener("click", async () => {
  $("cancel").disabled = true;
  $("run-count").textContent = "Cancelling…";
  await api().cancel();
});

// ---- history and the report view ----------------------------------------------------------
async function loadHistory() {
  const runs = await api().history();
  const body = $("history-rows");
  body.innerHTML = "";
  $("history-empty").hidden = runs.length > 0;
  for (const r of runs) {
    const tr = document.createElement("tr");
    const mode = (r.use_llm ? "LLM" : "no LLM") + (r.use_cache ? "" : ", refresh")
      + (r.use_llm && r.second_opinion === false ? ", one opinion" : "");
    const status = r.status === "done" && !r.has_report ? "report missing" : r.status;
    tr.innerHTML = `<td>${escHtml(r.name)}</td><td>${escHtml(fmtDate(r.created))}</td>
      <td class="r">${scoreText(r)}</td><td class="r">${r.claims || "–"}</td>
      <td>${mode}</td><td class="status-${escHtml(r.status)}">${escHtml(status)}</td>`;
    if (r.error) tr.title = r.error;
    if (r.has_report) { tr.className = "open"; tr.addEventListener("click", () => openReport(r.id, "history")); }
    body.appendChild(tr);
  }
}

const report = { run: null, from: "check" };
async function openReport(id, from) {
  const r = await api().open_report(id);
  if (!r.ok) return toast(r.error, true);
  Object.assign(report, { run: r.run, from });
  $("report-name").textContent = r.run.name;
  const parts = [fmtDate(r.run.created), scoreText(r.run, true),
                 `${r.run.claims} claims`, r.run.use_llm ? r.run.model || "LLM" : "no LLM"];
  $("report-meta").textContent = "· " + parts.join(" · ");
  $("report-frame").srcdoc = r.html;
  show("report");
}
$("report-back").addEventListener("click", () => {
  show(report.from);
  if (report.from === "check") { showRun(false); updateCheck(); }
});
$("report-folder").addEventListener("click", async () => {
  const r = await api().open_folder(report.run.id);
  if (!r.ok) toast(r.error, true);
});
for (const kind of ["md", "html"])
  $(`report-${kind}`).addEventListener("click", async () => {
    const r = await api().export_report(report.run.id, kind);
    if (r.ok) toast(`Saved ${r.path}`);
    else if (!r.cancelled) toast(r.error, true);
  });

// ---- settings ----------------------------------------------------------------------------
function fillModelList() {
  const models = state.lm?.models || [];
  $("set-models").innerHTML = models.map((m) => `<option value="${escHtml(m)}">`).join("");
}
async function loadSettings() {
  const st = await api().get_settings();
  $("set-model").value = st.model;
  $("set-email").value = st.contact_email;
  $("set-cache").value = st.cache_path;
  $("settings-file").textContent = st.file;
  fillModelList();
  $("set-cache-note").textContent = st.cache_mb === null
    ? "The SQLite file that keeps fetched sources and LLM answers. It's made on the first check."
    : `The SQLite file that keeps fetched sources and LLM answers (${st.cache_mb} MB now). A new location starts empty.`;
  $("set-msg").textContent = "";
}
$("set-cache-browse").addEventListener("click", async () => {
  const p = await api().browse_cache_folder($("set-cache").value);
  if (p) $("set-cache").value = p;
});
$("settings").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = $("set-msg");
  const r = await api().save_settings($("set-model").value, $("set-email").value, $("set-cache").value);
  msg.className = "small " + (r.ok ? "ok" : "bad");
  msg.textContent = r.ok ? `Saved to ${r.file}.` : r.error;
  if (r.ok) refreshLM();
});

window.addEventListener("pywebviewready", () => {
  refreshLM();
  setInterval(refreshLM, 15000);
});
