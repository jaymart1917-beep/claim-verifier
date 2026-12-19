"use strict";
// The page draws; Python (app_gui.Api) does the work. Calls return promises.
const $ = (id) => document.getElementById(id);
const api = () => window.pywebview.api;
const state = { file: null, lm: null, tab: "file" };

// ---- screens ------------------------------------------------------------------------
function show(screen) {
  for (const b of document.querySelectorAll("nav button"))
    b.dataset.screen === screen ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current");
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== `screen-${screen}`;
}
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
}

function renderLMHelp(st) {
  const box = $("lm-help");
  if (st.ready) { box.hidden = true; return; }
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
  $("lm-start")?.addEventListener("click", () => runLms("lm_start", "Starting the LM Studio server…"));
  $("lm-load")?.addEventListener("click", () => runLms("lm_load", "Loading the model. This can take a minute…"));
}

async function runLms(method, label) {
  const box = $("lm-help");
  for (const b of box.querySelectorAll("button")) b.disabled = true;
  box.insertAdjacentHTML("beforeend", `<p class="small" id="lm-busy">${label}</p>`);
  const r = await api()[method]();
  $("lm-busy")?.remove();
  await refreshLM();
  if (!r.ok) box.insertAdjacentHTML("beforeend", `<p class="small">${r.message.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]))}</p>`);
}

function syncLLMToggle() {
  // When LM Studio is offline, default to no-LLM mode; the user can still turn it on.
  const t = $("use-llm");
  if (state.lm && !state.lm.up && !t.dataset.touched) t.checked = false;
  if (state.lm && state.lm.ready && !t.dataset.touched) t.checked = true;
}
$("use-llm").addEventListener("change", (e) => { e.target.dataset.touched = "1"; });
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

// ---- Check (step 3: save the input; running comes in step 4) ------------------------------
$("check").addEventListener("click", async () => {
  showError("");
  const source = state.tab === "paste" ? { kind: "paste", text: $("paste").value } : state.file;
  const r = await api().prepare_input(source);
  if (!r.ok) return showError(r.error);
  const note = $("check-note");
  note.hidden = false;
  note.textContent = `Saved to ${r.saved}. Use cache: ${$("use-cache").checked ? "on" : "off"}, LLM: ${$("use-llm").checked ? "on" : "off"}. Running a check comes in the next step.`;
});

window.addEventListener("pywebviewready", () => {
  refreshLM();
  setInterval(refreshLM, 15000);
});
