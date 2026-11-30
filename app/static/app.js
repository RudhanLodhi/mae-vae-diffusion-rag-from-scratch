/* Four Generatives · Studio 04 — no framework, just the DOM. */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const state = {
  classes: [],
  availability: {},
  booted: new Set(),
  mae: { tiles: [], index: null, seed: null, seq: 0 },
  vae: { a: null, b: null, frames: [], step: 0 },
  diff: { label: 0, name: "" },
  device: "cpu",
  rag: { answer: null, busy: false },
};

const RAG_EXAMPLES = [
  "Is capmatinib effective for glioblastoma?",
  "Does vitamin D deficiency increase the risk of multiple sclerosis?",
  "What is the role of metformin in breast cancer treatment?",
];

const randomSeed = () => Math.floor(Math.random() * 1e9);

/* ------------------------------------------------------------------ utils */

async function api(path, body) {
  const options = body === undefined
    ? {}
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, options);
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    const detail = (data && (data.detail || data.error)) || `Request failed (${res.status})`;
    throw new Error(detail);
  }
  return data;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function esc(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function setImg(img, src) {
  if (!img || !src) return;
  img.src = src;
  img.hidden = false;
}

let toastTimer = null;
function toast(message) {
  const node = $("#toast");
  node.textContent = message;
  node.classList.add("is-on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.remove("is-on"), 5200);
}

function busy(button, on, label) {
  if (!button) return;
  if (on) {
    button.dataset.label = button.textContent;
    if (label) button.textContent = label;
    button.disabled = true;
  } else {
    button.textContent = button.dataset.label || button.textContent;
    button.disabled = false;
  }
}

function stageBusy(stage, on) {
  if (stage) stage.classList.toggle("is-busy", on);
}

function startClock(node, prefix) {
  const t0 = performance.now();
  const tick = () => {
    const seconds = ((performance.now() - t0) / 1000).toFixed(0);
    node.textContent = `${prefix} · ${seconds}s`;
  };
  tick();
  const id = setInterval(tick, 500);
  return () => clearInterval(id);
}

/* ---------------------------------------------------------------- boot */

document.addEventListener("DOMContentLoaded", async () => {
  bindTabs();
  bindMae();
  bindVae();
  bindDiffusion();
  bindRag();

  try {
    const info = await api("/api/state");
    state.classes = info.classes || [];
    state.availability = info.checkpoints || {};
    paintDevice(info);
    paintAvailability(info);
    fillVaeSelects();
    renderChips("");
    state.diff.name = state.classes[0] || "";
    if (!state.diff.name) $("#diff-meta").textContent = "No diffusion checkpoint found.";
  } catch (error) {
    toast(`Could not reach the model server: ${error.message}`);
    $("#device-chip").querySelector("span").textContent = "offline";
  }

  const initial = ["mae", "vae", "diffusion", "rag"].includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : "mae";
  showTab(initial);
});

function paintDevice(info) {
  state.device = info.device;
  const chip = $("#device-chip");
  const label = chip.querySelector("span");
  if (info.device === "cuda") {
    chip.classList.add("is-live");
    label.textContent = info.gpu ? shortGpu(info.gpu) : "GPU";
  } else {
    chip.classList.add("is-cpu");
    label.textContent = "CPU · slow lane";
  }
  chip.title = info.gpu || "Running on CPU";
}

function shortGpu(name) {
  return name.replace("NVIDIA ", "").replace("SXM4-", " ").slice(0, 18);
}

function paintAvailability(info) {
  const ckpt = info.checkpoints || {};
  if (!ckpt.mae || !ckpt.mae_clf) {
    $("#mae-shuffle").disabled = true;
    $("#mae-hint").textContent = "MAE checkpoints are missing — train part A first.";
  }
  if (!ckpt.vae) {
    $("#vae-draw").disabled = true;
    $("#vae-remix").disabled = true;
  }
  if (!ckpt.diffusion) {
    $("#diff-go").disabled = true;
  }
  if (!ckpt.rag_index) {
    $("#rag-ask").disabled = true;
    $("#rag-meta").textContent = "RAG index missing — build it with `--part rag`.";
  }
  if (!info.generator_enabled) {
    $("#rag-mode").textContent = "retrieval only";
    $("#rag-badge").textContent = "retrieval only";
  }
}

/* ---------------------------------------------------------------- tabs */

function bindTabs() {
  $$(".tab").forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));
  window.addEventListener("hashchange", () => {
    const name = location.hash.slice(1);
    if (["mae", "vae", "diffusion", "rag"].includes(name)) showTab(name, false);
  });
}

function showTab(name, updateHash = true) {
  $$(".tab").forEach((tab) => {
    const active = tab.dataset.tab === name;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
    const nav = tab.parentElement;
    if (active && nav && nav.scrollWidth > nav.clientWidth) {
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  });
  $$(".panel").forEach((panel) => {
    const active = panel.id === `panel-${name}`;
    panel.classList.toggle("is-active", active);
    panel.hidden = !active;
  });
  if (updateHash) history.replaceState(null, "", `#${name}`);

  if (state.booted.has(name)) return;
  state.booted.add(name);

  if (name === "mae") maeLoad();
  if (name === "vae") vaeBoot();
  if (name === "diffusion") {
    if (!state.diff.name) {
      $("#diff-meta").textContent = "No diffusion checkpoint found.";
    } else if (state.device === "cpu") {
      $("#diff-meta").textContent = `${state.diff.name} selected · CPU mode can take minutes per sample`;
    } else {
      $("#diff-meta").textContent = `${state.diff.name} selected · press generate`;
    }
  }
}

/* ----------------------------------------------------------------- MAE */

function bindMae() {
  $("#mae-shuffle").addEventListener("click", () => maeLoad(randomSeed()));
}

async function maeLoad(seed = randomSeed()) {
  if (!state.availability.mae) return;
  const strip = $("#mae-tiles");
  strip.setAttribute("aria-busy", "true");
  strip.innerHTML = "";
  $("#mae-hint").textContent = "Loading the EuroSAT test split…";
  for (let i = 0; i < 8; i += 1) strip.append(el("div", "thumb thumb--skeleton"));

  try {
    const data = await api(`/api/mae/tiles?n=8&seed=${seed}`);
    strip.innerHTML = "";
    state.mae.tiles = data.tiles;
    state.mae.seed = data.seed;
    data.tiles.forEach((tile) => {
      const button = el("button", "thumb");
      button.type = "button";
      button.title = `#${tile.index} · ${tile.label}`;
      button.setAttribute("aria-label", `Tile ${tile.index}, ${tile.label}`);
      const img = new Image();
      img.src = tile.thumb;
      img.alt = tile.label;
      button.append(img);
      button.addEventListener("click", () => maeSelect(tile.index, button));
      strip.append(button);
    });
    $("#mae-hint").textContent =
      `EuroSAT test split · ${data.total.toLocaleString()} tiles · seed ${data.seed}`;
    if (data.tiles.length) {
      maeSelect(data.tiles[0].index, strip.firstElementChild);
    }
  } catch (error) {
    strip.innerHTML = "";
    toast(error.message);
    $("#mae-hint").textContent = "Could not load EuroSAT tiles.";
  } finally {
    strip.setAttribute("aria-busy", "false");
  }
}

async function maeSelect(index, button) {
  $$("#mae-tiles .thumb").forEach((node) => node.classList.remove("is-active"));
  if (button) button.classList.add("is-active");
  state.mae.index = index;
  state.mae.seq += 1;
  const seq = state.mae.seq;

  ["#frame-masked", "#frame-recon", "#frame-orig"].forEach((id) => stageBusy($(id), true));
  $("#mae-pred").textContent = "reading…";
  $("#mae-truth").textContent = `tile #${index}`;
  $("#mae-conf").textContent = "…";

  try {
    const data = await api("/api/mae/infer", { index });
    if (seq !== state.mae.seq) return;

    setImg($("#mae-masked"), data.images.masked);
    setImg($("#mae-recon"), data.images.recon);
    setImg($("#mae-orig"), data.images.original);

    const correct = data.predicted === data.true_label;
    $("#mae-pred").textContent = data.predicted;
    $("#mae-conf").textContent = `${(data.confidence * 100).toFixed(1)}% conf`;
    const truth = $("#mae-truth");
    truth.innerHTML = "";
    truth.className = `truth ${correct ? "is-ok" : "is-bad"}`;
    truth.append(document.createTextNode("True label · "));
    const strong = el("b", null, data.true_label);
    truth.append(strong);
    truth.append(document.createTextNode(correct ? " · correct" : " · missed"));
    truth.title = `tile #${data.index} · mask seed ${data.seed}`;

    const probs = $("#mae-probs");
    probs.innerHTML = "";
    data.probs.forEach((entry, i) => {
      const row = el("div", "prob");
      row.append(el("span", "prob__label", entry.label));
      row.append(el("span", "prob__val", `${(entry.p * 100).toFixed(1)}%`));
      const bar = el("div", "prob__bar");
      const fill = el("i");
      fill.style.width = `${entry.p * 100}%`;
      fill.style.background = i === 0 ? "var(--accent)" : "var(--line-strong)";
      bar.append(fill);
      row.append(bar);
      probs.append(row);
    });
  } catch (error) {
    toast(error.message);
    $("#mae-pred").textContent = "—";
    $("#mae-truth").textContent = "Inference failed.";
  } finally {
    ["#frame-masked", "#frame-recon", "#frame-orig"].forEach((id) => stageBusy($(id), false));
  }
}

/* ----------------------------------------------------------------- VAE */

function bindVae() {
  $("#vae-draw").addEventListener("click", vaeDraw);
  $("#vae-remix").addEventListener("click", () => {
    pickRandomPair();
    vaeWalk();
  });
  $("#vae-a").addEventListener("change", (event) => {
    state.vae.a = event.target.value;
    vaeWalk();
  });
  $("#vae-b").addEventListener("change", (event) => {
    state.vae.b = event.target.value;
    vaeWalk();
  });
  $("#vae-slider").addEventListener("input", (event) => vaeFrame(Number(event.target.value)));
}

function fillVaeSelects() {
  const a = $("#vae-a");
  const b = $("#vae-b");
  if (!state.classes.length) {
    a.innerHTML = b.innerHTML = "<option>no classes</option>";
    return;
  }
  a.innerHTML = b.innerHTML = "";
  state.classes.forEach((name, i) => {
    a.append(new Option(name, name, false, i === 0));
    b.append(new Option(name, name, false, i === 1));
  });
  state.vae.a = state.classes[0];
  state.vae.b = state.classes[1];
}

function pickRandomPair() {
  if (state.classes.length < 2) return;
  let i = randomSeed() % state.classes.length;
  let j = randomSeed() % state.classes.length;
  if (i === j) j = (j + 1) % state.classes.length;
  state.vae.a = state.classes[i];
  state.vae.b = state.classes[j];
  $("#vae-a").value = state.vae.a;
  $("#vae-b").value = state.vae.b;
}

async function vaeBoot() {
  if (!state.availability.vae) return;
  pickRandomPair();
  vaeDraw();
  vaeWalk();
}

async function vaeDraw() {
  if (!state.availability.vae) return;
  const button = $("#vae-draw");
  busy(button, true, "Drawing…");
  stageBusy($("#vae-stage"), true);
  try {
    const data = await api("/api/vae/samples", { n: 64, seed: randomSeed() });
    setImg($("#vae-grid"), data.grid);
    $("#vae-hint").textContent = `64 samples · z ~ N(0, I) · seed ${data.seed}`;
  } catch (error) {
    toast(error.message);
  } finally {
    busy(button, false);
    stageBusy($("#vae-stage"), false);
  }
}

async function vaeWalk() {
  if (!state.availability.vae) return;
  const a = $("#vae-a").value;
  const b = $("#vae-b").value;
  if (!a || !b) return;
  if (a === b) {
    toast("Pick two different characters for the walk.");
    return;
  }
  const button = $("#vae-remix");
  busy(button, true, "Mixing…");
  stageBusy($(".stage--single"), true);
  try {
    const data = await api("/api/vae/interpolate", {
      class_a: a,
      class_b: b,
      steps: 10,
      seed: randomSeed(),
    });
    state.vae.frames = data.frames;
    state.vae.a = a;
    state.vae.b = b;
    setImg($("#vae-end-a"), data.a.image);
    setImg($("#vae-end-b"), data.b.image);
    $("#vae-lbl-a").textContent = data.a.label;
    $("#vae-lbl-b").textContent = data.b.label;
    $("#vae-lbl-a").title = data.a.label;
    $("#vae-lbl-b").title = data.b.label;
    const slider = $("#vae-slider");
    slider.min = 0;
    slider.max = String(data.frames.length - 1);
    slider.value = "0";
    vaeFrame(0);
  } catch (error) {
    toast(error.message);
  } finally {
    busy(button, false);
    stageBusy($(".stage--single"), false);
  }
}

function vaeFrame(index) {
  const frames = state.vae.frames;
  if (!frames.length) return;
  const i = Math.max(0, Math.min(index, frames.length - 1));
  state.vae.step = i;
  setImg($("#vae-frame"), frames[i]);
  const t = frames.length > 1 ? i / (frames.length - 1) : 0;
  $("#vae-t").textContent = `t = ${t.toFixed(2)}`;
  const slider = $("#vae-slider");
  slider.style.setProperty("--pct", `${t * 100}%`);
}

/* ------------------------------------------------------------- diffusion */

function bindDiffusion() {
  $("#diff-search").addEventListener("input", (event) => renderChips(event.target.value));
  $("#diff-go").addEventListener("click", diffGenerate);
}

function renderChips(filter) {
  const wrap = $("#diff-classes");
  wrap.innerHTML = "";
  const needle = (filter || "").trim().toLowerCase();
  state.classes.forEach((name, index) => {
    if (needle && !name.toLowerCase().includes(needle)) return;
    const button = el("button", "chip-btn", name);
    button.type = "button";
    button.dataset.label = String(index);
    button.setAttribute("role", "option");
    button.setAttribute("aria-selected", String(index === state.diff.label));
    if (index === state.diff.label) button.classList.add("is-active");
    button.addEventListener("click", () => {
      state.diff.label = index;
      state.diff.name = name;
      $$("#diff-classes .chip-btn").forEach((node) => {
        node.classList.remove("is-active");
        node.setAttribute("aria-selected", "false");
      });
      button.classList.add("is-active");
      button.setAttribute("aria-selected", "true");
      $("#diff-meta").textContent = `${name} selected · press generate`;
    });
    wrap.append(button);
  });
  $("#diff-count").textContent = `${state.classes.length} classes`;
}

async function diffGenerate() {
  if (!state.availability.diffusion) return;
  if (state.device === "cpu" && !sessionStorage.getItem("studio:diffusion-cpu-ok")) {
    const proceed = window.confirm(
      "Diffusion on CPU runs 1,000 denoising steps per sample and can take several minutes. Generate 8 samples anyway?"
    );
    if (!proceed) return;
    sessionStorage.setItem("studio:diffusion-cpu-ok", "1");
  }
  const button = $("#diff-go");
  busy(button, true, "Denoising…");
  stageBusy($("#diff-stage"), true);
  $("#diff-note").hidden = true;
  const meta = $("#diff-meta");
  const stopClock = startClock(meta, `${state.diff.name || "character"} · denoising`);
  try {
    const data = await api("/api/diffusion/samples", {
      label: state.diff.label,
      n: 8,
      seed: randomSeed(),
    });
    stopClock();
    setImg($("#diff-grid"), data.grid);
    meta.textContent = `${data.name} · 8 samples · ${data.seconds}s · seed ${data.seed}`;
  } catch (error) {
    stopClock();
    toast(error.message);
    meta.textContent = "Generation failed — check the diffusion checkpoint.";
    const note = $("#diff-note");
    note.textContent = "Generation failed — try again.";
    note.hidden = false;
  } finally {
    busy(button, false);
    stageBusy($("#diff-stage"), false);
  }
}

/* ----------------------------------------------------------------- RAG */

function bindRag() {
  $("#rag-ask").addEventListener("click", ragAsk);
  $("#rag-copy").addEventListener("click", async () => {
    if (!state.rag.answer) return;
    try {
      await navigator.clipboard.writeText(state.rag.answer);
      toast("Answer copied.");
    } catch {
      toast("Clipboard is not available in this browser.");
    }
  });
  $("#rag-q").addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      ragAsk();
    }
  });

  const examples = $("#rag-examples");
  RAG_EXAMPLES.forEach((question) => {
    const chip = el("button", "example", question);
    chip.type = "button";
    chip.addEventListener("click", () => {
      $("#rag-q").value = question;
      ragAsk();
    });
    examples.append(chip);
  });
}

async function ragAsk() {
  const question = $("#rag-q").value.trim();
  if (question.length < 3) {
    toast("Type a biomedical question first.");
    return;
  }
  if (!state.availability.rag_index) return;

  const button = $("#rag-ask");
  busy(button, true, "Reading…");
  $("#rag-badge").textContent = "working";
  $("#rag-answer").innerHTML = '<span class="answer__empty">Retrieving passages and writing a grounded answer…</span>';
  $("#rag-passages").innerHTML = "";
  const meta = $("#rag-meta");
  const stopClock = startClock(meta, "retrieving + generating");

  try {
    const data = await api("/api/rag/answer", { question, top_k: 5 });
    stopClock();

    state.rag.answer = data.answer || "";
    if (data.answer) {
      const safe = esc(data.answer).replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (m) => `<span class="cite">${m}</span>`);
      $("#rag-answer").innerHTML = safe;
      $("#rag-badge").textContent = data.idk ? "no answer in passages" : `${data.cited.length} citation${data.cited.length === 1 ? "" : "s"}`;
    } else {
      $("#rag-answer").innerHTML =
        `<span class="answer__empty">Answer generation is unavailable${data.error ? ` (${esc(data.error)})` : ""}. The retrieved passages are still shown below.</span>`;
      $("#rag-badge").textContent = "retrieval only";
    }
    const elapsed = data.seconds ? ` · ${data.seconds}s` : "";
    meta.textContent = `${data.chunks.length} chunks${elapsed}`;
    $("#rag-passage-hint").textContent = data.answer
      ? "Cited passage numbers match the answer"
      : "Ranked by maximum chunk similarity";
    renderPassages(data.chunks, data.cited);
  } catch (error) {
    stopClock();
    toast(error.message);
    $("#rag-answer").innerHTML = `<span class="answer__empty">${esc(error.message)}</span>`;
    $("#rag-badge").textContent = "error";
    meta.textContent = "Top-5 passages · Qwen2.5-1.5B";
  } finally {
    busy(button, false);
  }
}

function renderPassages(chunks, cited) {
  const wrap = $("#rag-passages");
  wrap.innerHTML = "";
  const citedSet = new Set(cited || []);
  chunks.forEach((chunk) => {
    const card = el("article", `passage${citedSet.has(chunk.n) ? " is-cited" : ""}`);
    const top = el("div", "passage__top");
    top.append(el("span", "passage__rank", String(chunk.n).padStart(2, "0")));
    top.append(el("span", "mono passage__id", `abstract ${chunk.abstract_id}`));
    top.append(el("span", "passage__score", chunk.score.toFixed(3)));
    card.append(top);

    const bar = el("div", "scorebar");
    const fill = el("i");
    fill.style.width = `${Math.max(0, Math.min(1, chunk.score)) * 100}%`;
    bar.append(fill);
    card.append(bar);

    card.append(el("p", "passage__text", chunk.text));
    const more = el("button", "passage__more", "Show more");
    more.type = "button";
    more.addEventListener("click", () => {
      const open = card.classList.toggle("is-open");
      more.textContent = open ? "Show less" : "Show more";
    });
    card.append(more);
    wrap.append(card);
  });
}
