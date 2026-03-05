const questionEl = document.getElementById("question");
const endpointEl = document.getElementById("endpoint");
const modeEl = document.getElementById("mode");
const strictEl = document.getElementById("strictDomains");
const fanEl = document.getElementById("includeFanContext");
const sourcesEl = document.getElementById("includeSources");
const askBtn = document.getElementById("askBtn");
const answerEl = document.getElementById("answer");
const routingEl = document.getElementById("routing");
const statusEl = document.getElementById("status");
const sourcesList = document.getElementById("sources");
const fanList = document.getElementById("fanContext");
const presetsEl = document.getElementById("presets");

const presets = [
  "What changed in 2026 technical regulations?",
  "Latest F1 2026 regulation update news",
  "Did you see Ferrari's rear wing trick, is it legal?",
  "Who is Red Bull reserve driver?",
];

function renderPresets() {
  presets.forEach((text) => {
    const btn = document.createElement("button");
    btn.className = "chip";
    btn.textContent = text;
    btn.addEventListener("click", () => {
      questionEl.value = text;
    });
    presetsEl.appendChild(btn);
  });
}

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.dataset.error = isError ? "1" : "0";
}

function makeSourceLi(item) {
  const li = document.createElement("li");
  const url = item.url || "";
  const title = item.title || item.source || "source";
  if (url) {
    const a = document.createElement("a");
    a.href = url;
    a.target = "_blank";
    a.rel = "noreferrer";
    a.textContent = title;
    li.appendChild(a);
  } else {
    li.textContent = title;
  }
  return li;
}

function flattenSources(data) {
  if (Array.isArray(data.sources_preview)) return data.sources_preview;
  if (data.sources_preview && Array.isArray(data.sources_preview.web)) return data.sources_preview.web;
  if (data.sources_preview && Array.isArray(data.sources_preview.rag)) return data.sources_preview.rag;
  return [];
}

async function runQuery() {
  const question = questionEl.value.trim();
  if (!question) {
    setStatus("Question is required.", true);
    return;
  }

  const endpoint = endpointEl.value;
  const payload = {
    question,
    mode: modeEl.value,
    strictDomains: strictEl.checked,
    includeFanContext: fanEl.checked,
    includeSources: sourcesEl.checked,
  };

  if (endpoint === "rag" || endpoint === "web") delete payload.mode;

  setStatus("Running...");
  askBtn.disabled = true;

  try {
    const res = await fetch(`/${endpoint}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || data.error || "Request failed");

    answerEl.textContent = data.answer || "(no answer)";
    routingEl.textContent = JSON.stringify(data.routing || {}, null, 2);

    sourcesList.innerHTML = "";
    flattenSources(data).slice(0, 5).forEach((item) => sourcesList.appendChild(makeSourceLi(item)));

    fanList.innerHTML = "";
    (data.fan_context_preview || []).forEach((item) => fanList.appendChild(makeSourceLi(item)));

    setStatus("Done");
  } catch (err) {
    answerEl.textContent = "";
    routingEl.textContent = "{}";
    sourcesList.innerHTML = "";
    fanList.innerHTML = "";
    setStatus(String(err.message || err), true);
  } finally {
    askBtn.disabled = false;
  }
}

askBtn.addEventListener("click", runQuery);
renderPresets();
