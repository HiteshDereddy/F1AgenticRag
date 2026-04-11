function initRagUi() {
  const questionEl = document.getElementById("question");
  const modeEl = document.getElementById("mode");
  const explanationToggleEl = document.getElementById("explanationToggle");
  const includeSourcesEl = document.getElementById("includeSources");
  const askBtn = document.getElementById("askBtn");
  const statusEl = document.getElementById("status");
  const modeUsedEl = document.getElementById("modeUsed");
  const presetsEl = document.getElementById("presets");
  const diagnosticsEl = document.getElementById("diagnostics");
  const messagesEl = document.getElementById("messages");

  if (!questionEl || !modeEl || !explanationToggleEl || !includeSourcesEl || !askBtn || !statusEl || !modeUsedEl || !presetsEl || !diagnosticsEl || !messagesEl) {
    console.error("RAG UI failed to initialize: missing DOM nodes.");
    return;
  }

  const presets = [
    "Explain the 50/50 power split",
    "Why do the cars sound different now?",
    "Why did Max get a penalty?",
    "Explain Article C5.4.3",
  ];

  let explanationMode = "casual_fan";
  let conversationId = null;
  let ingestPoll = null;
  let thinkingTimer = null;
  let activeAssistant = null;

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.dataset.error = isError ? "1" : "0";
  }

  function scrollToBottom() {
    window.requestAnimationFrame(() => {
      messagesEl.scrollTop = messagesEl.scrollHeight;
    });
  }

  function stopThinkingAnimation() {
    if (thinkingTimer) {
      window.clearInterval(thinkingTimer);
      thinkingTimer = null;
    }
  }

  function setThinking(targetEl, text, options = {}) {
    const { animate = false, state = "thinking" } = options;
    if (!targetEl) return;
    stopThinkingAnimation();
    targetEl.dataset.state = text ? state : "idle";

    if (!animate || !text) {
      targetEl.textContent = text || "";
      return;
    }

    targetEl.textContent = "";
    let index = 0;
    thinkingTimer = window.setInterval(() => {
      index += 1;
      targetEl.textContent = text.slice(0, index);
      scrollToBottom();
      if (index >= text.length) {
        stopThinkingAnimation();
      }
    }, 14);
  }

  function syncExplanationToggle(nextMode) {
    explanationMode = nextMode;
    explanationToggleEl.querySelectorAll(".segment").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.explanationMode === nextMode);
    });
  }

  function renderPresets() {
    presetsEl.innerHTML = "";
    presets.forEach((text) => {
      const btn = document.createElement("button");
      btn.className = "chip";
      btn.type = "button";
      btn.textContent = text;
      btn.addEventListener("click", () => {
        questionEl.value = text;
        questionEl.focus();
      });
      presetsEl.appendChild(btn);
    });
  }

  function diagCard(label, value) {
    const card = document.createElement("article");
    card.className = "diag-card";
    const k = document.createElement("span");
    k.className = "diag-label";
    k.textContent = label;
    const v = document.createElement("strong");
    v.className = "diag-value";
    v.textContent = value;
    card.append(k, v);
    return card;
  }

  function renderSourceChip(item) {
    const a = document.createElement(item.url ? "a" : "span");
    a.className = "source-chip";
    a.textContent = item.article_ref || item.title || item.source || "Source";
    if (item.url) {
      a.href = item.url;
      a.target = "_blank";
      a.rel = "noreferrer";
    }
    return a;
  }

  function renderSourceCards(container, items) {
    container.innerHTML = "";
    if (items && !Array.isArray(items) && typeof items === "object") {
      const ragItems = Array.isArray(items.rag) ? items.rag : [];
      const webItems = Array.isArray(items.web) ? items.web : [];
      items = [...ragItems, ...webItems];
    }
    const sources = Array.isArray(items) ? items : [];
    if (!sources.length) return;

    const chips = document.createElement("div");
    chips.className = "source-chip-row";
    sources.slice(0, 4).forEach((item) => chips.appendChild(renderSourceChip(item)));
    container.appendChild(chips);

    const details = document.createElement("details");
    details.className = "sources-details";
    const summary = document.createElement("summary");
    summary.textContent = `Sources (${sources.length})`;
    details.appendChild(summary);

    const list = document.createElement("div");
    list.className = "source-list compact";
    sources.forEach((item) => {
      const card = document.createElement("article");
      card.className = "source-card compact";
      const title = document.createElement("strong");
      title.textContent = item.article_ref || item.title || item.source || "Source";
      card.appendChild(title);
      const meta = [];
      if (item.section) meta.push("Section: " + item.section);
      if (item.article_ref) meta.push("Article: " + item.article_ref);
      if (item.url) meta.push(item.url);
      if (meta.length) {
        const metaLine = document.createElement("p");
        metaLine.textContent = meta.join(" | ");
        card.appendChild(metaLine);
      }
      const text = item.text || item.content;
      if (text) {
        const excerpt = document.createElement("p");
        excerpt.textContent = text;
        card.appendChild(excerpt);
      }
      list.appendChild(card);
    });
    details.appendChild(list);
    container.appendChild(details);
  }

  function createUserMessage(text) {
    const article = document.createElement("article");
    article.className = "message-card user-card";
    const head = document.createElement("div");
    head.className = "message-head";
    const role = document.createElement("span");
    role.className = "message-role";
    role.textContent = "YOU";
    head.appendChild(role);
    const body = document.createElement("div");
    body.className = "answer-text user-text";
    body.textContent = text;
    article.append(head, body);
    messagesEl.appendChild(article);
    scrollToBottom();
  }

  function createAssistantMessage() {
    const article = document.createElement("article");
    article.className = "message-card assistant-card";

    const head = document.createElement("div");
    head.className = "message-head";
    const role = document.createElement("span");
    role.className = "message-role";
    role.textContent = "F1 AGENT";
    head.appendChild(role);

    const reasoning = document.createElement("p");
    reasoning.className = "reasoning-summary";
    reasoning.textContent = "Thinking...";

    const answer = document.createElement("div");
    answer.className = "answer-text";

    const sources = document.createElement("div");
    sources.className = "turn-sources";

    article.append(head, reasoning, answer, sources);
    messagesEl.appendChild(article);
    scrollToBottom();

    return { article, reasoning, answer, sources };
  }

  async function refreshDiagnostics() {
    try {
      const [indexRes, ingestRes] = await Promise.all([
        fetch("/diagnostics/index"),
        fetch("/diagnostics/ingest"),
      ]);
      const indexData = await indexRes.json();
      const ingestData = await ingestRes.json();
      const sections = (indexData.data && indexData.data.sections) || {};
      const ingest = (ingestData.data || {});

      diagnosticsEl.innerHTML = "";
      diagnosticsEl.appendChild(diagCard("Section A", String(sections.A || 0)));
      diagnosticsEl.appendChild(diagCard("Section B", String(sections.B || 0)));
      diagnosticsEl.appendChild(diagCard("Section C", String(sections.C || 0)));
      diagnosticsEl.appendChild(diagCard("Section D", String(sections.D || 0)));
      diagnosticsEl.appendChild(diagCard("Section E", String(sections.E || 0)));
      diagnosticsEl.appendChild(diagCard("Section F", String(sections.F || 0)));

      const progress = ingest.total_chunks ? `${ingest.processed_chunks || 0}/${ingest.total_chunks}` : String(ingest.processed_chunks || 0);
      diagnosticsEl.appendChild(diagCard("Ingest Chunks", progress));
      diagnosticsEl.appendChild(diagCard("Ingest File", ingest.current_file || "Idle"));

      if (ingest.running) {
        setStatus("Indexing regulations...", false);
      } else if (ingest.last_error) {
        setStatus(ingest.last_error, true);
      }
    } catch (error) {
      console.error("Diagnostics refresh failed", error);
    }
  }

  async function ask() {
    const question = questionEl.value.trim();
    if (!question) {
      setStatus("Question is required.", true);
      questionEl.focus();
      return;
    }

    createUserMessage(question);
    activeAssistant = createAssistantMessage();
    askBtn.disabled = true;
    questionEl.value = "";
    setStatus("Thinking...", false);
    setThinking(activeAssistant.reasoning, `Thinking in ${explanationMode.replaceAll("_", " ")} mode...`, { animate: true, state: "thinking" });

    try {
      const response = await fetch("/ask/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          mode: modeEl.value || "auto",
          explanationMode: explanationMode,
          includeSources: includeSourcesEl.checked,
          conversationId: conversationId,
        }),
      });

      if (!response.ok || !response.body) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || "Request failed");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finalSources = [];

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.type === "conversation") {
            conversationId = event.conversation_id || conversationId;
          } else if (event.type === "meta") {
            modeUsedEl.textContent = String(event.mode_used || "auto").replaceAll("_", " ").toUpperCase();
            const explain = String(event.explanation_mode || explanationMode).replaceAll("_", " ");
            setThinking(
              activeAssistant.reasoning,
              (event.reasoning_summary || "Working through the best source path.") + ` Mode: ${explain}.`,
              { animate: true, state: "thinking" }
            );
          } else if (event.type === "answer") {
            activeAssistant.answer.textContent += event.delta || "";
            if ((activeAssistant.answer.textContent || "").trim()) {
              setStatus("Writing...", false);
            }
            scrollToBottom();
          } else if (event.type === "done") {
            finalSources = event.sources_preview || [];
          }
        }
      }

      activeAssistant.answer.textContent = activeAssistant.answer.textContent.trim() || "No answer returned.";
      renderSourceCards(activeAssistant.sources, finalSources);
      setStatus("Ready", false);
      setThinking(activeAssistant.reasoning, activeAssistant.reasoning.textContent, { animate: false, state: "done" });
      activeAssistant = null;
    } catch (error) {
      if (activeAssistant) {
        activeAssistant.answer.textContent = "";
        activeAssistant.sources.innerHTML = "";
        setThinking(activeAssistant.reasoning, "Thinking failed before the answer could be completed.", { animate: false, state: "done" });
      }
      setStatus((error && error.message) || "Something went wrong.", true);
    } finally {
      askBtn.disabled = false;
      questionEl.focus();
    }
  }

  explanationToggleEl.querySelectorAll(".segment").forEach((button) => {
    button.addEventListener("click", () => {
      syncExplanationToggle(button.dataset.explanationMode || "casual_fan");
    });
  });

  askBtn.addEventListener("click", ask);
  questionEl.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      ask();
    }
  });

  renderPresets();
  syncExplanationToggle("casual_fan");
  setStatus("Ready", false);
  modeUsedEl.textContent = "AUTO";
  refreshDiagnostics();
  ingestPoll = window.setInterval(refreshDiagnostics, 5000);
  window.addEventListener("beforeunload", () => {
    stopThinkingAnimation();
    if (ingestPoll) window.clearInterval(ingestPoll);
  });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initRagUi);
} else {
  initRagUi();
}
