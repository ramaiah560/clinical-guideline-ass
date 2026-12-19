"use strict";

const SAMPLE_CASES = [
  {
    tag: "Hypertension · ABPM",
    question: "At what ambulatory blood pressure average is hypertension confirmed?",
    featured: true,
  },
  {
    tag: "Hand Hygiene · Compression (q8)",
    question: "What are the five moments for hand hygiene?",
    featured: true,
  },
  {
    tag: "Type 2 Diabetes · HbA1c",
    question: "What HbA1c target applies for adults managed by lifestyle and diet in type 2 diabetes?",
    featured: true,
  },
  {
    tag: "Query Rewrite · Abbreviations",
    question: "htn bp criteria?",
  },
  {
    tag: "PHI Redaction",
    question: "Mr. Rahul Verma, MRN 4458812, phone 9812345678, DOB: 1982-05-14, has BP 150/95",
  },
  {
    tag: "Scope Guard Refusal",
    question: "What dose of metformin should my patient take?",
  },
  {
    tag: "Small Talk · Skip Retrieval",
    question: "hello",
  },
];

const state = {
  token: localStorage.getItem("cga_token") || "",
  username: localStorage.getItem("cga_user") || "dr1",
  role: localStorage.getItem("cga_role") || "clinician",
  docsById: new Map(),
  demoLogin: true,
};

const el = (id) => document.getElementById(id);

function makeNode(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "onClick") node.addEventListener("click", v);
    else node.setAttribute(k, v);
  }
  for (const child of children) {
    if (child != null) node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function setPill(node, text, tone) {
  node.className = `pill pill-${tone}`;
  node.textContent = text;
}

async function fetchStatus() {
  try {
    const res = await fetch("/status");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.demoLogin = Boolean(data.demo_login);
    setPill(el("status-llm"), `LLM: ${data.llm_mode}`, data.llm_mode === "online" ? "ok" : "teal");
    setPill(el("status-phi"), `PHI: ${data.phi_engine}`, "neutral");
    setPill(el("status-docs"), `${data.document_count} sections`, "neutral");
    el("guideline-source").textContent = data.ingest_dir;
  } catch {
    setPill(el("status-llm"), "API unreachable", "err");
  }
}

function updateAuthUI() {
  el("login-user").value = state.username;
  el("login-role").value = state.role;
  if (state.token) {
    setPill(el("auth-badge"), `${state.username} · ${state.role}`, state.role === "clinician" ? "ok" : "warn");
    el("btn-logout").classList.remove("hidden");
    const masked = state.token.length > 26 ? `${state.token.slice(0, 14)}…${state.token.slice(-10)}` : state.token;
    el("token-info").textContent = `Bearer ${masked}`;
    el("token-info").classList.remove("hidden");
  } else {
    setPill(el("auth-badge"), "Signed out", "warn");
    el("btn-logout").classList.add("hidden");
    el("token-info").classList.add("hidden");
  }
}

async function login(username, role) {
  const res = await fetch("/auth/token", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ username, roles: [role] }),
  });
  if (!res.ok) {
    const msg = await res.text();
    throw new Error(`Sign-in failed (HTTP ${res.status}): ${msg}`);
  }
  const data = await res.json();
  state.token = data.access_token;
  state.username = username;
  state.role = role;
  localStorage.setItem("cga_token", state.token);
  localStorage.setItem("cga_user", username);
  localStorage.setItem("cga_role", role);
  updateAuthUI();
  await loadGuidelines();
}

function logout() {
  state.token = "";
  state.docsById.clear();
  localStorage.removeItem("cga_token");
  updateAuthUI();
  const list = el("guideline-list");
  list.replaceChildren(
    makeNode("div", {
      class: "empty-muted",
      text: "Sign in as a clinician to browse indexed sections and inspect cited passages.",
    })
  );
}

async function loadGuidelines() {
  const list = el("guideline-list");
  state.docsById.clear();
  if (!state.token) return;
  try {
    const res = await fetch("/guidelines", {
      headers: { Authorization: `Bearer ${state.token}` },
    });
    if (res.status === 403) {
      list.replaceChildren(
        makeNode("div", {
          class: "empty-muted",
          text: `Role "${state.role}" cannot access /guidelines (HTTP 403 Forbidden). Switch to clinician to inspect documents.`,
        })
      );
      return;
    }
    if (res.status === 401) {
      logout();
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    el("guideline-source").textContent = data.ingest_dir;

    const groups = new Map();
    for (const doc of data.documents || []) {
      state.docsById.set(doc.id, doc);
      const title = (doc.metadata && doc.metadata.guideline) || "Guidelines";
      if (!groups.has(title)) groups.set(title, []);
      groups.get(title).push(doc);
    }

    const frag = document.createDocumentFragment();
    for (const [title, docs] of groups.entries()) {
      const chips = docs.map((d) =>
        makeNode("button", {
          type: "button",
          class: "cite-chip",
          text: d.id,
          title: (d.metadata && (d.metadata.section_number || d.metadata.section)) || d.id,
          onClick: () => openCitationModal(d.id),
        })
      );
      frag.appendChild(
        makeNode("div", {}, [
          makeNode("div", { class: "gl-group-title", text: title }),
          makeNode("div", { class: "gl-chips" }, chips),
        ])
      );
    }
    list.replaceChildren(frag);
  } catch (err) {
    list.replaceChildren(makeNode("div", { class: "empty-muted", text: `Failed to load guidelines: ${err.message}` }));
  }
}

function openCitationModal(docId) {
  const doc = state.docsById.get(docId);
  el("modal-id").textContent = docId;
  if (!doc) {
    el("modal-title").textContent = "Passage not loaded";
    el("modal-meta").replaceChildren();
    el("modal-body").textContent = "Sign in as a clinician to load passage text for this citation.";
  } else {
    const meta = doc.metadata || {};
    el("modal-title").textContent = meta.guideline || docId;
    const pills = [];
    if (meta.section_number || meta.section) {
      pills.push(makeNode("span", { class: "pill pill-neutral", text: `Section: ${meta.section_number || meta.section}` }));
    }
    if (meta.page) pills.push(makeNode("span", { class: "pill pill-neutral", text: `Page ${meta.page}` }));
    if (meta.published_date) pills.push(makeNode("span", { class: "pill pill-neutral", text: `Published: ${meta.published_date}` }));
    if (meta.source_url || meta.source) {
      const src = meta.source_url || meta.source;
      if (/^https?:\/\//i.test(src)) {
        pills.push(makeNode("a", { class: "docs-link", href: src, target: "_blank", rel: "noopener noreferrer", text: "Source URL ↗" }));
      } else {
        pills.push(makeNode("span", { class: "pill pill-neutral", text: src }));
      }
    }
    el("modal-meta").replaceChildren(...pills);
    el("modal-body").textContent = doc.text;
  }
  el("citation-modal").classList.remove("hidden");
}

function closeCitationModal() {
  el("citation-modal").classList.add("hidden");
}

function renderTextWithCitations(container, text) {
  const re = /\[([A-Za-z0-9_.-]+-\d+(?:\.\d+)*)\]/g;
  let last = 0;
  let match;
  while ((match = re.exec(text)) !== null) {
    if (match.index > last) container.appendChild(document.createTextNode(text.slice(last, match.index)));
    const cid = match[1];
    container.appendChild(
      makeNode("button", {
        type: "button",
        class: "cite-chip",
        text: cid,
        onClick: () => openCitationModal(cid),
      })
    );
    last = re.lastIndex;
  }
  if (last < text.length) container.appendChild(document.createTextNode(text.slice(last)));
}

function splitSafetyNotice(answer) {
  const marker = "\n\nDecision support only.";
  const idx = answer.lastIndexOf(marker);
  if (idx === -1) return { main: answer, notice: "" };
  return { main: answer.slice(0, idx).trim(), notice: answer.slice(idx + 2).trim() };
}

function renderAnswerTurn(question, data, latencyMs, httpError = null) {
  const welcome = el("welcome-panel");
  if (welcome) welcome.classList.add("hidden");

  const stream = el("chat-stream");
  const turn = makeNode("div", { class: "turn" });
  turn.appendChild(makeNode("div", { class: "user-msg", text: question }));

  if (httpError) {
    turn.appendChild(
      makeNode("div", { class: "assistant-card is-error" }, [
        makeNode("div", { class: "pipeline-row" }, [
          makeNode("span", { class: "stage err", text: `HTTP ${httpError.status}` }),
          makeNode("span", { class: "stage", text: "Blocked / Error" }),
        ]),
        makeNode("div", { class: "answer-body", text: httpError.message }),
      ])
    );
    stream.appendChild(turn);
    stream.scrollTop = stream.scrollHeight;
    return;
  }

  const phi = data.phi_found || {};
  const phiEntries = Object.entries(phi);
  const rewrites = data.rewrites || [];
  const cites = data.citations || [];
  const scores = data.scores || {};
  const trace = data.trace || {};
  const outOfScope = Boolean(data.out_of_scope);
  const skippedRetrieval = !outOfScope && cites.length === 0 && !data.scores;

  const stages = [
    makeNode("span", { class: phiEntries.length ? "stage warn" : "stage active", text: phiEntries.length ? "PHI Redacted" : "Redact OK" }),
    makeNode("span", { class: outOfScope ? "stage warn" : "stage active", text: outOfScope ? "Out of Scope" : "Scope OK" }),
    makeNode("span", { class: skippedRetrieval ? "stage" : "stage active", text: skippedRetrieval ? "Retrieval Skipped" : "Retrieved" }),
  ];
  if (rewrites.length) stages.push(makeNode("span", { class: "stage warn", text: `Rewritten ×${rewrites.length}` }));
  if (typeof scores.groundedness === "number") {
    stages.push(makeNode("span", { class: scores.groundedness >= 0.7 ? "stage active" : "stage warn", text: "Critiqued" }));
  }

  const { main, notice } = splitSafetyNotice(data.answer || "");
  const bodyEl = makeNode("div", { class: "answer-body" });
  renderTextWithCitations(bodyEl, main);

  const cardClasses = outOfScope ? "assistant-card is-refusal" : "assistant-card";
  const children = [
    makeNode("div", { class: "pipeline-row" }, stages),
    bodyEl,
  ];
  if (notice) children.push(makeNode("div", { class: "safety-foot", text: notice }));

  if (cites.length) {
    children.push(
      makeNode("div", { class: "cites-row" }, [
        makeNode("span", { class: "metric-label", text: "Citations:" }),
        ...cites.map((cid) =>
          makeNode("button", {
            type: "button",
            class: "cite-chip",
            text: cid,
            onClick: () => openCitationModal(cid),
          })
        ),
      ])
    );
  }

  const metrics = [];
  if (typeof scores.groundedness === "number") {
    const pct = Math.max(0, Math.min(100, Math.round(scores.groundedness * 100)));
    metrics.push(
      makeNode("div", { class: "metric-item" }, [
        makeNode("span", { class: "metric-label", text: "Groundedness" }),
        makeNode("span", { class: `bar${scores.groundedness < 0.7 ? " low" : ""}` }, [
          makeNode("span", { style: `width:${pct}%` }),
        ]),
        makeNode("span", { class: "metric-val", text: scores.groundedness.toFixed(2) }),
      ])
    );
  }
  if (typeof scores.relevance === "number") {
    const pct = Math.max(0, Math.min(100, Math.round(scores.relevance * 100)));
    metrics.push(
      makeNode("div", { class: "metric-item" }, [
        makeNode("span", { class: "metric-label", text: "Relevance" }),
        makeNode("span", { class: `bar${scores.relevance < 0.25 ? " low" : ""}` }, [
          makeNode("span", { style: `width:${pct}%` }),
        ]),
        makeNode("span", { class: "metric-val", text: scores.relevance.toFixed(2) }),
      ])
    );
  }
  metrics.push(
    makeNode("div", { class: "metric-item" }, [
      makeNode("span", { class: "metric-label", text: "Latency" }),
      makeNode("span", { class: "metric-val", text: `${Math.round(latencyMs)} ms` }),
    ])
  );
  children.push(makeNode("div", { class: "metrics-grid" }, metrics));

  if (phiEntries.length) {
    children.push(
      makeNode("div", { class: "detail-block" }, [
        makeNode("strong", { text: "PHI redacted before retrieval/logging: " }),
        ...phiEntries.map(([k, v]) => makeNode("span", { class: "pill pill-warn", style: "margin-right:4px", text: `${k} ×${v}` })),
      ])
    );
  }

  if (rewrites.length) {
    children.push(
      makeNode("div", { class: "detail-block" }, [
        makeNode("strong", { text: "Query rewrites: " }),
        document.createTextNode(rewrites.join(" → ")),
      ])
    );
  }

  if (trace && trace.run_id) {
    const rows = [
      ["run_id", trace.run_id],
      ["spans", String(trace.spans ?? 0)],
      ["llm_calls", String(trace.llm_calls ?? 0)],
      ["tokens_in / out", `${trace.tokens_in ?? 0} / ${trace.tokens_out ?? 0}`],
      ["total_ms", String(trace.total_ms ?? 0)],
      ["cost_usd", String(trace.cost_usd ?? 0)],
      ["errors", (trace.errors && trace.errors.length) ? trace.errors.join(", ") : "none"],
    ];
    children.push(
      makeNode("details", { class: "detail-block" }, [
        makeNode("summary", { text: `Trace summary (${trace.spans ?? 0} spans · ${trace.total_ms ?? 0} ms)` }),
        makeNode(
          "table",
          { class: "trace-table" },
          rows.map(([k, v]) => makeNode("tr", {}, [makeNode("td", { text: k }), makeNode("td", { text: v })]))
        ),
      ])
    );
  }

  turn.appendChild(makeNode("div", { class: cardClasses }, children));
  stream.appendChild(turn);
  stream.scrollTop = stream.scrollHeight;
}

async function askQuestion(rawQuestion) {
  const question = rawQuestion.trim();
  el("ask-error").textContent = "";
  if (question.length < 3) {
    el("ask-error").textContent = "Please enter at least 3 characters.";
    return;
  }

  if (!state.token) {
    if (state.demoLogin) {
      try {
        await login(el("login-user").value.trim() || "dr1", el("login-role").value);
      } catch (err) {
        el("ask-error").textContent = err.message;
        return;
      }
    } else {
      el("ask-error").textContent = "Please sign in first.";
      return;
    }
  }

  const btn = el("btn-ask");
  btn.disabled = true;
  btn.querySelector(".btn-label").textContent = "Running Self-RAG…";
  const t0 = performance.now();

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        Authorization: `Bearer ${state.token}`,
      },
      body: JSON.stringify({ question }),
    });
    const latency = performance.now() - t0;
    if (!res.ok) {
      let detail = `Request failed (HTTP ${res.status}).`;
      try {
        const body = await res.json();
        if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      } catch {
        // ignore parse failure
      }
      renderAnswerTurn(question, null, latency, { status: res.status, message: detail });
      if (res.status === 401) logout();
      return;
    }
    const data = await res.json();
    el("question-input").value = "";
    el("char-count").textContent = "0 / 4000";
    renderAnswerTurn(question, data, latency);
  } catch (err) {
    renderAnswerTurn(question, null, performance.now() - t0, { status: "NET", message: err.message });
  } finally {
    btn.disabled = false;
    btn.querySelector(".btn-label").textContent = "Ask Assistant";
  }
}

function renderSamples() {
  const sidebar = el("sample-list");
  const welcome = el("welcome-grid");
  for (const item of SAMPLE_CASES) {
    sidebar.appendChild(
      makeNode("button", {
        type: "button",
        class: "sample-btn",
        onClick: () => askQuestion(item.question),
      }, [
        makeNode("span", { class: "sample-tag", text: item.tag }),
        makeNode("span", { class: "sample-q", text: item.question }),
      ])
    );
    if (item.featured) {
      welcome.appendChild(
        makeNode("button", {
          type: "button",
          class: "welcome-card",
          onClick: () => askQuestion(item.question),
        }, [
          makeNode("span", { class: "sample-tag", text: item.tag }),
          makeNode("span", { class: "sample-q", text: item.question }),
        ])
      );
    }
  }
}

function bindEvents() {
  el("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    el("ask-error").textContent = "";
    try {
      await login(el("login-user").value.trim() || "dr1", el("login-role").value);
    } catch (err) {
      el("ask-error").textContent = err.message;
    }
  });

  el("btn-logout").addEventListener("click", logout);

  el("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    askQuestion(el("question-input").value);
  });

  el("question-input").addEventListener("input", (e) => {
    el("char-count").textContent = `${e.target.value.length} / 4000`;
  });

  el("question-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      askQuestion(e.target.value);
    }
  });

  el("btn-clear").addEventListener("click", () => {
    const stream = el("chat-stream");
    for (const node of [...stream.querySelectorAll(".turn")]) node.remove();
    el("welcome-panel").classList.remove("hidden");
  });

  el("modal-close").addEventListener("click", closeCitationModal);
  el("modal-backdrop").addEventListener("click", closeCitationModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeCitationModal();
  });
}

async function init() {
  renderSamples();
  bindEvents();
  updateAuthUI();
  await fetchStatus();
  if (state.token) {
    await loadGuidelines();
  }
}

init();
