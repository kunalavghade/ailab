const STORAGE_KEY = "ai-lab-state-v1";
const PAPER_STATUS_CYCLE = {
  todo: "reading",
  reading: "done",
  done: "todo"
};
const PAPER_STATUS_LABELS = {
  todo: "To read",
  reading: "Reading",
  done: "Read"
};

const allModules = [
  ...window.AI_LAB_DATA.modules.map((mod) => ({ ...mod, ...(window.AI_LAB_CORE_EXTRAS[mod.id] ?? {}) })),
  ...window.AI_LAB_EXTRA_MODULES
];
const allPapers = [...window.AI_LAB_DATA.papers, ...window.AI_LAB_EXTRA_PAPERS];
const allGlossary = window.AI_LAB_GLOSSARY;

const appState = {
  activeView: "architecture",
  glossaryCat: "All",
  searchQuery: "",
  persisted: loadPersistedState()
};

const ui = {
  archNavBtn: document.getElementById("archNavBtn"),
  specsNavBtn: document.getElementById("specsNavBtn"),
  coreNav: document.getElementById("coreNav"),
  frontierNav: document.getElementById("frontierNav"),
  glossaryNavBtn: document.getElementById("glossaryNavBtn"),
  papersNavBtn: document.getElementById("papersNavBtn"),
  globalSearch: document.getElementById("globalSearch"),
  mainContent: document.getElementById("mainContent"),
  overallPercent: document.getElementById("overallPercent"),
  overallBar: document.getElementById("overallBar"),
  overallMeta: document.getElementById("overallMeta"),
  exportBtn: document.getElementById("exportBtn"),
  importBtn: document.getElementById("importBtn"),
  resetBtn: document.getElementById("resetBtn"),
  importInput: document.getElementById("importInput"),
  toast: document.getElementById("toast")
};

let toastTimerId = null;

function escapeHtml(rawValue) {
  return String(rawValue)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function emptyPersistedState() {
  return { checkedById: {}, paperStatusById: {} };
}

function loadPersistedState() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return emptyPersistedState();
    }
    return sanitizePersistedState(JSON.parse(raw));
  } catch {
    return emptyPersistedState();
  }
}

function sanitizePersistedState(candidate) {
  const result = emptyPersistedState();
  if (!candidate || typeof candidate !== "object") {
    return result;
  }
  if (candidate.checkedById && typeof candidate.checkedById === "object") {
    for (const [id, value] of Object.entries(candidate.checkedById)) {
      if (value === true) {
        result.checkedById[id] = true;
      }
    }
  }
  if (candidate.paperStatusById && typeof candidate.paperStatusById === "object") {
    for (const [id, status] of Object.entries(candidate.paperStatusById)) {
      if (Object.hasOwn(PAPER_STATUS_CYCLE, status)) {
        result.paperStatusById[id] = status;
      }
    }
  }
  return result;
}

function savePersistedState() {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(appState.persisted));
  } catch {
    showToast("Could not save to local storage.");
  }
}

function renderProgressSummary() {
  const allChecks = allModules.flatMap((mod) => mod.checkpoints);
  const doneCount = allChecks.filter((item) => appState.persisted.checkedById[item.id] === true).length;
  const pct = allChecks.length === 0 ? 0 : Math.round((doneCount / allChecks.length) * 100);
  ui.overallPercent.textContent = `${pct}%`;
  ui.overallBar.style.width = `${pct}%`;
  ui.overallMeta.textContent = `${doneCount}/${allChecks.length} checkpoints · ${allModules.length} modules`;
}

function buildNavButtons(list) {
  return list
    .map((mod) => {
      const activeClass = appState.activeView === mod.id && !appState.searchQuery ? "nav-item is-active" : "nav-item";
      return `
        <button class="${activeClass}" type="button" data-view="${escapeHtml(mod.id)}">
          <span class="nav-index">${escapeHtml(mod.index)}</span>
          <span class="nav-text">${escapeHtml(mod.shortTitle)}</span>
        </button>
      `;
    })
    .join("");
}

function renderNavigation() {
  const searching = Boolean(appState.searchQuery.trim());
  ui.archNavBtn.className = appState.activeView === "architecture" && !searching ? "nav-item is-active" : "nav-item";
  ui.specsNavBtn.className = appState.activeView === "specs" && !searching ? "nav-item is-active" : "nav-item";
  ui.glossaryNavBtn.className = appState.activeView === "glossary" && !searching ? "nav-item is-active" : "nav-item";
  ui.papersNavBtn.className = appState.activeView === "papers" && !searching ? "nav-item is-active" : "nav-item";
  ui.coreNav.innerHTML = buildNavButtons(allModules.slice(0, 8));
  ui.frontierNav.innerHTML = buildNavButtons(allModules.slice(8));
}

function renderModuleView(mod) {
  const modIndex = allModules.findIndex((entry) => entry.id === mod.id);
  const prevMod = modIndex > 0 ? allModules[modIndex - 1] : null;
  const nextMod = modIndex < allModules.length - 1 ? allModules[modIndex + 1] : null;

  const tagsHtml = mod.tags.map((tag) => `<span class="tag">${escapeHtml(tag)}</span>`).join("");
  const depthHtml = mod.depthCards
    .map((card) => `
      <div class="concept-box">
        <h4>${escapeHtml(card.title)}</h4>
        <p>${escapeHtml(card.body)}</p>
      </div>
    `)
    .join("");

  const walkthroughHtml = mod.walkthrough && mod.walkthrough.length > 0
    ? `<section class="card"><h3>Step-by-Step Pipeline Walkthrough</h3><ol class="step-list">${mod.walkthrough.map((step) => `<li>${escapeHtml(step)}</li>`).join("")}</ol></section>`
    : "";

  const gotchasHtml = mod.gotchas && mod.gotchas.length > 0
    ? `<section class="card"><h3>Production Gotchas &amp; Failure Modes</h3><ul class="gotcha-list">${mod.gotchas.map((g) => `<li>${escapeHtml(g)}</li>`).join("")}</ul></section>`
    : "";

  const qaHtml = mod.qa && mod.qa.length > 0
    ? `<section class="card"><h3>Self-Check Research Q&amp;A</h3>${mod.qa.map((item) => `<details class="qa-item"><summary>${escapeHtml(item.q)}</summary><p>${escapeHtml(item.a)}</p></details>`).join("")}</section>`
    : "";

  const checksHtml = mod.checkpoints
    .map((item) => {
      const isDone = appState.persisted.checkedById[item.id] === true;
      return `
        <li class="check-item ${isDone ? "is-done" : ""}">
          <input type="checkbox" data-check-id="${escapeHtml(item.id)}" ${isDone ? "checked" : ""}>
          <span>${escapeHtml(item.text)}</span>
        </li>
      `;
    })
    .join("");

  ui.mainContent.innerHTML = `
    <header class="module-header">
      <p class="eyebrow">MODULE ${escapeHtml(mod.index)} OF ${allModules.length}</p>
      <h2>${escapeHtml(mod.title)}</h2>
      <p class="module-lead">${escapeHtml(mod.lead)}</p>
      <div class="tag-row">${tagsHtml}</div>
    </header>

    <section id="moduleExplainerMount"></section>

    <section class="card">
      <h3>Mental Model (Easy First)</h3>
      <p>${escapeHtml(mod.intuition)}</p>
      <div class="formula-box"><pre style="margin:0;white-space:pre-wrap">${escapeHtml(mod.formula)}</pre></div>
    </section>

    <section class="card">
      <h3>${escapeHtml(mod.labTitle)}</h3>
      <p>${escapeHtml(mod.labHint)}</p>
      <div id="labMount"></div>
    </section>

    <section class="card">
      <h3>Under the Hood (Full Research Depth)</h3>
      <div class="concept-grid">${depthHtml}</div>
    </section>

    ${walkthroughHtml}
    ${gotchasHtml}

    <section class="card">
      <h3>Core PyTorch Implementation</h3>
      <pre class="code-block"><code>${escapeHtml(mod.code)}</code></pre>
    </section>

    ${qaHtml}

    <section class="card">
      <h3>Mastery Checkpoints</h3>
      <ul class="checklist">${checksHtml}</ul>
    </section>

    <div class="module-footer-nav">
      ${prevMod ? `<button class="btn" type="button" data-jump="${escapeHtml(prevMod.id)}">← ${escapeHtml(prevMod.shortTitle)}</button>` : `<button class="btn" type="button" data-jump="architecture">← Architecture 3D</button>`}
      ${nextMod ? `<button class="btn btn-primary" type="button" data-jump="${escapeHtml(nextMod.id)}">${escapeHtml(nextMod.shortTitle)} →</button>` : `<button class="btn btn-primary" type="button" data-jump="glossary">A–Z Glossary →</button>`}
    </div>
  `;

  mountExplainerPlayer(document.getElementById("moduleExplainerMount"), mod.id);
  const mountNode = document.getElementById("labMount");
  const renderer = LAB_RENDERERS[mod.labType];
  if (mountNode && renderer) {
    renderer(mountNode);
  }
}

function renderGlossaryView() {
  const categories = ["All", ...new Set(allGlossary.map((g) => g.cat))];
  const chips = categories
    .map((cat) => `<button type="button" class="chip ${appState.glossaryCat === cat ? "is-active" : ""}" data-glossary-cat="${escapeHtml(cat)}">${escapeHtml(cat)}</button>`)
    .join("");
  const visible = allGlossary
    .filter((entry) => appState.glossaryCat === "All" || entry.cat === appState.glossaryCat)
    .sort((a, b) => a.term.localeCompare(b.term));

  const cards = visible
    .map((entry) => `
      <article class="glossary-card">
        <span class="glossary-cat">${escapeHtml(entry.cat)}</span>
        <h4>${escapeHtml(entry.term)}</h4>
        <p style="margin:0;font-size:12.5px;color:#c5d0e0">${escapeHtml(entry.def)}</p>
        <button class="btn btn-ghost" style="align-self:flex-start;padding:3px 8px;font-size:11.5px;margin-top:4px" type="button" data-jump="${escapeHtml(entry.mod)}">Open module →</button>
      </article>
    `)
    .join("");

  ui.mainContent.innerHTML = `
    <header class="module-header">
      <p class="eyebrow">A–Z REFERENCE</p>
      <h2>Modern AI Glossary (${allGlossary.length} terms)</h2>
      <p class="module-lead">Crisp plain-English definitions across LLMs, MoE, long context, reasoning RL, RAG, agents, quantization, multimodal, diffusion, and serving.</p>
    </header>
    <div class="chip-row">${chips}</div>
    <div class="glossary-grid">${cards}</div>
  `;
}

function renderPapersView() {
  const sorted = [...allPapers].sort((a, b) => Number(b.year) - Number(a.year));
  const cards = sorted
    .map((paper) => {
      const status = appState.persisted.paperStatusById[paper.id] ?? "todo";
      return `
        <article class="paper-card">
          <div>
            <div class="paper-meta">${escapeHtml(paper.year)} · ${escapeHtml(paper.venue)}</div>
            <h3 class="paper-title">${escapeHtml(paper.title)}</h3>
            <p class="paper-takeaway">${escapeHtml(paper.takeaway)}</p>
          </div>
          <button class="paper-status-btn" type="button" data-paper-id="${escapeHtml(paper.id)}" data-status="${escapeHtml(status)}">${escapeHtml(PAPER_STATUS_LABELS[status])}</button>
        </article>
      `;
    })
    .join("");
  ui.mainContent.innerHTML = `
    <header class="module-header">
      <p class="eyebrow">RESEARCH LIBRARY</p>
      <h2>Foundational &amp; Frontier Paper Shelf (${allPapers.length} papers)</h2>
      <p class="module-lead">Newest-first reading roadmap from Transformers and ViT through DeepSeek-V3/R1, Flow Matching, FlashAttention, AWQ, SAEs, and SWE-bench.</p>
    </header>
    <div class="paper-list">${cards}</div>
  `;
}

function renderSearchView(query) {
  const q = query.trim().toLowerCase();
  const matchedModules = allModules.filter((mod) => {
    const blob = [
      mod.title,
      mod.lead,
      mod.intuition,
      ...mod.tags,
      ...mod.depthCards.map((c) => `${c.title} ${c.body}`),
      ...(mod.qa ?? []).map((item) => `${item.q} ${item.a}`)
    ].join(" ").toLowerCase();
    return blob.includes(q);
  });
  const matchedGlossary = allGlossary.filter((g) => `${g.term} ${g.cat} ${g.def}`.toLowerCase().includes(q));
  const matchedPapers = allPapers.filter((p) => `${p.title} ${p.venue} ${p.takeaway} ${p.year}`.toLowerCase().includes(q));

  ui.mainContent.innerHTML = `
    <header class="module-header">
      <p class="eyebrow">GLOBAL SEARCH</p>
      <h2>Results for "${escapeHtml(query)}"</h2>
      <p class="module-lead">${matchedModules.length} modules · ${matchedGlossary.length} glossary terms · ${matchedPapers.length} papers</p>
    </header>
    <section class="card">
      <h3>Modules (${matchedModules.length})</h3>
      <div class="concept-grid">
        ${matchedModules.map((mod) => `<div class="concept-box"><h4>${escapeHtml(mod.index)} · ${escapeHtml(mod.title)}</h4><p>${escapeHtml(mod.lead)}</p><button class="btn" style="margin-top:8px" type="button" data-jump="${escapeHtml(mod.id)}">Open →</button></div>`).join("") || `<p>No matching modules.</p>`}
      </div>
    </section>
    <section class="card">
      <h3>Glossary (${matchedGlossary.length})</h3>
      <div class="glossary-grid">
        ${matchedGlossary.map((g) => `<article class="glossary-card"><span class="glossary-cat">${escapeHtml(g.cat)}</span><h4>${escapeHtml(g.term)}</h4><p style="margin:0;font-size:12.5px;color:#c5d0e0">${escapeHtml(g.def)}</p><button class="btn btn-ghost" style="align-self:flex-start;padding:3px 8px;font-size:11.5px" type="button" data-jump="${escapeHtml(g.mod)}">Open module →</button></article>`).join("") || `<p>No matching glossary terms.</p>`}
      </div>
    </section>
    <section class="card">
      <h3>Papers (${matchedPapers.length})</h3>
      <div class="paper-list">
        ${matchedPapers.map((p) => `<article class="paper-card"><div><div class="paper-meta">${escapeHtml(p.year)} · ${escapeHtml(p.venue)}</div><h3 class="paper-title">${escapeHtml(p.title)}</h3><p class="paper-takeaway">${escapeHtml(p.takeaway)}</p></div></article>`).join("") || `<p>No matching papers.</p>`}
      </div>
    </section>
  `;
}

function openView(viewId) {
  appState.searchQuery = "";
  ui.globalSearch.value = "";
  appState.activeView = viewId;
  render();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function render() {
  stopActiveExplainer();
  renderProgressSummary();
  renderNavigation();
  if (appState.searchQuery.trim()) {
    renderSearchView(appState.searchQuery);
    return;
  }
  if (appState.activeView === "architecture") {
    mountArchitectureStudio(ui.mainContent, openView);
    return;
  }
  if (appState.activeView === "specs") {
    mountModelSpecsView(ui.mainContent);
    return;
  }
  if (appState.activeView === "glossary") {
    renderGlossaryView();
    return;
  }
  if (appState.activeView === "papers") {
    renderPapersView();
    return;
  }
  const activeModule = allModules.find((mod) => mod.id === appState.activeView) ?? allModules[0];
  renderModuleView(activeModule);
}

function exportJson() {
  const blob = new Blob([JSON.stringify(appState.persisted, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "ai-lab-progress.json";
  link.click();
  URL.revokeObjectURL(url);
  showToast("Exported AI Lab progress.");
}

function importJson(event) {
  const file = event.target.files?.[0];
  if (!file) {
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    try {
      appState.persisted = sanitizePersistedState(JSON.parse(String(reader.result)));
      savePersistedState();
      render();
      showToast("Imported progress JSON.");
    } catch {
      showToast("Invalid JSON file.");
    } finally {
      event.target.value = "";
    }
  };
  reader.readAsText(file);
}

function showToast(message) {
  if (toastTimerId !== null) {
    window.clearTimeout(toastTimerId);
  }
  ui.toast.textContent = message;
  ui.toast.hidden = false;
  toastTimerId = window.setTimeout(() => {
    ui.toast.hidden = true;
    toastTimerId = null;
  }, 2400);
}

function bindEvents() {
  ui.globalSearch.addEventListener("input", (event) => {
    appState.searchQuery = event.target.value;
    render();
  });

  document.addEventListener("click", (event) => {
    const viewBtn = event.target.closest("[data-view], [data-jump]");
    if (viewBtn) {
      openView(viewBtn.dataset.view ?? viewBtn.dataset.jump);
      return;
    }
    const catBtn = event.target.closest("[data-glossary-cat]");
    if (catBtn) {
      appState.glossaryCat = catBtn.dataset.glossaryCat;
      renderGlossaryView();
      return;
    }
    const paperBtn = event.target.closest("[data-paper-id]");
    if (paperBtn) {
      const paperId = paperBtn.dataset.paperId;
      const current = appState.persisted.paperStatusById[paperId] ?? "todo";
      appState.persisted.paperStatusById[paperId] = PAPER_STATUS_CYCLE[current];
      savePersistedState();
      if (appState.activeView === "papers") {
        renderPapersView();
      }
    }
  });

  document.addEventListener("change", (event) => {
    const checkBox = event.target.closest("[data-check-id]");
    if (!checkBox) {
      return;
    }
    const checkId = checkBox.dataset.checkId;
    if (checkBox.checked) {
      appState.persisted.checkedById[checkId] = true;
    } else {
      delete appState.persisted.checkedById[checkId];
    }
    savePersistedState();
    renderProgressSummary();
    checkBox.closest(".check-item")?.classList.toggle("is-done", checkBox.checked);
  });

  ui.exportBtn.addEventListener("click", exportJson);
  ui.importBtn.addEventListener("click", () => ui.importInput.click());
  ui.importInput.addEventListener("change", importJson);
  ui.resetBtn.addEventListener("click", () => {
    appState.persisted = emptyPersistedState();
    savePersistedState();
    render();
    showToast("Cleared saved progress.");
  });
}

bindEvents();
render();
