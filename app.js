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

const labData = window.AI_LAB_DATA;
const appState = {
  activeView: "architecture",
  persisted: loadPersistedState()
};

const ui = {
  archNavBtn: document.getElementById("archNavBtn"),
  specsNavBtn: document.getElementById("specsNavBtn"),
  moduleNav: document.getElementById("moduleNav"),
  papersNavBtn: document.getElementById("papersNavBtn"),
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
  const allChecks = labData.modules.flatMap((mod) => mod.checkpoints);
  const doneCount = allChecks.filter((item) => appState.persisted.checkedById[item.id] === true).length;
  const pct = allChecks.length === 0 ? 0 : Math.round((doneCount / allChecks.length) * 100);
  ui.overallPercent.textContent = `${pct}%`;
  ui.overallBar.style.width = `${pct}%`;
  ui.overallMeta.textContent = `${doneCount}/${allChecks.length} checkpoints`;
}

function renderNavigation() {
  ui.archNavBtn.className = appState.activeView === "architecture" ? "nav-item is-active" : "nav-item";
  ui.specsNavBtn.className = appState.activeView === "specs" ? "nav-item is-active" : "nav-item";
  ui.papersNavBtn.className = appState.activeView === "papers" ? "nav-item is-active" : "nav-item";
  ui.moduleNav.innerHTML = labData.modules
    .map((mod) => {
      const activeClass = appState.activeView === mod.id ? "nav-item is-active" : "nav-item";
      return `
        <button class="${activeClass}" type="button" data-view="${escapeHtml(mod.id)}">
          <span class="nav-index">${escapeHtml(mod.index)}</span>
          <span class="nav-text">${escapeHtml(mod.shortTitle)}</span>
        </button>
      `;
    })
    .join("");
}

function renderModuleView(mod) {
  const modIndex = labData.modules.findIndex((entry) => entry.id === mod.id);
  const prevMod = modIndex > 0 ? labData.modules[modIndex - 1] : null;
  const nextMod = modIndex < labData.modules.length - 1 ? labData.modules[modIndex + 1] : null;

  const tagsHtml = mod.tags.map((tag) => `<span class="tag">${escapeHtml(tag)}</span>`).join("");
  const depthHtml = mod.depthCards
    .map((card) => `
      <div class="concept-box">
        <h4>${escapeHtml(card.title)}</h4>
        <p>${escapeHtml(card.body)}</p>
      </div>
    `)
    .join("");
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
      <p class="eyebrow">MODULE ${escapeHtml(mod.index)}</p>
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
      <h3>Under the Hood (Research Depth)</h3>
      <div class="concept-grid">${depthHtml}</div>
    </section>

    <section class="card">
      <h3>Core PyTorch Implementation</h3>
      <pre class="code-block"><code>${escapeHtml(mod.code)}</code></pre>
    </section>

    <section class="card">
      <h3>Mastery Checkpoints</h3>
      <ul class="checklist">${checksHtml}</ul>
    </section>

    <div class="module-footer-nav">
      ${prevMod ? `<button class="btn" type="button" data-jump="${escapeHtml(prevMod.id)}">← ${escapeHtml(prevMod.shortTitle)}</button>` : `<button class="btn" type="button" data-jump="architecture">← Architecture 3D</button>`}
      ${nextMod ? `<button class="btn btn-primary" type="button" data-jump="${escapeHtml(nextMod.id)}">${escapeHtml(nextMod.shortTitle)} →</button>` : `<button class="btn btn-primary" type="button" data-jump="papers">Paper Shelf →</button>`}
    </div>
  `;

  mountExplainerPlayer(document.getElementById("moduleExplainerMount"), mod.id);
  const mountNode = document.getElementById("labMount");
  const renderer = LAB_RENDERERS[mod.labType];
  if (mountNode && renderer) {
    renderer(mountNode);
  }
}

function renderPapersView() {
  const cards = labData.papers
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
      <h2>Foundational Paper Shelf</h2>
      <p class="module-lead">The core papers behind modern LLMs, Vision Transformers, multimodal models, diffusion, and high-throughput serving.</p>
    </header>
    <div class="paper-list">${cards}</div>
  `;
}

function openView(viewId) {
  appState.activeView = viewId;
  render();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function render() {
  stopActiveExplainer();
  renderProgressSummary();
  renderNavigation();
  if (appState.activeView === "architecture") {
    mountArchitectureStudio(ui.mainContent, openView);
    return;
  }
  if (appState.activeView === "specs") {
    mountModelSpecsView(ui.mainContent);
    return;
  }
  if (appState.activeView === "papers") {
    renderPapersView();
    return;
  }
  const activeModule = labData.modules.find((mod) => mod.id === appState.activeView) ?? labData.modules[0];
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
  document.addEventListener("click", (event) => {
    const viewBtn = event.target.closest("[data-view], [data-jump]");
    if (viewBtn) {
      openView(viewBtn.dataset.view ?? viewBtn.dataset.jump);
      return;
    }
    const paperBtn = event.target.closest("[data-paper-id]");
    if (paperBtn) {
      const paperId = paperBtn.dataset.paperId;
      const current = appState.persisted.paperStatusById[paperId] ?? "todo";
      appState.persisted.paperStatusById[paperId] = PAPER_STATUS_CYCLE[current];
      savePersistedState();
      renderPapersView();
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
