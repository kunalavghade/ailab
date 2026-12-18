const GPU_PRESETS = {
  rtx3050: { label: "RTX 3050 4GB (Laptop)", tflops: 9, bandwidthTbS: 0.192 },
  rtx4090: { label: "RTX 4090 24GB", tflops: 165, bandwidthTbS: 1.008 },
  a100: { label: "A100 80GB SXM", tflops: 312, bandwidthTbS: 2.039 },
  h100: { label: "H100 80GB SXM", tflops: 989, bandwidthTbS: 3.35 }
};

const ATTN_TOKENS = ["The", "cat", "sat", "on", "the", "warm", "mat"];
const ATTN_VECTORS = [
  [0.8, 0.1, 0.9, 0.2],
  [0.2, 0.95, 0.1, 0.85],
  [0.15, 0.7, 0.2, 0.9],
  [0.75, 0.25, 0.85, 0.15],
  [0.82, 0.12, 0.88, 0.18],
  [0.4, 0.6, 0.3, 0.55],
  [0.25, 0.88, 0.15, 0.78]
];

const SAMPLE_LOGITS = [
  { token: "Paris", logit: 4.8 },
  { token: "Lyon", logit: 3.1 },
  { token: "Marseille", logit: 2.6 },
  { token: "France", logit: 2.2 },
  { token: "London", logit: 1.6 },
  { token: "Berlin", logit: 1.2 },
  { token: "cheese", logit: 0.4 },
  { token: "moon", logit: -0.6 }
];

const LAB_RENDERERS = {
  attention: mountAttentionLab,
  rope: mountRopeLab,
  bpe: mountBpeLab,
  decoding: mountDecodingLab,
  scaling: mountScalingLab,
  roofline: mountRooflineLab,
  vit: mountVitLab,
  diffusion: mountDiffusionLab,
  moe: mountMoeLab,
  context: mountContextLab,
  rag: mountRagLab,
  quant: mountQuantLab
};

function softmax(values) {
  const finiteValues = values.filter(Number.isFinite);
  const maxVal = finiteValues.length > 0 ? Math.max(...finiteValues) : 0;
  const exps = values.map((v) => (Number.isFinite(v) ? Math.exp(v - maxVal) : 0));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  if (sum === 0) {
    return exps;
  }
  return exps.map((v) => v / sum);
}

function dot(vecA, vecB) {
  let total = 0;
  for (let idx = 0; idx < vecA.length; idx += 1) {
    total += vecA[idx] * vecB[idx];
  }
  return total;
}

function formatNumber(value) {
  if (value >= 1e12) {
    return `${(value / 1e12).toFixed(2)}T`;
  }
  if (value >= 1e9) {
    return `${(value / 1e9).toFixed(2)}B`;
  }
  if (value >= 1e6) {
    return `${(value / 1e6).toFixed(2)}M`;
  }
  if (value >= 1e3) {
    return `${(value / 1e3).toFixed(1)}K`;
  }
  return String(Math.round(value));
}

function formatBytes(bytes) {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = bytes;
  let unitIdx = 0;
  while (size >= 1024 && unitIdx < units.length - 1) {
    size /= 1024;
    unitIdx += 1;
  }
  return `${size.toFixed(size >= 100 ? 0 : 2)} ${units[unitIdx]}`;
}

function computeAttentionMatrix(isCausal, temperature, shouldScale) {
  const dk = ATTN_VECTORS[0].length;
  const scale = (shouldScale ? 1 / Math.sqrt(dk) : 1) / temperature;
  return ATTN_TOKENS.map((_, rowIdx) => {
    const rawRow = ATTN_TOKENS.map((__, colIdx) => {
      if (isCausal && colIdx > rowIdx) {
        return Number.NEGATIVE_INFINITY;
      }
      return dot(ATTN_VECTORS[rowIdx], ATTN_VECTORS[colIdx]) * scale;
    });
    return softmax(rawRow);
  });
}

function mountAttentionLab(container) {
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label class="checkbox-row">
          <input id="attnCausal" type="checkbox" checked>
          <span>Causal mask (decoder / GPT)</span>
        </label>
      </div>
      <div class="control-field">
        <label class="checkbox-row">
          <input id="attnScale" type="checkbox" checked>
          <span>Scale by 1 / √dₖ</span>
        </label>
      </div>
      <div class="control-field">
        <label><span>Temperature</span><strong id="attnTempVal">0.50</strong></label>
        <input id="attnTemp" type="range" min="0.1" max="2.5" step="0.05" value="0.5">
      </div>
    </div>
    <div class="heatmap-wrap" id="attnHeatmap"></div>
    <p class="topic-note" id="attnInsight" style="margin-top:10px;font-size:12.5px;color:#8b98ad"></p>
  `;

  const causalEl = container.querySelector("#attnCausal");
  const scaleEl = container.querySelector("#attnScale");
  const tempEl = container.querySelector("#attnTemp");
  const tempValEl = container.querySelector("#attnTempVal");
  const mapEl = container.querySelector("#attnHeatmap");
  const insightEl = container.querySelector("#attnInsight");

  function render() {
    const temp = Number(tempEl.value);
    tempValEl.textContent = temp.toFixed(2);
    const matrix = computeAttentionMatrix(causalEl.checked, temp, scaleEl.checked);
    const headRow = ATTN_TOKENS.map((tok) => `<th>${escapeHtml(tok)}</th>`).join("");
    const bodyRows = matrix
      .map((row, rIdx) => {
        const cells = row
          .map((weight, cIdx) => {
            if (causalEl.checked && cIdx > rIdx) {
              return `<td style="background:#0c1018;color:#485366">masked</td>`;
            }
            const alpha = Math.min(0.92, Math.max(0.06, weight * 1.15));
            const textColor = weight > 0.45 ? "#0b0e14" : "#e6ecf5";
            return `<td style="background:rgba(122,162,255,${alpha.toFixed(2)});color:${textColor}">${(weight * 100).toFixed(0)}%</td>`;
          })
          .join("");
        return `<tr><th>${escapeHtml(ATTN_TOKENS[rIdx])}</th>${cells}</tr>`;
      })
      .join("");
    mapEl.innerHTML = `<table class="heatmap"><thead><tr><th>q \\ k</th>${headRow}</tr></thead><tbody>${bodyRows}</tbody></table>`;
    const lastRow = matrix[matrix.length - 1];
    const maxWeight = Math.max(...lastRow);
    const maxIdx = lastRow.indexOf(maxWeight);
    insightEl.textContent = `Token "${ATTN_TOKENS[ATTN_TOKENS.length - 1]}" attends most strongly to "${ATTN_TOKENS[maxIdx]}" (${(maxWeight * 100).toFixed(1)}%). Row sums always equal 100%.`;
  }

  causalEl.addEventListener("change", render);
  scaleEl.addEventListener("change", render);
  tempEl.addEventListener("input", render);
  render();
}

function mountRopeLab(container) {
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>RoPE base</span><strong id="ropeBaseVal">10000</strong></label>
        <input id="ropeBase" type="range" min="100" max="500000" step="100" value="10000">
      </div>
      <div class="control-field">
        <label><span>d_model</span><strong id="llmDVal">4096</strong></label>
        <input id="llmD" type="number" class="num-input" value="4096" min="128" max="16384" step="128">
      </div>
      <div class="control-field">
        <label><span>n_layers</span><strong id="llmLVal">32</strong></label>
        <input id="llmL" type="number" class="num-input" value="32" min="1" max="128">
      </div>
      <div class="control-field">
        <label><span>n_heads / n_kv_heads</span><strong id="llmGqaVal">32 / 8</strong></label>
        <div style="display:flex;gap:6px">
          <input id="llmHeads" type="number" class="num-input" value="32" min="1" max="128">
          <input id="llmKvHeads" type="number" class="num-input" value="8" min="1" max="128">
        </div>
      </div>
      <div class="control-field">
        <label><span>vocab_size</span><strong id="llmVocabVal">128256</strong></label>
        <input id="llmVocab" type="number" class="num-input" value="128256" min="1000" max="300000" step="1000">
      </div>
    </div>
    <canvas id="ropeCanvas" class="rope-chart" width="840" height="180"></canvas>
    <div class="stat-strip" id="llmStats"></div>
  `;

  const baseEl = container.querySelector("#ropeBase");
  const dEl = container.querySelector("#llmD");
  const lEl = container.querySelector("#llmL");
  const hEl = container.querySelector("#llmHeads");
  const kvEl = container.querySelector("#llmKvHeads");
  const vEl = container.querySelector("#llmVocab");
  const canvas = container.querySelector("#ropeCanvas");
  const statsEl = container.querySelector("#llmStats");

  function render() {
    const base = Number(baseEl.value);
    const dModel = Math.max(64, Number(dEl.value) || 4096);
    const nLayers = Math.max(1, Number(lEl.value) || 32);
    const nHeads = Math.max(1, Number(hEl.value) || 32);
    const nKvHeads = Math.min(nHeads, Math.max(1, Number(kvEl.value) || 8));
    const vocab = Math.max(1000, Number(vEl.value) || 128256);

    container.querySelector("#ropeBaseVal").textContent = String(base);
    container.querySelector("#llmDVal").textContent = String(dModel);
    container.querySelector("#llmLVal").textContent = String(nLayers);
    container.querySelector("#llmGqaVal").textContent = `${nHeads} / ${nKvHeads}`;
    container.querySelector("#llmVocabVal").textContent = String(vocab);

    const dHead = dModel / nHeads;
    const attnPerLayer = 2 * dModel * dModel + 2 * dModel * (nKvHeads * dHead);
    const dFf = Math.round(((dModel * 8) / 3) / 256) * 256;
    const mlpPerLayer = 3 * dModel * dFf;
    const normPerLayer = 2 * dModel;
    const embParams = vocab * dModel;
    const totalParams = nLayers * (attnPerLayer + mlpPerLayer + normPerLayer) + 2 * embParams;

    statsEl.innerHTML = `
      <div class="stat-tile"><div class="stat-tile-label">Est. Total Params</div><div class="stat-tile-value">${formatNumber(totalParams)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">SwiGLU d_ff</div><div class="stat-tile-value">${dFf}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">GQA Compression</div><div class="stat-tile-value">${(nHeads / nKvHeads).toFixed(1)}×</div></div>
      <div class="stat-tile"><div class="stat-tile-label">BF16 Weights RAM</div><div class="stat-tile-value">${formatBytes(totalParams * 2)}</div></div>
    `;

    drawRopeCurve(canvas, base);
  }

  for (const el of [baseEl, dEl, lEl, hEl, kvEl, vEl]) {
    el.addEventListener("input", render);
  }
  render();
}

function drawRopeCurve(canvas, base) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#0c111a";
  ctx.fillRect(0, 0, width, height);

  const dims = 32;
  const maxDist = 256;
  const padX = 40;
  const padY = 22;
  const plotW = width - padX * 2;
  const plotH = height - padY * 2;

  ctx.strokeStyle = "#273142";
  ctx.beginPath();
  ctx.moveTo(padX, padY + plotH / 2);
  ctx.lineTo(padX + plotW, padY + plotH / 2);
  ctx.stroke();

  ctx.strokeStyle = "#7aa2ff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let dist = 0; dist <= maxDist; dist += 1) {
    let avgCos = 0;
    for (let idx = 0; idx < dims; idx += 1) {
      const freq = Math.pow(base, (-2 * idx) / (dims * 2));
      avgCos += Math.cos(dist * freq);
    }
    avgCos /= dims;
    const x = padX + (dist / maxDist) * plotW;
    const y = padY + ((1 - avgCos) / 2) * plotH;
    if (dist === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();

  ctx.fillStyle = "#8b98ad";
  ctx.font = "11px monospace";
  ctx.fillText("Relative RoPE dot-product decay vs distance (0 → 256 tokens)", padX, 14);
  ctx.fillText("1.0", 8, padY + 4);
  ctx.fillText("0.0", 8, padY + plotH / 2 + 4);
  ctx.fillText("-1.0", 4, padY + plotH + 4);
}

function mountBpeLab(container) {
  let tokens = [];
  let merges = [];

  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field" style="grid-column:1 / -1">
        <label><span>Input text</span><strong id="bpeCountLabel"></strong></label>
        <input id="bpeInput" class="text-input" type="text" value="low lower lowest newer wider low lower">
      </div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button id="bpeMergeBtn" class="btn btn-primary" type="button">Merge Next Pair</button>
      <button id="bpeResetBtn" class="btn" type="button">Reset Tokens</button>
    </div>
    <div id="bpeTokens" class="token-strip"></div>
    <div id="bpeMerges" style="margin-top:12px;font-family:var(--mono);font-size:12px;color:#8b98ad"></div>
  `;

  const inputEl = container.querySelector("#bpeInput");
  const countEl = container.querySelector("#bpeCountLabel");
  const tokensEl = container.querySelector("#bpeTokens");
  const mergesEl = container.querySelector("#bpeMerges");

  function reset() {
    tokens = Array.from(inputEl.value).map((ch) => (ch === " " ? "▁" : ch));
    merges = [];
    render();
  }

  function findBestPair() {
    const countsByPair = new Map();
    for (let idx = 0; idx < tokens.length - 1; idx += 1) {
      const key = `${tokens[idx]}\t${tokens[idx + 1]}`;
      countsByPair.set(key, (countsByPair.get(key) ?? 0) + 1);
    }
    let bestKey = null;
    let bestCount = 1;
    for (const [key, count] of countsByPair.entries()) {
      if (count > bestCount) {
        bestCount = count;
        bestKey = key;
      }
    }
    return bestKey ? { pair: bestKey.split("\t"), count: bestCount } : null;
  }

  function mergeNext() {
    const best = findBestPair();
    if (!best) {
      mergesEl.textContent = merges.length > 0
        ? `Learned ${merges.length} merge(s). No repeated adjacent pairs left.`
        : "No repeated adjacent pairs found.";
      return;
    }
    const [left, right] = best.pair;
    const joined = left + right;
    const nextTokens = [];
    let idx = 0;
    while (idx < tokens.length) {
      if (idx + 1 < tokens.length && tokens[idx] === left && tokens[idx + 1] === right) {
        nextTokens.push(joined);
        idx += 2;
      } else {
        nextTokens.push(tokens[idx]);
        idx += 1;
      }
    }
    tokens = nextTokens;
    merges.push(`${left} + ${right} → ${joined} (×${best.count})`);
    render();
  }

  function render() {
    const rawLen = Array.from(inputEl.value).length;
    const ratio = tokens.length > 0 ? (rawLen / tokens.length).toFixed(2) : "1.00";
    countEl.textContent = `${tokens.length} tokens · ${ratio}× compression`;
    tokensEl.innerHTML = tokens.map((tok) => `<span class="token-chip">${escapeHtml(tok)}</span>`).join("");
    mergesEl.textContent = merges.length > 0 ? `Merges: ${merges.join("  |  ")}` : "Click 'Merge Next Pair' to build subword tokens.";
  }

  inputEl.addEventListener("input", reset);
  container.querySelector("#bpeMergeBtn").addEventListener("click", mergeNext);
  container.querySelector("#bpeResetBtn").addEventListener("click", reset);
  reset();
}

function mountDecodingLab(container) {
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>Temperature</span><strong id="decTempVal">0.80</strong></label>
        <input id="decTemp" type="range" min="0.1" max="2.5" step="0.05" value="0.8">
      </div>
      <div class="control-field">
        <label><span>Top-K</span><strong id="decKVal">6</strong></label>
        <input id="decK" type="range" min="1" max="8" step="1" value="6">
      </div>
      <div class="control-field">
        <label><span>Top-P (Nucleus)</span><strong id="decPVal">0.90</strong></label>
        <input id="decP" type="range" min="0.1" max="1.0" step="0.05" value="0.9">
      </div>
    </div>
    <div id="decDist" class="dist-list"></div>
    <hr style="border:none;border-top:1px solid #273142;margin:18px 0">
    <div class="lab-grid">
      <div class="control-field">
        <label><span>Context (tokens)</span><strong id="kvSeqVal">32768</strong></label>
        <input id="kvSeq" type="range" min="1024" max="131072" step="1024" value="32768">
      </div>
      <div class="control-field">
        <label><span>Batch size</span><strong id="kvBatchVal">8</strong></label>
        <input id="kvBatch" type="range" min="1" max="64" step="1" value="8">
      </div>
      <div class="control-field">
        <label><span>Precision</span></label>
        <select id="kvBytes" class="select-input">
          <option value="2" selected>BF16 / FP16 (2 bytes)</option>
          <option value="1">FP8 (1 byte)</option>
        </select>
      </div>
    </div>
    <div id="kvStats" class="stat-strip"></div>
  `;

  const tempEl = container.querySelector("#decTemp");
  const kEl = container.querySelector("#decK");
  const pEl = container.querySelector("#decP");
  const seqEl = container.querySelector("#kvSeq");
  const batchEl = container.querySelector("#kvBatch");
  const bytesEl = container.querySelector("#kvBytes");

  function render() {
    const temp = Number(tempEl.value);
    const topK = Number(kEl.value);
    const topP = Number(pEl.value);
    container.querySelector("#decTempVal").textContent = temp.toFixed(2);
    container.querySelector("#decKVal").textContent = String(topK);
    container.querySelector("#decPVal").textContent = topP.toFixed(2);

    const probs = softmax(SAMPLE_LOGITS.map((entry) => entry.logit / temp));
    let cumulative = 0;
    const rows = SAMPLE_LOGITS.map((entry, idx) => {
      const prob = probs[idx];
      const keptByP = cumulative < topP || idx === 0;
      cumulative += prob;
      const isKept = idx < topK && keptByP;
      return `
        <div class="dist-row ${isKept ? "" : "is-filtered"}">
          <span>${escapeHtml(entry.token)}</span>
          <div class="dist-bar-bg"><div class="dist-bar-fill" style="width:${(prob * 100).toFixed(1)}%"></div></div>
          <span>${(prob * 100).toFixed(1)}%</span>
        </div>
      `;
    });
    container.querySelector("#decDist").innerHTML = rows.join("");

    const seq = Number(seqEl.value);
    const batch = Number(batchEl.value);
    const elemBytes = Number(bytesEl.value);
    container.querySelector("#kvSeqVal").textContent = String(seq);
    container.querySelector("#kvBatchVal").textContent = String(batch);

    const mhaBytes = 2 * 32 * 32 * 128 * seq * batch * elemBytes;
    const gqaBytes = 2 * 32 * 8 * 128 * seq * batch * elemBytes;
    container.querySelector("#kvStats").innerHTML = `
      <div class="stat-tile"><div class="stat-tile-label">8B MHA KV Cache (32 kv)</div><div class="stat-tile-value">${formatBytes(mhaBytes)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">8B GQA KV Cache (8 kv)</div><div class="stat-tile-value">${formatBytes(gqaBytes)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Memory Saved by GQA</div><div class="stat-tile-value">${formatBytes(mhaBytes - gqaBytes)}</div></div>
    `;
  }

  for (const el of [tempEl, kEl, pEl, seqEl, batchEl, bytesEl]) {
    el.addEventListener("input", render);
  }
  render();
}

function mountScalingLab(container) {
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>Compute log₁₀(FLOPs)</span><strong id="scFlopVal">1e22</strong></label>
        <input id="scFlop" type="range" min="19" max="26" step="0.2" value="22">
      </div>
      <div class="control-field">
        <label><span>LoRA rank r</span><strong id="loraRVal">16</strong></label>
        <input id="loraR" type="range" min="4" max="128" step="4" value="16">
      </div>
      <div class="control-field">
        <label><span>Layer width d</span><strong id="loraDVal">4096</strong></label>
        <input id="loraD" type="number" class="num-input" value="4096" min="256" max="16384" step="256">
      </div>
    </div>
    <div id="scStats" class="stat-strip"></div>
  `;

  const flopEl = container.querySelector("#scFlop");
  const rEl = container.querySelector("#loraR");
  const dEl = container.querySelector("#loraD");

  function render() {
    const exp = Number(flopEl.value);
    const flops = Math.pow(10, exp);
    const optParams = Math.sqrt(flops / 120);
    const optTokens = 20 * optParams;
    const rank = Number(rEl.value);
    const dim = Math.max(64, Number(dEl.value) || 4096);
    const fullParams = dim * dim;
    const loraParams = 2 * dim * rank;
    const pct = (loraParams / fullParams) * 100;

    container.querySelector("#scFlopVal").textContent = `1e${exp.toFixed(1)}`;
    container.querySelector("#loraRVal").textContent = String(rank);
    container.querySelector("#loraDVal").textContent = String(dim);

    container.querySelector("#scStats").innerHTML = `
      <div class="stat-tile"><div class="stat-tile-label">Chinchilla Params (N)</div><div class="stat-tile-value">${formatNumber(optParams)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Optimal Tokens (D≈20N)</div><div class="stat-tile-value">${formatNumber(optTokens)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">LoRA Matrix Params</div><div class="stat-tile-value">${formatNumber(loraParams)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">% of Full d×d Matrix</div><div class="stat-tile-value">${pct.toFixed(2)}%</div></div>
    `;
  }

  for (const el of [flopEl, rEl, dEl]) {
    el.addEventListener("input", render);
  }
  render();
}

function mountRooflineLab(container) {
  const options = Object.entries(GPU_PRESETS)
    .map(([key, gpu]) => `<option value="${key}" ${key === "h100" ? "selected" : ""}>${escapeHtml(gpu.label)}</option>`)
    .join("");
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>GPU preset</span></label>
        <select id="rfGpu" class="select-input">${options}</select>
      </div>
      <div class="control-field">
        <label><span>Decode batch size</span><strong id="rfBatchVal">1</strong></label>
        <input id="rfBatch" type="range" min="1" max="512" step="1" value="1">
      </div>
      <div class="control-field">
        <label><span>Model size (B params)</span><strong id="rfModelVal">8B</strong></label>
        <input id="rfModel" type="range" min="1" max="70" step="1" value="8">
      </div>
    </div>
    <div id="rfStats" class="stat-strip"></div>
  `;

  const gpuEl = container.querySelector("#rfGpu");
  const batchEl = container.querySelector("#rfBatch");
  const modelEl = container.querySelector("#rfModel");

  function render() {
    const gpu = GPU_PRESETS[gpuEl.value];
    const batch = Number(batchEl.value);
    const modelB = Number(modelEl.value);
    container.querySelector("#rfBatchVal").textContent = String(batch);
    container.querySelector("#rfModelVal").textContent = `${modelB}B`;

    const ridge = (gpu.tflops * 1e12) / (gpu.bandwidthTbS * 1e12);
    const intensity = batch;
    const isMemoryBound = intensity < ridge;
    const bytesRead = modelB * 1e9 * 2;
    const stepMs = isMemoryBound
      ? (bytesRead / (gpu.bandwidthTbS * 1e12)) * 1000
      : ((2 * modelB * 1e9 * batch) / (gpu.tflops * 1e12)) * 1000;
    const tokPerSec = batch / (stepMs / 1000);

    container.querySelector("#rfStats").innerHTML = `
      <div class="stat-tile"><div class="stat-tile-label">GPU Ridge Point</div><div class="stat-tile-value">${ridge.toFixed(0)} FLOP/B</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Bottleneck</div><div class="stat-tile-value" style="color:${isMemoryBound ? "#e2b14a" : "#42c97a"}">${isMemoryBound ? "Memory-bound" : "Compute-bound"}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Theoretical Step</div><div class="stat-tile-value">${stepMs.toFixed(2)} ms</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Ceiling Throughput</div><div class="stat-tile-value">${tokPerSec.toFixed(0)} tok/s</div></div>
    `;
  }

  for (const el of [gpuEl, batchEl, modelEl]) {
    el.addEventListener("input", render);
  }
  render();
}

function mountVitLab(container) {
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>Image resolution</span><strong id="vitResVal">448×448</strong></label>
        <select id="vitRes" class="select-input">
          <option value="224">224×224</option>
          <option value="336">336×336</option>
          <option value="448" selected>448×448</option>
          <option value="1024">1024×1024</option>
        </select>
      </div>
      <div class="control-field">
        <label><span>Patch size (P)</span><strong id="vitPatchVal">14</strong></label>
        <select id="vitPatch" class="select-input">
          <option value="32">32×32</option>
          <option value="16">16×16</option>
          <option value="14" selected>14×14</option>
          <option value="8">8×8</option>
        </select>
      </div>
    </div>
    <div id="vitGrid" style="display:grid;grid-template-columns:repeat(8,36px);gap:3px;margin:10px 0"></div>
    <p id="vitInfo" style="font-family:var(--mono);font-size:12px;color:#8b98ad"></p>
    <div id="vitStats" class="stat-strip"></div>
  `;

  const resEl = container.querySelector("#vitRes");
  const patchEl = container.querySelector("#vitPatch");
  const gridEl = container.querySelector("#vitGrid");
  const infoEl = container.querySelector("#vitInfo");
  const statsEl = container.querySelector("#vitStats");

  function buildGrid() {
    const cells = [];
    for (let r = 0; r < 8; r += 1) {
      for (let c = 0; c < 8; c += 1) {
        const idx = r * 8 + c;
        const hue = 200 + (r + c) * 6;
        cells.push(`<button type="button" data-idx="${idx}" data-r="${r}" data-c="${c}" style="width:36px;height:36px;border:1px solid #273142;border-radius:4px;background:hsl(${hue},45%,${22 + ((r + c) % 3) * 8}%);color:#e6ecf5;font-family:var(--mono);font-size:10px;cursor:pointer">${idx}</button>`);
      }
    }
    gridEl.innerHTML = cells.join("");
  }

  function renderStats() {
    const res = Number(resEl.value);
    const patch = Number(patchEl.value);
    container.querySelector("#vitResVal").textContent = `${res}×${res}`;
    container.querySelector("#vitPatchVal").textContent = String(patch);
    const side = Math.floor(res / patch);
    const patches = side * side;
    const merged = Math.ceil(patches / 4);
    const patchDim = patch * patch * 3;
    statsEl.innerHTML = `
      <div class="stat-tile"><div class="stat-tile-label">Grid (H/P × W/P)</div><div class="stat-tile-value">${side}×${side}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Raw Visual Tokens (+CLS)</div><div class="stat-tile-value">${patches + 1}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">After 2×2 Token Merge</div><div class="stat-tile-value">${merged}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Flattened Patch Vector</div><div class="stat-tile-value">${patchDim}d</div></div>
    `;
  }

  gridEl.addEventListener("click", (event) => {
    const btn = event.target.closest("button[data-idx]");
    if (!btn) {
      return;
    }
    infoEl.textContent = `Selected patch token #${btn.dataset.idx} at grid (row=${btn.dataset.r}, col=${btn.dataset.c}) → projected linearly into d_model with 2D position embedding.`;
  });

  resEl.addEventListener("change", renderStats);
  patchEl.addEventListener("change", renderStats);
  buildGrid();
  renderStats();
  infoEl.textContent = "Click any patch above (8×8 preview) to inspect its token ID and position embedding coordinates.";
}

function mountDiffusionLab(container) {
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>Timestep t / T</span><strong id="diffTVal">0.00</strong></label>
        <input id="diffT" type="range" min="0" max="1" step="0.02" value="0.25">
      </div>
      <div class="control-field">
        <label><span>Schedule</span></label>
        <select id="diffSched" class="select-input">
          <option value="cosine" selected>Cosine (preserves structure)</option>
          <option value="linear">Linear (classic DDPM)</option>
          <option value="flow">Flow Matching (straight line)</option>
        </select>
      </div>
    </div>
    <div style="display:flex;gap:18px;flex-wrap:wrap;align-items:center">
      <canvas id="diffCanvas" width="192" height="192" style="border:1px solid #273142;border-radius:8px;background:#0c111a"></canvas>
      <div id="diffStats" class="stat-strip" style="flex:1;min-width:240px;margin-top:0"></div>
    </div>
  `;

  const tEl = container.querySelector("#diffT");
  const schedEl = container.querySelector("#diffSched");
  const canvas = container.querySelector("#diffCanvas");
  const statsEl = container.querySelector("#diffStats");
  const ctx = canvas.getContext("2d");

  const grid = 24;
  const seedNoise = [];
  for (let i = 0; i < grid * grid; i += 1) {
    const val = Math.sin(i * 12.9898) * 43758.5453;
    seedNoise.push((val - Math.floor(val)) * 2 - 1);
  }

  function alphaBar(t, schedule) {
    if (schedule === "linear") {
      return Math.max(0, 1 - t * 1.15);
    }
    if (schedule === "flow") {
      return Math.pow(1 - t, 2);
    }
    return Math.pow(Math.cos(((t + 0.008) / 1.008) * (Math.PI / 2)), 2);
  }

  function render() {
    const t = Number(tEl.value);
    const schedule = schedEl.value;
    container.querySelector("#diffTVal").textContent = t.toFixed(2);
    const ab = alphaBar(t, schedule);
    const signalWeight = schedule === "flow" ? 1 - t : Math.sqrt(ab);
    const noiseWeight = schedule === "flow" ? t : Math.sqrt(Math.max(0, 1 - ab));

    const cell = canvas.width / grid;
    for (let r = 0; r < grid; r += 1) {
      for (let c = 0; c < grid; c += 1) {
        const dx = c - grid / 2 + 0.5;
        const dy = r - grid / 2 + 0.5;
        const dist = Math.sqrt(dx * dx + dy * dy);
        const clean = dist < 7.2 && dist > 3.6 ? 1 : dist <= 3.6 ? -0.4 : -0.9;
        const noisy = signalWeight * clean + noiseWeight * seedNoise[r * grid + c];
        const shade = Math.max(0, Math.min(255, Math.round((noisy * 0.5 + 0.5) * 255)));
        ctx.fillStyle = `rgb(${Math.round(shade * 0.72)},${Math.round(shade * 0.85)},${shade})`;
        ctx.fillRect(c * cell, r * cell, cell, cell);
      }
    }

    statsEl.innerHTML = `
      <div class="stat-tile"><div class="stat-tile-label">Signal coeff</div><div class="stat-tile-value">${signalWeight.toFixed(2)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Noise coeff</div><div class="stat-tile-value">${noiseWeight.toFixed(2)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Signal-to-Noise</div><div class="stat-tile-value">${(signalWeight / Math.max(0.01, noiseWeight)).toFixed(2)}</div></div>
    `;
  }

  tEl.addEventListener("input", render);
  schedEl.addEventListener("change", render);
  render();
}

function mountMoeLab(container) {
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>Routed experts (E)</span><strong id="moeEVal">256</strong></label>
        <input id="moeE" type="range" min="4" max="256" step="4" value="256">
      </div>
      <div class="control-field">
        <label><span>Active per token (Top-K)</span><strong id="moeKVal">8</strong></label>
        <input id="moeK" type="range" min="1" max="16" step="1" value="8">
      </div>
      <div class="control-field">
        <label><span>Shared experts</span><strong id="moeSVal">1</strong></label>
        <input id="moeS" type="range" min="0" max="4" step="1" value="1">
      </div>
      <div class="control-field">
        <label><span>Expert size (M params)</span><strong id="moeSizeVal">42M</strong></label>
        <input id="moeSize" type="range" min="10" max="500" step="10" value="42">
      </div>
    </div>
    <div id="moeStats" class="stat-strip"></div>
  `;

  const eEl = container.querySelector("#moeE");
  const kEl = container.querySelector("#moeK");
  const sEl = container.querySelector("#moeS");
  const szEl = container.querySelector("#moeSize");

  function render() {
    const routed = Number(eEl.value);
    const activeK = Math.min(routed, Number(kEl.value));
    const shared = Number(sEl.value);
    const expertM = Number(szEl.value);
    const perLayerTotal = (routed + shared) * expertM * 1e6;
    const perLayerActive = (activeK + shared) * expertM * 1e6;
    const total61 = perLayerTotal * 61;
    const active61 = perLayerActive * 61;
    const ratio = (active61 / total61) * 100;

    container.querySelector("#moeEVal").textContent = String(routed);
    container.querySelector("#moeKVal").textContent = String(activeK);
    container.querySelector("#moeSVal").textContent = String(shared);
    container.querySelector("#moeSizeVal").textContent = `${expertM}M`;

    container.querySelector("#moeStats").innerHTML = `
      <div class="stat-tile"><div class="stat-tile-label">Total MoE Params (61L)</div><div class="stat-tile-value">${formatNumber(total61)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Active Params / Token</div><div class="stat-tile-value">${formatNumber(active61)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Active FLOP Ratio</div><div class="stat-tile-value">${ratio.toFixed(1)}%</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Resident FP8 VRAM</div><div class="stat-tile-value">${formatBytes(total61)}</div></div>
    `;
  }

  for (const el of [eEl, kEl, sEl, szEl]) {
    el.addEventListener("input", render);
  }
  render();
}

function mountContextLab(container) {
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>Context length (T)</span><strong id="ctxTVal">65,536</strong></label>
        <input id="ctxT" type="range" min="4096" max="1048576" step="4096" value="65536">
      </div>
      <div class="control-field">
        <label><span>Sliding window (W)</span><strong id="ctxWVal">4,096</strong></label>
        <input id="ctxW" type="range" min="1024" max="32768" step="1024" value="4096">
      </div>
    </div>
    <div id="ctxStats" class="stat-strip"></div>
  `;

  const tEl = container.querySelector("#ctxT");
  const wEl = container.querySelector("#ctxW");

  function render() {
    const seq = Number(tEl.value);
    const win = Number(wEl.value);
    container.querySelector("#ctxTVal").textContent = seq.toLocaleString();
    container.querySelector("#ctxWVal").textContent = win.toLocaleString();

    const fullPairs = seq * seq;
    const swaPairs = seq * Math.min(seq, win);
    const fullKvBytes = 2 * 32 * 8 * 128 * seq * 2;
    const swaKvBytes = 2 * 32 * 8 * 128 * Math.min(seq, win) * 2;
    const ssmStateBytes = 32 * 4096 * 16 * 2;

    container.querySelector("#ctxStats").innerHTML = `
      <div class="stat-tile"><div class="stat-tile-label">Full Attn Pairs (T²)</div><div class="stat-tile-value">${formatNumber(fullPairs)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">SWA Pairs (T·W)</div><div class="stat-tile-value">${formatNumber(swaPairs)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">Full 8B KV (BF16)</div><div class="stat-tile-value">${formatBytes(fullKvBytes)}</div></div>
      <div class="stat-tile"><div class="stat-tile-label">SWA KV / SSM State</div><div class="stat-tile-value">${formatBytes(swaKvBytes)} / ${formatBytes(ssmStateBytes)}</div></div>
    `;
  }

  tEl.addEventListener("input", render);
  wEl.addEventListener("input", render);
  render();
}

function mountRagLab(container) {
  const denseRank = ["auth-flow.md", "oauth-spec.pdf", "k8s-secrets.md", "err-4012.log", "jwt-faq.md"];
  const bm25Rank = ["err-4012.log", "api-codes.md", "jwt-faq.md", "auth-flow.md", "tls-setup.md"];

  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>RRF constant (k)</span><strong id="rrfKVal">60</strong></label>
        <input id="rrfK" type="range" min="1" max="120" step="1" value="60">
      </div>
      <div class="control-field">
        <label><span>Dense rank list</span></label>
        <div style="font-family:var(--mono);font-size:11.5px;color:#8b98ad">${denseRank.map((d, i) => `${i + 1}.${d}`).join("  ")}</div>
      </div>
      <div class="control-field">
        <label><span>BM25 keyword list</span></label>
        <div style="font-family:var(--mono);font-size:11.5px;color:#8b98ad">${bm25Rank.map((d, i) => `${i + 1}.${d}`).join("  ")}</div>
      </div>
    </div>
    <div id="rrfResults" class="dist-list"></div>
  `;

  const kEl = container.querySelector("#rrfK");
  const outEl = container.querySelector("#rrfResults");

  function render() {
    const k = Number(kEl.value);
    container.querySelector("#rrfKVal").textContent = String(k);
    const scores = new Map();
    denseRank.forEach((doc, idx) => scores.set(doc, (scores.get(doc) ?? 0) + 1 / (k + idx + 1)));
    bm25Rank.forEach((doc, idx) => scores.set(doc, (scores.get(doc) ?? 0) + 1 / (k + idx + 1)));
    const sorted = [...scores.entries()].sort((a, b) => b[1] - a[1]);
    const topScore = sorted[0][1];
    outEl.innerHTML = sorted
      .map(([doc, score]) => {
        const width = ((score / topScore) * 100).toFixed(1);
        return `
          <div class="dist-row">
            <span style="overflow:hidden;text-overflow:ellipsis">${escapeHtml(doc)}</span>
            <div class="dist-bar-bg"><div class="dist-bar-fill" style="width:${width}%"></div></div>
            <span>${score.toFixed(4)}</span>
          </div>
        `;
      })
      .join("");
  }

  kEl.addEventListener("input", render);
  render();
}

function mountQuantLab(container) {
  container.innerHTML = `
    <div class="lab-grid">
      <div class="control-field">
        <label><span>Model size (B params)</span><strong id="qModelVal">70B</strong></label>
        <select id="qModel" class="select-input">
          <option value="8">Llama-3.1 8B</option>
          <option value="32">32B Class</option>
          <option value="70" selected>Llama-3.1 70B</option>
          <option value="405">Llama-3.1 405B</option>
        </select>
      </div>
      <div class="control-field">
        <label><span>Group size (for INT4)</span><strong id="qGroupVal">128</strong></label>
        <select id="qGroup" class="select-input">
          <option value="32">g32 (+0.50 bits/param)</option>
          <option value="64">g64 (+0.25 bits/param)</option>
          <option value="128" selected>g128 (+0.125 bits/param)</option>
        </select>
      </div>
    </div>
    <div id="qTableWrap" class="heatmap-wrap"></div>
  `;

  const modelEl = container.querySelector("#qModel");
  const groupEl = container.querySelector("#qGroup");
  const wrapEl = container.querySelector("#qTableWrap");

  function render() {
    const modelB = Number(modelEl.value);
    const groupSize = Number(groupEl.value);
    const overheadBits = 16 / groupSize;
    container.querySelector("#qModelVal").textContent = `${modelB}B`;
    container.querySelector("#qGroupVal").textContent = String(groupSize);

    const schemes = [
      { name: "FP32", bits: 32, note: "Master optimizer weights" },
      { name: "BF16 / FP16", bits: 16, note: "Standard training & serving" },
      { name: "FP8 (E4M3)", bits: 8, note: "H100/B200 2× Tensor Core speed" },
      { name: "INT8 (W8A8)", bits: 8, note: "Needs SmoothQuant for outliers" },
      { name: `INT4 (g${groupSize})`, bits: 4 + overheadBits, note: "AWQ / GPTQ local & edge winner" }
    ];

    const rows = schemes
      .map((s) => {
        const bytes = modelB * 1e9 * (s.bits / 8);
        const h100s = Math.max(1, Math.ceil((bytes / 1024 ** 3) / 72));
        return `
          <tr>
            <td style="text-align:left"><strong>${escapeHtml(s.name)}</strong></td>
            <td>${s.bits.toFixed(2)} b</td>
            <td>${formatBytes(bytes)}</td>
            <td>${h100s}× 80GB</td>
            <td style="text-align:left;color:#8b98ad">${escapeHtml(s.note)}</td>
          </tr>
        `;
      })
      .join("");

    wrapEl.innerHTML = `
      <table class="heatmap">
        <thead><tr><th style="text-align:left">Format</th><th>Eff. Bits</th><th>Weight VRAM</th><th>Min GPUs</th><th style="text-align:left">Trade-off</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  modelEl.addEventListener("change", render);
  groupEl.addEventListener("change", render);
  render();
}
