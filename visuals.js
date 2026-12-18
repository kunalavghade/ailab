const PIPELINE_NODES = [
  { id: "prompt", label: "Text", sub: "raw prompt", x: 16, y: 66, w: 76, h: 52, moduleId: "tokenization", shape: "str", detail: "UTF-8 input text before tokenization." },
  { id: "bpe", label: "BPE", sub: "token IDs", x: 108, y: 66, w: 76, h: 52, moduleId: "tokenization", shape: "[B, T]", detail: "Byte-level BPE maps chunks to integer IDs from a 128k–152k vocabulary." },
  { id: "embed", label: "Embed", sub: "W_emb lookup", x: 200, y: 66, w: 86, h: 52, moduleId: "transformer", shape: "[B, T, d]", detail: "Turns each token ID into a dense vector entering the residual stream." },
  { id: "norm1", label: "RMSNorm", sub: "pre-norm", x: 302, y: 66, w: 86, h: 52, moduleId: "transformer", shape: "[B, T, d]", detail: "Stabilizes activation magnitudes before attention without mean-centering." },
  { id: "attn", label: "GQA + RoPE", sub: "KV cache", x: 404, y: 66, w: 102, h: 52, moduleId: "attention", shape: "[B, H, T, d_k]", detail: "Rotates Q/K with RoPE, masks future tokens, mixes values across context." },
  { id: "norm2", label: "RMSNorm", sub: "pre-mlp", x: 522, y: 66, w: 86, h: 52, moduleId: "transformer", shape: "[B, T, d]", detail: "Normalizes residual stream again before the feed-forward block." },
  { id: "mlp", label: "SwiGLU MLP", sub: "gate/up/down", x: 624, y: 66, w: 102, h: 52, moduleId: "transformer", shape: "[B, T, d_ff] → [B, T, d]", detail: "Per-token nonlinear compute; ~2/3 of parameters in dense LLMs." },
  { id: "lmhead", label: "LM Head", sub: "logits", x: 742, y: 66, w: 86, h: 52, moduleId: "decoding", shape: "[B, T, V]", detail: "Projects final hidden state to one score per vocabulary token." },
  { id: "sample", label: "Sampler", sub: "T / top-p", x: 844, y: 66, w: 86, h: 52, moduleId: "decoding", shape: "[B, 1]", detail: "Applies temperature, Top-K/Top-P filtering and appends the chosen token." }
];

function mountArchitectureStudio(container, onOpenModule) {
  let activeStep = 0;
  let playTimerId = null;

  container.innerHTML = `
    <header class="module-header">
      <p class="eyebrow">ARCHITECTURE STUDIO</p>
      <h2>Interactive Modern AI Blueprint</h2>
      <p class="module-lead">Click any stage to jump straight to its live lab, step a token through a real Llama-3.1-8B forward pass, or drag-rotate the 3D multi-head attention tensor below.</p>
      <div class="tag-row">
        <span class="tag">Llama 3.1</span>
        <span class="tag">DeepSeek-V3 MLA/MoE</span>
        <span class="tag">Qwen3-8B</span>
        <span class="tag">ViT &amp; VLMs</span>
        <span class="tag">DiT / Flow</span>
      </div>
    </header>

    <section id="archExplainerMount"></section>

    <section class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px">
        <h3 style="margin:0">End-to-End Decoder LLM Dataflow</h3>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <button id="flowPrevBtn" class="btn" type="button">← Prev</button>
          <button id="flowPlayBtn" class="btn btn-primary" type="button">Play Flow</button>
          <button id="flowNextBtn" class="btn" type="button">Next →</button>
        </div>
      </div>
      <div class="svg-wrap">
        <svg id="pipelineSvg" viewBox="0 0 946 176" class="pipeline-svg" role="img" aria-label="Decoder LLM pipeline"></svg>
      </div>
      <div id="pipelineDetail" class="formula-box" style="margin-top:12px"></div>
    </section>

    <section class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px">
        <div>
          <h3 style="margin:0">3D Multi-Head Attention Tensor Stack</h3>
          <p style="margin:4px 0 0;font-size:12.5px;color:#8b98ad">Drag to rotate in 3D. Each vertical plane is one attention head [T × T] computing parallel relationships over the same sequence.</p>
        </div>
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
          <label class="checkbox-row"><input id="cubeCausalToggle" type="checkbox" checked><span>Causal mask</span></label>
          <button id="cubeResetBtn" class="btn" type="button">Reset View</button>
        </div>
      </div>
      <canvas id="tensor3dCanvas" width="880" height="320" class="canvas-3d"></canvas>
    </section>

    <section class="card">
      <h3>3D RoPE Vector Rotation Helix</h3>
      <p>Drag to orbit. Watch a single 2D Q/K pair rotate by angle θ·m as token position m advances — attention dot products depend only on the angle difference (m − n).</p>
      <canvas id="rope3dCanvas" width="880" height="250" class="canvas-3d"></canvas>
    </section>
  `;

  const svgEl = container.querySelector("#pipelineSvg");
  const detailEl = container.querySelector("#pipelineDetail");
  const playBtn = container.querySelector("#flowPlayBtn");

  function renderPipeline() {
    const arrows = PIPELINE_NODES.slice(0, -1)
      .map((node, idx) => {
        const next = PIPELINE_NODES[idx + 1];
        const y = node.y + node.h / 2;
        return `<line x1="${node.x + node.w}" y1="${y}" x2="${next.x}" y2="${y}" stroke="#445570" stroke-width="2" />
                <polygon points="${next.x - 6},${y - 4} ${next.x},${y} ${next.x - 6},${y + 4}" fill="#7aa2ff" />`;
      })
      .join("");

    const loopPath = `<path d="M 887 118 L 887 152 L 146 152 L 146 122" fill="none" stroke="#b38cff" stroke-width="1.6" stroke-dasharray="5 4" />
                      <polygon points="142,126 146,118 150,126" fill="#b38cff" />
                      <text x="516" y="146" text-anchor="middle" fill="#b38cff" font-size="11" font-family="monospace">autoregressive loop: append token → repeat (using KV cache)</text>`;

    const layerBox = `<rect x="292" y="34" width="444" height="96" rx="10" fill="rgba(122,162,255,0.05)" stroke="rgba(122,162,255,0.35)" stroke-dasharray="4 4" />
                      <text x="514" y="25" text-anchor="middle" fill="#8b98ad" font-size="11" font-family="monospace">Repeated N layers (e.g. Llama-3.1-8B: N=32, 405B: N=126)</text>`;

    const nodes = PIPELINE_NODES.map((node, idx) => {
      const isActive = idx === activeStep;
      const stroke = isActive ? "#7aa2ff" : "#303d52";
      const fill = isActive ? "#1c2840" : "#141b27";
      const sw = isActive ? 2.4 : 1.2;
      return `
        <g data-node-idx="${idx}" style="cursor:pointer">
          <rect x="${node.x}" y="${node.y}" width="${node.w}" height="${node.h}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />
          <text x="${node.x + node.w / 2}" y="${node.y + 22}" text-anchor="middle" fill="#e6ecf5" font-size="12" font-weight="600" font-family="sans-serif">${escapeHtml(node.label)}</text>
          <text x="${node.x + node.w / 2}" y="${node.y + 39}" text-anchor="middle" fill="#8b98ad" font-size="10" font-family="monospace">${escapeHtml(node.sub)}</text>
        </g>
      `;
    }).join("");

    svgEl.innerHTML = layerBox + arrows + loopPath + nodes;
    const node = PIPELINE_NODES[activeStep];
    detailEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
        <div>
          <strong>Step ${activeStep + 1}/${PIPELINE_NODES.length}: ${escapeHtml(node.label)}</strong>
          <span style="color:#7aa2ff;margin-left:10px">${escapeHtml(node.shape)}</span>
          <div style="color:#b6c3d6;margin-top:4px;font-family:var(--sans);font-size:13px">${escapeHtml(node.detail)}</div>
        </div>
        <button class="btn btn-primary" type="button" id="openNodeLabBtn">Open Lab →</button>
      </div>
    `;
    detailEl.querySelector("#openNodeLabBtn").addEventListener("click", () => onOpenModule(node.moduleId));
  }

  function stopAutoPlay() {
    if (playTimerId !== null) {
      window.clearInterval(playTimerId);
      playTimerId = null;
      playBtn.textContent = "Play Flow";
    }
  }

  svgEl.addEventListener("click", (event) => {
    const group = event.target.closest("[data-node-idx]");
    if (!group) {
      return;
    }
    stopAutoPlay();
    activeStep = Number(group.dataset.nodeIdx);
    renderPipeline();
  });

  container.querySelector("#flowPrevBtn").addEventListener("click", () => {
    stopAutoPlay();
    activeStep = (activeStep - 1 + PIPELINE_NODES.length) % PIPELINE_NODES.length;
    renderPipeline();
  });

  container.querySelector("#flowNextBtn").addEventListener("click", () => {
    stopAutoPlay();
    activeStep = (activeStep + 1) % PIPELINE_NODES.length;
    renderPipeline();
  });

  playBtn.addEventListener("click", () => {
    if (playTimerId !== null) {
      stopAutoPlay();
      return;
    }
    playBtn.textContent = "Pause";
    playTimerId = window.setInterval(() => {
      if (!document.body.contains(svgEl)) {
        stopAutoPlay();
        return;
      }
      activeStep = (activeStep + 1) % PIPELINE_NODES.length;
      renderPipeline();
    }, 1300);
  });

  renderPipeline();
  mountExplainerPlayer(container.querySelector("#archExplainerMount"), "architecture");
  mountTensor3dCanvas(
    container.querySelector("#tensor3dCanvas"),
    container.querySelector("#cubeCausalToggle"),
    container.querySelector("#cubeResetBtn")
  );
  mountRope3dCanvas(container.querySelector("#rope3dCanvas"));
}

function projectPoint3d(point, yaw, pitch, centerX, centerY, fov) {
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);

  const rx = point.x * cosY - point.z * sinY;
  const rz1 = point.x * sinY + point.z * cosY;
  const ry = point.y * cosP - rz1 * sinP;
  const rz = point.y * sinP + rz1 * cosP;

  const scale = fov / Math.max(120, fov + rz + 260);
  return { x: centerX + rx * scale, y: centerY + ry * scale, depth: rz };
}

function attachDragOrbit(canvas, onChange, initialAngles) {
  let yaw = initialAngles.yaw;
  let pitch = initialAngles.pitch;
  let dragging = false;
  let lastX = 0;
  let lastY = 0;

  canvas.addEventListener("pointerdown", (event) => {
    dragging = true;
    lastX = event.clientX;
    lastY = event.clientY;
    canvas.setPointerCapture(event.pointerId);
  });

  canvas.addEventListener("pointermove", (event) => {
    if (!dragging) {
      return;
    }
    yaw += (event.clientX - lastX) * 0.008;
    pitch = Math.max(-1.15, Math.min(1.15, pitch + (event.clientY - lastY) * 0.008));
    lastX = event.clientX;
    lastY = event.clientY;
    onChange(yaw, pitch);
  });

  const endDrag = () => {
    dragging = false;
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  return {
    reset: () => {
      yaw = initialAngles.yaw;
      pitch = initialAngles.pitch;
      onChange(yaw, pitch);
    }
  };
}

function mountTensor3dCanvas(canvas, causalCheckbox, resetButton) {
  const ctx = canvas.getContext("2d");
  const heads = 4;
  const seq = 6;
  const cellSize = 26;
  const headSpacing = 68;
  const headHues = [215, 258, 165, 38];

  let currentYaw = -0.62;
  let currentPitch = 0.42;

  function draw(yaw, pitch) {
    currentYaw = yaw;
    currentPitch = pitch;
    const isCausal = causalCheckbox.checked;
    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#0a0f17";
    ctx.fillRect(0, 0, width, height);

    const cx = width / 2;
    const cy = height / 2 + 8;
    const halfGrid = (seq * cellSize) / 2;
    const halfDepth = ((heads - 1) * headSpacing) / 2;

    const faces = [];
    for (let h = 0; h < heads; h += 1) {
      const z = h * headSpacing - halfDepth;
      for (let r = 0; r < seq; r += 1) {
        for (let c = 0; c < seq; c += 1) {
          const masked = isCausal && c > r;
          const strength = masked
            ? 0
            : Math.exp(-Math.abs(r - c) * 0.45 - (h * 0.12));
          const x0 = c * cellSize - halfGrid;
          const y0 = r * cellSize - halfGrid;
          const p0 = projectPoint3d({ x: x0, y: y0, z }, yaw, pitch, cx, cy, 520);
          const p1 = projectPoint3d({ x: x0 + cellSize - 2, y: y0, z }, yaw, pitch, cx, cy, 520);
          const p2 = projectPoint3d({ x: x0 + cellSize - 2, y: y0 + cellSize - 2, z }, yaw, pitch, cx, cy, 520);
          const p3 = projectPoint3d({ x: x0, y: y0 + cellSize - 2, z }, yaw, pitch, cx, cy, 520);
          const avgDepth = (p0.depth + p1.depth + p2.depth + p3.depth) / 4;
          faces.push({ points: [p0, p1, p2, p3], depth: avgDepth, hue: headHues[h], strength, masked });
        }
      }
    }

    faces.sort((a, b) => b.depth - a.depth);
    for (const face of faces) {
      ctx.beginPath();
      ctx.moveTo(face.points[0].x, face.points[0].y);
      ctx.lineTo(face.points[1].x, face.points[1].y);
      ctx.lineTo(face.points[2].x, face.points[2].y);
      ctx.lineTo(face.points[3].x, face.points[3].y);
      ctx.closePath();
      if (face.masked) {
        ctx.fillStyle = "rgba(18, 24, 34, 0.35)";
        ctx.strokeStyle = "rgba(56, 68, 88, 0.35)";
      } else {
        const alpha = 0.22 + face.strength * 0.68;
        ctx.fillStyle = `hsla(${face.hue}, 78%, 62%, ${alpha.toFixed(2)})`;
        ctx.strokeStyle = `hsla(${face.hue}, 80%, 76%, 0.45)`;
      }
      ctx.fill();
      ctx.stroke();
    }

    ctx.fillStyle = "#8b98ad";
    ctx.font = "11px monospace";
    ctx.fillText(`Tensor shape: [H=${heads}, T=${seq}, T=${seq}] · ${isCausal ? "Causal triangle active (future masked)" : "Full bidirectional (ViT / Encoder)"}`, 16, 22);
    ctx.fillText("Heads: H0 Syntax · H1 Coref · H2 Local · H3 Global", 16, height - 14);
  }

  const orbit = attachDragOrbit(canvas, draw, { yaw: currentYaw, pitch: currentPitch });
  causalCheckbox.addEventListener("change", () => draw(currentYaw, currentPitch));
  resetButton.addEventListener("click", () => orbit.reset());
  draw(currentYaw, currentPitch);
}

function mountRope3dCanvas(canvas) {
  const ctx = canvas.getContext("2d");

  function draw(yaw, pitch) {
    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#0a0f17";
    ctx.fillRect(0, 0, width, height);

    const cx = width / 2;
    const cy = height / 2 + 4;
    const steps = 36;
    const radius = 64;
    const span = 440;

    const axisStart = projectPoint3d({ x: -span / 2, y: 0, z: 0 }, yaw, pitch, cx, cy, 520);
    const axisEnd = projectPoint3d({ x: span / 2, y: 0, z: 0 }, yaw, pitch, cx, cy, 520);
    ctx.strokeStyle = "#303d52";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(axisStart.x, axisStart.y);
    ctx.lineTo(axisEnd.x, axisEnd.y);
    ctx.stroke();

    const helixPts = [];
    for (let i = 0; i < steps; i += 1) {
      const t = i / (steps - 1);
      const x = t * span - span / 2;
      const angle = i * 0.36;
      const tip = projectPoint3d({ x, y: Math.sin(angle) * radius, z: Math.cos(angle) * radius }, yaw, pitch, cx, cy, 520);
      const base = projectPoint3d({ x, y: 0, z: 0 }, yaw, pitch, cx, cy, 520);
      helixPts.push({ tip, base, i });
    }

    ctx.strokeStyle = "rgba(122, 162, 255, 0.7)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    helixPts.forEach((pt, idx) => {
      if (idx === 0) {
        ctx.moveTo(pt.tip.x, pt.tip.y);
      } else {
        ctx.lineTo(pt.tip.x, pt.tip.y);
      }
    });
    ctx.stroke();

    for (const pt of helixPts) {
      ctx.strokeStyle = "rgba(179, 140, 255, 0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pt.base.x, pt.base.y);
      ctx.lineTo(pt.tip.x, pt.tip.y);
      ctx.stroke();

      ctx.fillStyle = pt.i % 6 === 0 ? "#42c97a" : "#7aa2ff";
      ctx.beginPath();
      ctx.arc(pt.tip.x, pt.tip.y, pt.i % 6 === 0 ? 4 : 2.6, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = "#8b98ad";
    ctx.font = "11px monospace";
    ctx.fillText("Position m advances left → right; each token vector rotates in its 2D plane by m·θᵢ", 16, 20);
  }

  attachDragOrbit(canvas, draw, { yaw: -0.25, pitch: 0.32 });
  draw(-0.25, 0.32);
}

const REAL_MODEL_SPECS = [
  {
    name: "Llama 3.1 8B",
    family: "Dense · GQA",
    paramsB: 8.03,
    layers: 32,
    dModel: 4096,
    heads: 32,
    kvHeads: 8,
    dHead: 128,
    dFf: 14336,
    vocab: 128256,
    ropeTheta: "500,000",
    kvMode: "gqa",
    notes: "Standard edge/single-GPU LLM reference."
  },
  {
    name: "Qwen3 8B",
    family: "Dense · GQA",
    paramsB: 8.19,
    layers: 36,
    dModel: 4096,
    heads: 32,
    kvHeads: 8,
    dHead: 128,
    dFf: 12288,
    vocab: 151936,
    ropeTheta: "1,000,000",
    kvMode: "gqa",
    notes: "Deeper 36-layer design with larger multilingual vocab."
  },
  {
    name: "Llama 3.1 70B",
    family: "Dense · GQA",
    paramsB: 70.6,
    layers: 80,
    dModel: 8192,
    heads: 64,
    kvHeads: 8,
    dHead: 128,
    dFf: 28672,
    vocab: 128256,
    ropeTheta: "500,000",
    kvMode: "gqa",
    notes: "8:1 GQA keeps KV cache identical per layer-width to 8B."
  },
  {
    name: "Llama 3.1 405B",
    family: "Dense · GQA",
    paramsB: 405.0,
    layers: 126,
    dModel: 16384,
    heads: 128,
    kvHeads: 16,
    dHead: 128,
    dFf: 53248,
    vocab: 128256,
    ropeTheta: "500,000",
    kvMode: "gqa",
    notes: "Frontier dense model; requires multi-GPU TP/PP serving."
  },
  {
    name: "DeepSeek-V3 671B",
    family: "MoE (37B active) · MLA",
    paramsB: 671.0,
    layers: 61,
    dModel: 7168,
    heads: 128,
    kvLoraRank: 512,
    ropeHeadDim: 64,
    vocab: 129280,
    ropeTheta: "10,000 (+YaRN)",
    kvMode: "mla",
    notes: "256 routed experts (8 active) + 1 shared; MLA compresses KV cache."
  },
  {
    name: "CLIP ViT-L/14",
    family: "Vision Encoder",
    paramsB: 0.304,
    layers: 24,
    dModel: 1024,
    heads: 16,
    kvHeads: 16,
    dHead: 64,
    dFf: 4096,
    vocab: 0,
    ropeTheta: "Learned 2D pos",
    kvMode: "none",
    notes: "Workhorse vision tower powering VLMs and diffusion conditioning."
  },
  {
    name: "FLUX.1 12B DiT",
    family: "Flow Matching DiT",
    paramsB: 12.0,
    layers: 57,
    dModel: 3072,
    heads: 24,
    kvHeads: 24,
    dHead: 128,
    dFf: 12288,
    vocab: 0,
    ropeTheta: "3D RoPE",
    kvMode: "none",
    notes: "19 double-stream + 38 single-stream Transformer blocks."
  }
];

function computeModelKvBytes(model, seqLen, batch, elemBytes) {
  if (model.kvMode === "none") {
    return 0;
  }
  if (model.kvMode === "mla") {
    return model.layers * (model.kvLoraRank + model.ropeHeadDim) * seqLen * batch * elemBytes;
  }
  return 2 * model.layers * model.kvHeads * model.dHead * seqLen * batch * elemBytes;
}

function mountModelSpecsView(container) {
  container.innerHTML = `
    <header class="module-header">
      <p class="eyebrow">INDUSTRIAL REFERENCE</p>
      <h2>Real Model Architecture Specs</h2>
      <p class="module-lead">Verified production config parameters from Llama 3.1, Qwen3, DeepSeek-V3, CLIP ViT-L/14, and FLUX.1. Adjust serving assumptions to see live VRAM and H100 counts.</p>
    </header>

    <section class="card">
      <div class="lab-grid">
        <div class="control-field">
          <label><span>Context length</span><strong id="specSeqVal">32768</strong></label>
          <input id="specSeq" type="range" min="2048" max="131072" step="2048" value="32768">
        </div>
        <div class="control-field">
          <label><span>Batch size</span><strong id="specBatchVal">8</strong></label>
          <input id="specBatch" type="range" min="1" max="64" step="1" value="8">
        </div>
        <div class="control-field">
          <label><span>Weights &amp; KV precision</span></label>
          <select id="specBytes" class="select-input">
            <option value="2" selected>BF16 (2 bytes/param)</option>
            <option value="1">FP8 (1 byte/param)</option>
            <option value="0.5">INT4 weights (0.5B) / FP8 KV</option>
          </select>
        </div>
      </div>
      <div class="heatmap-wrap" id="specsTableWrap"></div>
    </section>
  `;

  const seqEl = container.querySelector("#specSeq");
  const batchEl = container.querySelector("#specBatch");
  const bytesEl = container.querySelector("#specBytes");
  const wrapEl = container.querySelector("#specsTableWrap");

  function render() {
    const seq = Number(seqEl.value);
    const batch = Number(batchEl.value);
    const weightBytes = Number(bytesEl.value);
    const kvBytesPerElem = weightBytes < 1 ? 1 : weightBytes;
    container.querySelector("#specSeqVal").textContent = String(seq);
    container.querySelector("#specBatchVal").textContent = String(batch);

    const rows = REAL_MODEL_SPECS.map((model) => {
      const wBytes = model.paramsB * 1e9 * weightBytes;
      const kvBytes = computeModelKvBytes(model, seq, batch, kvBytesPerElem);
      const totalBytes = wBytes + kvBytes;
      const h100s = Math.max(1, Math.ceil((totalBytes / 1024 ** 3) / 72));
      const attnSpec = model.kvMode === "mla"
        ? `MLA (${model.kvLoraRank}+${model.ropeHeadDim})`
        : `${model.heads}Q / ${model.kvHeads}KV`;
      return `
        <tr>
          <td style="text-align:left"><strong>${escapeHtml(model.name)}</strong><br><span style="color:#8b98ad;font-size:11px">${escapeHtml(model.family)}</span></td>
          <td>${model.layers}L · d=${model.dModel}</td>
          <td>${escapeHtml(attnSpec)}</td>
          <td>${formatBytes(wBytes)}</td>
          <td>${kvBytes === 0 ? "—" : formatBytes(kvBytes)}</td>
          <td><strong>${formatBytes(totalBytes)}</strong></td>
          <td>${h100s}× H100</td>
        </tr>
      `;
    }).join("");

    wrapEl.innerHTML = `
      <table class="heatmap">
        <thead>
          <tr>
            <th style="text-align:left">Model</th>
            <th>Depth / Width</th>
            <th>Attention</th>
            <th>Weights</th>
            <th>KV Cache</th>
            <th>Total VRAM</th>
            <th>Est. GPUs</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
      <p style="margin:10px 0 0;font-size:12px;color:#8b98ad">GPU estimate assumes ~72 GB usable VRAM per 80GB H100 after CUDA runtime &amp; activation headroom.</p>
    `;
  }

  for (const el of [seqEl, batchEl, bytesEl]) {
    el.addEventListener("input", render);
  }
  render();
}
