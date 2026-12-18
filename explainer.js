const EXPLAINER_SCRIPTS = {
  architecture: [
    {
      title: "1. Text becomes numbers",
      caption: "An LLM never reads letters. It splits your prompt into token IDs — compact integer chunks from a fixed dictionary.",
      speech: "First, the model never reads letters directly. It breaks your prompt into token IDs, which are integer chunks from a dictionary of around one hundred and thirty thousand pieces.",
      visual: "arch_tokens"
    },
    {
      title: "2. The residual highway",
      caption: "Each token ID looks up a rich vector and rides a straight highway through 32 to 126 Transformer layers.",
      speech: "Each token ID looks up a vector of numbers. That vector rides a clean highway called the residual stream, passing through dozens of Transformer layers.",
      visual: "arch_highway"
    },
    {
      title: "3. Two moves per layer",
      caption: "Attention mixes information across words. The SwiGLU MLP thinks about each word individually — then adds the update back.",
      speech: "Inside every layer, two things happen. Attention lets words talk to each other across the sentence. Then the feed forward MLP processes each word deeply and adds the result back onto the highway.",
      visual: "arch_layer"
    },
    {
      title: "4. Scores over the whole dictionary",
      caption: "At the end, the LM Head turns the final vector into one score per vocabulary token, and the sampler picks the winner.",
      speech: "At the end, the language model head turns the final vector into one probability score for every token in the dictionary. The sampler picks the next token.",
      visual: "arch_logits"
    },
    {
      title: "5. The loop with KV Cache",
      caption: "That new token gets appended and fed right back in. Saved Keys and Values skip redoing all the old words.",
      speech: "Finally, that new token loops right back in to predict the next one. Thanks to the K V cache, the model saves earlier work instead of rereading the entire prompt every step.",
      visual: "arch_loop"
    }
  ],
  attention: [
    {
      title: "1. Every word plays three roles",
      caption: "Query = what I need. Key = what I offer. Value = the message I send if selected.",
      speech: "Think of self attention like a search engine inside a sentence. Every word builds a Query saying what it needs, a Key saying what it offers, and a Value carrying its actual information.",
      visual: "attn_qkv"
    },
    {
      title: "2. Match Queries against Keys",
      caption: "Dot products score compatibility. Dividing by √dₖ keeps scores calm so gradients don't collapse.",
      speech: "Each Query checks its dot product against every Key. We divide by the square root of head size so huge scores do not flatten softmax and kill training gradients.",
      visual: "attn_scores"
    },
    {
      title: "3. Drop the causal curtain",
      caption: "Decoder LLMs mask future positions with −∞ so word 3 never cheats by peeking at word 4.",
      speech: "In GPT style decoders, we drop a causal curtain over future tokens by setting their scores to minus infinity. That way a word can only look backward, never peek into the future.",
      visual: "attn_mask"
    },
    {
      title: "4. Blend the Values",
      caption: "Softmax turns scores into percentages that add to 100%, blending the matching Values into the new vector.",
      speech: "Softmax converts those scores into clean percentages. Multiplying by the Values blends the most relevant information directly into the current word's vector.",
      visual: "attn_blend"
    }
  ],
  transformer: [
    {
      title: "1. Pre-Norm keeps deep stacks alive",
      caption: "RMSNorm runs before each block so the main residual path stays an unscaled highway through 100+ layers.",
      speech: "Modern LLMs normalize before attention and before the MLP, using RMSNorm. That leaves the main residual highway untouched, so gradients flow cleanly even through over a hundred layers.",
      visual: "rope_prenorm"
    },
    {
      title: "2. RoPE clock-hand rotation",
      caption: "Queries and Keys rotate by m·θ. When you compare two tokens, only their distance (m − n) survives.",
      speech: "RoPE handles word order by rotating each Query and Key like clock hands. The clever part is that when two rotated vectors dot together, only the distance between them matters, not their absolute position.",
      visual: "rope_clock"
    },
    {
      title: "3. Grouped-Query Attention (GQA)",
      caption: "Many Query heads share fewer Key/Value heads — slashing serving memory 4× to 8×.",
      speech: "Grouped Query Attention lets four or eight Query heads share the same Key and Value head. You keep rich attention patterns while cutting K V cache memory dramatically during serving.",
      visual: "rope_gqa"
    },
    {
      title: "4. SwiGLU gated thinking",
      caption: "One projection acts as a smooth valve controlling how much information flows through the second projection.",
      speech: "Instead of a plain MLP, modern models use SwiGLU. One matrix acts like a smart dimmer switch, gating how much signal passes through before projecting back to the residual stream.",
      visual: "rope_swiglu"
    }
  ],
  tokenization: [
    {
      title: "1. Why bytes come first",
      caption: "Byte-level BPE starts from 256 UTF-8 bytes — so emojis, code, and any language never trigger <UNK>.",
      speech: "Modern tokenizers start from raw UTF 8 bytes. Because every character in every language is made of bytes, the model never hits an unknown token error.",
      visual: "bpe_bytes"
    },
    {
      title: "2. Count and merge the top pair",
      caption: "BPE repeatedly glues the most common neighbor pair into one new ID until the vocabulary budget is full.",
      speech: "Byte Pair Encoding counts every pair of neighboring tokens, merges the most frequent one into a brand new symbol, and repeats tens of thousands of times.",
      visual: "bpe_merge"
    },
    {
      title: "3. Vocabulary size trade-off",
      caption: "128k+ tokens make text shorter and inference faster, but inflate the embedding and output matrices.",
      speech: "A bigger vocabulary like one hundred and twenty eight thousand tokens compresses text and speeds up generation, but makes the embedding and output layers heavier in memory.",
      visual: "bpe_vocab"
    },
    {
      title: "4. Why spelling feels weird",
      caption: "Because 'strawberry' is split into chunks, the model sees coarse token IDs instead of individual letters.",
      speech: "This also explains why LLMs stumble on counting letters or tricky math digits. The model sees glued chunks rather than individual characters.",
      visual: "bpe_quirk"
    }
  ],
  decoding: [
    {
      title: "1. Temperature reshapes boldness",
      caption: "Low T sharpens the winner (safe, repetitive). High T flattens scores (creative, noisier).",
      speech: "Temperature scales the raw scores before softmax. Near zero makes the model pick the safe top choice every time. Above one flattens the curve and invites surprising words.",
      visual: "dec_temp"
    },
    {
      title: "2. Top-P adapts on the fly",
      caption: "Confident moment? Keep 1 word. Open-ended moment? Keep the top few that sum to P%.",
      speech: "Top P nucleus sampling adapts dynamically. When the model is sure, it only keeps one token. When several answers make sense, it widens the pool automatically.",
      visual: "dec_topp"
    },
    {
      title: "3. Prefill vs Decode",
      caption: "Prefill reads the whole prompt in parallel (compute-bound). Decode outputs one token per step (memory-bound).",
      speech: "Inference has two completely different modes. Prefill crunches the entire prompt in parallel and hits compute limits. Decode spits out one token at a time and gets stuck waiting on memory bandwidth.",
      visual: "dec_phases"
    },
    {
      title: "4. Why KV Cache grows huge",
      caption: "Every new token appends K and V for every layer. Long context plus big batch quickly fills an 80GB GPU.",
      speech: "Because every layer stores Keys and Values for every past token, long contexts and large batches make the K V cache blow up. That is why GQA and DeepSeek MLA exist.",
      visual: "dec_kv"
    }
  ],
  "scaling-post": [
    {
      title: "1. Chinchilla balance",
      caption: "For a fixed FLOP budget, balance parameters and data around D ≈ 20N — unless you overtrain for cheaper serving.",
      speech: "Chinchilla showed that balancing model size and training tokens hits the lowest loss per compute dollar. Production labs still overtrain smaller models on huge data so serving stays cheap later.",
      visual: "sc_chinchilla"
    },
    {
      title: "2. LoRA: freeze giant, learn tiny",
      caption: "Keep W₀ frozen and attach two thin low-rank matrices A and B (B starts at zero).",
      speech: "LoRA freezes the massive base weights and trains just two skinny matrices beside them. Starting B at zero guarantees the model behaves identically on step one, while saving huge optimizer memory.",
      visual: "sc_lora"
    },
    {
      title: "3. DPO preference push-pull",
      caption: "Directly boosts chosen answers over rejected ones relative to a frozen reference model — no PPO reward model needed.",
      speech: "Direct Preference Optimization skips training a separate reward model. It simply pushes chosen answers up and rejected answers down compared to the frozen starting model.",
      visual: "sc_dpo"
    },
    {
      title: "4. GRPO reasoning groups",
      caption: "Generate G answers per prompt, grade with verifiable checks, reward the winners inside the group.",
      speech: "GRPO, used in DeepSeek R1, generates a group of answers for each prompt, grades them with verifiable checks like math or code tests, and boosts the ones that beat the group average.",
      visual: "sc_grpo"
    }
  ],
  systems: [
    {
      title: "1. The GPU desk vs warehouse",
      caption: "Compute cores run fast; HBM memory trips are slow. Most LLM decode latency is moving weights, not doing math.",
      speech: "Think of a GPU as a super fast calculator with a tiny fast desk called SRAM and a slow distant warehouse called HBM. Single request decoding spends almost all its time hauling weights from the warehouse.",
      visual: "sys_mem"
    },
    {
      title: "2. FlashAttention tiling",
      caption: "Processes small tiles on SRAM using online softmax so the giant [T, T] matrix never touches HBM.",
      speech: "FlashAttention computes exact attention in tiny tiles right on the fast desk. Using a running max trick, it never writes the giant attention matrix back to slow memory.",
      visual: "sys_flash"
    },
    {
      title: "3. FSDP shards across GPUs",
      caption: "Splits weights, gradients, and optimizer states across GPUs, gathering one layer just in time.",
      speech: "FSDP slices a giant model across multiple GPUs so no single card has to hold everything. Each layer is temporarily gathered right when it computes, then immediately freed.",
      visual: "sys_fsdp"
    },
    {
      title: "4. PagedAttention & Speculative Decoding",
      caption: "Virtual-memory pages pack KV cache tightly; a tiny draft model proposes tokens checked in parallel.",
      speech: "PagedAttention splits K V cache into OS style pages to eliminate wasted gaps. Speculative decoding uses a tiny fast model to guess several tokens ahead and verifies them all in one shot.",
      visual: "sys_paged"
    }
  ],
  "vision-vlm": [
    {
      title: "1. Slice the image into patches",
      caption: "ViT chops an image into square tiles and flattens each tile into a single token vector.",
      speech: "Vision Transformers treat an image just like a sentence. They chop it into square patches, flatten each tile into a vector, and hand the list straight to a normal Transformer.",
      visual: "vis_patches"
    },
    {
      title: "2. CLIP shared map",
      caption: "Matching image-caption pairs pull together in one embedding space; mismatched pairs push apart.",
      speech: "CLIP trains an image encoder and a text encoder together so matching photos and captions land close together on the same map, while unrelated pairs push far apart.",
      visual: "vis_clip"
    },
    {
      title: "3. The VLM bridge",
      caption: "Vision encoder → lightweight projector → LLM backbone lets the LLM read visual tokens natively.",
      speech: "Modern vision language models connect three pieces. A vision encoder extracts patch tokens, a small projector aligns them to text space, and the LLM reasons over words and image tokens together.",
      visual: "vis_vlm"
    },
    {
      title: "4. Merging visual tokens",
      caption: "High-res images spawn thousands of tokens; 2×2 merging cuts KV cache and prefill cost by 4×.",
      speech: "One high resolution screenshot can easily become five thousand tokens. Merging neighboring two by two patches cuts compute and memory by four times so serving stays fast.",
      visual: "vis_merge"
    }
  ],
  diffusion: [
    {
      title: "1. Adding noise is easy",
      caption: "Forward diffusion blends signal and Gaussian static in one closed-form step from t = 0 to t = 1.",
      speech: "Teaching a model to destroy an image is effortless. In one formula, we can jump straight to any noise level by blending the clean photo with Gaussian static.",
      visual: "diff_forward"
    },
    {
      title: "2. Latent space keeps it fast",
      caption: "A VAE compresses huge pixel grids into tiny latent maps before the Transformer ever runs.",
      speech: "Modern generators do not diffuse raw million pixel images. They compress the picture with a VAE into a tiny latent grid first, slashing compute by roughly sixty four times.",
      visual: "diff_latent"
    },
    {
      title: "3. Predict velocity, step backward",
      caption: "Diffusion Transformers (DiT) take noisy latents plus your prompt and point straight back toward clean data.",
      speech: "A Diffusion Transformer looks at noisy latents and your text prompt, then predicts the direction to move so noise shrinks into a crisp image step by step.",
      visual: "diff_reverse"
    },
    {
      title: "4. Straight lines win (Flow Matching)",
      caption: "Flow Matching swaps curved DDPM paths for straight lines, generating sharper images in fewer steps.",
      speech: "Flow Matching replaces wiggly noise curves with straight paths from static to photo. Straight lines are easier to follow, so models like Flux and S D three need far fewer steps.",
      visual: "diff_flow"
    }
  ],
  moe: [
    {
      title: "1. Triage nurse + specialists",
      caption: "Each token goes to a tiny router that activates only Top-K out of hundreds of specialist MLP experts.",
      speech: "Think of Mixture of Experts like a hospital. A router acts like a triage nurse and sends each token to just the eight best specialists out of two hundred and fifty six.",
      visual: "sys_fsdp"
    },
    {
      title: "2. Shared + routed experts",
      caption: "Always-on shared experts handle universal patterns while routed experts specialize cleanly.",
      speech: "Modern models like DeepSeek V3 also keep a shared expert always turned on for common grammar and facts, freeing the routed experts to specialize deeply.",
      visual: "rope_gqa"
    },
    {
      title: "3. Fast FLOPs, full VRAM",
      caption: "Compute runs only on active experts (e.g. 37B), yet all 671B experts must stay resident in GPU memory.",
      speech: "The huge catch is memory versus compute. DeepSeek V3 only runs thirty seven billion active parameters per token, yet all six hundred and seventy one billion parameters still have to live in GPU memory.",
      visual: "dec_phases"
    }
  ],
  "long-context": [
    {
      title: "1. Why naive long context breaks",
      caption: "Attention grows as T² — jumping 4k to 1M tokens multiplies attention work 62,500×.",
      speech: "Standard attention compares every token to every other token. Going from four thousand to one million tokens blows up pairwise work by over sixty thousand times.",
      visual: "attn_scores"
    },
    {
      title: "2. Stretch RoPE smartly (YaRN)",
      caption: "Leave fast local clock hands alone; stretch only slow global clock hands so positions stay calibrated.",
      speech: "YaRN scales rotary embeddings by leaving fast local frequencies untouched while gently stretching the slow frequencies that track long range distance.",
      visual: "rope_clock"
    },
    {
      title: "3. Sliding window, sinks & Mamba",
      caption: "Cap memory with local windows (pinning token 0 as a sink) or compress history into a fixed SSM state.",
      speech: "To cap memory, sliding window attention looks only at recent tokens while pinning the first few attention sinks. State space models like Mamba go further by keeping a single fixed size hidden state.",
      visual: "dec_kv"
    }
  ],
  reasoning: [
    {
      title: "1. System 1 vs System 2",
      caption: "Extra thinking tokens let the model draft, spot bugs, backtrack, and double-check before answering.",
      speech: "Standard models answer in one reflex pass. Reasoning models like o3 and DeepSeek R1 spend extra tokens thinking out loud, catching mistakes, and verifying steps before replying.",
      visual: "arch_loop"
    },
    {
      title: "2. Verifiable rewards (RLVR)",
      caption: "Unit tests and math checkers give crisp deterministic scores without human judge drift.",
      speech: "With RLVR, models practice against real unit tests and math verifiers. Because the grade is deterministic, there is far less room to trick a fuzzy reward model.",
      visual: "sc_dpo"
    },
    {
      title: "3. GRPO group tournament",
      caption: "Sample G attempts per prompt, normalize scores inside the group, and drop the heavy critic network.",
      speech: "GRPO generates a group of attempts for the same prompt, rewards the ones that beat the group average, and eliminates the giant separate critic model that PPO needed.",
      visual: "sc_grpo"
    }
  ],
  "rag-vectors": [
    {
      title: "1. Hybrid beats vectors alone",
      caption: "Dense embeddings catch meaning; BM25 catches exact IDs, SKUs, and error codes.",
      speech: "Vector search understands meaning, while B M twenty five nails exact error codes and product IDs. Combining both with Reciprocal Rank Fusion consistently beats either one alone.",
      visual: "vis_clip"
    },
    {
      title: "2. Retrieve fast, rerank sharp",
      caption: "Bi-encoder + HNSW grabs top-50 in milliseconds; a cross-encoder scores the top pairs deeply.",
      speech: "Production RAG runs in two stages. A fast bi encoder and HNSW index grab fifty candidates in milliseconds, then a sharper cross encoder reranks the best five to eight passages.",
      visual: "arch_layer"
    },
    {
      title: "3. Always evaluate retrieval first",
      caption: "If Recall@K misses the right chunk, no prompt trick can save the LLM from guessing.",
      speech: "When RAG hallucinates, check Recall at K before blaming the model. If the right document never entered the prompt, the model had no choice but to guess.",
      visual: "attn_mask"
    }
  ],
  "agents-mcp": [
    {
      title: "1. The p^N compounding trap",
      caption: "95% accuracy per step falls to 36% over 20 steps — guardrails and checks keep loops reliable.",
      speech: "Errors compound brutally in multi step agents. Even ninety five percent success per step drops to thirty six percent over twenty steps, which is why typed schemas and checks matter so much.",
      visual: "arch_highway"
    },
    {
      title: "2. Constrained decoding & MCP",
      caption: "FSM masks guarantee valid JSON tool calls; MCP standardizes how tools plug in.",
      speech: "Grammar constrained decoding guarantees valid JSON tool calls at the logit level, and MCP gives agents a single standard protocol to discover and run external tools.",
      visual: "attn_qkv"
    },
    {
      title: "3. Context hygiene & sandboxes",
      caption: "Keep stable prefixes first for KV caching, prune noisy logs, and enforce permissions outside the LLM.",
      speech: "Keep system prompts stable at the front so prefix caching stays hot, trim noisy tool logs, and always enforce real security with sandboxes outside the language model.",
      visual: "sys_mem"
    }
  ],
  quantization: [
    {
      title: "1. Cut bits, speed up memory",
      caption: "Rounding weights from 16 bits to 8 or 4 bits cuts HBM memory traffic — the exact decode bottleneck.",
      speech: "Because decoding spends most of its time reading weights from memory, shrinking each weight from sixteen bits down to four bits can cut memory use and speed up output dramatically.",
      visual: "bpe_merge"
    },
    {
      title: "2. Protect activation outliers",
      caption: "A tiny fraction of channels spike huge; AWQ and SmoothQuant protect them before rounding.",
      speech: "Naive rounding hurts accuracy because a few channels have massive outlier values. Methods like AWQ and SmoothQuant protect those critical weights so INT4 stays surprisingly sharp.",
      visual: "dec_temp"
    },
    {
      title: "3. Test real tasks, not just perplexity",
      caption: "Strict JSON, exact math, and long-context recall break first under aggressive quantization.",
      speech: "Never trust perplexity alone after quantizing. Check exact math, code generation, and long context recall, because those degrade much faster than plain English fluency.",
      visual: "sc_lora"
    }
  ],
  "audio-video": [
    {
      title: "1. Audio as discrete tokens",
      caption: "Whisper maps Mel spectrograms to text; RVQ codecs let LLMs speak natively with tone and emotion.",
      speech: "Modern speech models turn sound either into spectrogram images for Whisper, or into discrete codec tokens so a single unified Transformer can hear and speak back naturally.",
      visual: "vis_patches"
    },
    {
      title: "2. 3D VAE spacetime compression",
      caption: "Compress frames in both time and space before running a Video Diffusion Transformer.",
      speech: "Raw video has way too many pixels for attention. A causal 3D VAE shrinks clips across both space and time first, turning minutes of motion into manageable latent cubes.",
      visual: "vis_merge"
    },
    {
      title: "3. Spacetime Flow Matching",
      caption: "Video DiTs predict straight velocity paths across space and time together for consistent motion.",
      speech: "Those latent cubes feed into a Video Diffusion Transformer trained with Flow Matching, generating crisp frames that stay consistent across time.",
      visual: "diff_flow"
    }
  ],
  "evals-interp": [
    {
      title: "1. Stop trusting public leaderboards blindly",
      caption: "Data contamination inflates scores — grade on private holdouts and execution-based tasks.",
      speech: "Public benchmarks leak into training data and saturate fast. Reliable teams build private eval sets from real traffic and use deterministic code execution checks wherever possible.",
      visual: "attn_scores"
    },
    {
      title: "2. Debias LLM-as-a-Judge",
      caption: "Swap A and B positions to fight order bias and watch for verbosity preference.",
      speech: "LLM judges love longer answers and whichever option comes first. Always run both A B and B A orderings and calibrate your judge against real human labels.",
      visual: "sc_dpo"
    },
    {
      title: "3. Crack the black box with SAEs",
      caption: "Sparse Autoencoders untangle superimposed neurons into clean single-concept features.",
      speech: "Because models pack many concepts onto shared neurons, Sparse Autoencoders expand internal activations into wide sparse features where individual directions map to crisp concepts.",
      visual: "rope_swiglu"
    }
  ]
};

let activeExplainerCleanup = null;

function stopActiveExplainer() {
  if (activeExplainerCleanup) {
    activeExplainerCleanup();
    activeExplainerCleanup = null;
  }
}

function getPreferredVoices() {
  if (!("speechSynthesis" in window)) {
    return [];
  }
  const voices = window.speechSynthesis.getVoices();
  return voices
    .filter((voice) => voice.lang.toLowerCase().startsWith("en"))
    .sort((a, b) => Number(b.localService) - Number(a.localService));
}

function drawVisualScene(ctx, width, height, visualKey, progress) {
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#080c13";
  ctx.fillRect(0, 0, width, height);

  const pulse = 0.5 + 0.5 * Math.sin(progress * Math.PI * 4);
  const smooth = Math.min(1, Math.max(0, progress));

  function box(x, y, w, h, label, color, active = false) {
    ctx.fillStyle = active ? `${color}33` : "#121a28";
    ctx.strokeStyle = active ? color : "#2f3d54";
    ctx.lineWidth = active ? 2.5 : 1.4;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e6ecf5";
    ctx.font = "600 13px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, x + w / 2, y + h / 2);
  }

  function arrow(x1, y1, x2, y2, color = "#5f7496", dotT = -1) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    if (dotT >= 0 && dotT <= 1) {
      const px = x1 + (x2 - x1) * dotT;
      const py = y1 + (y2 - y1) * dotT;
      ctx.fillStyle = "#7aa2ff";
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  if (visualKey === "arch_tokens") {
    const tokens = ["Why", "do", "LLMs", "work", "?"];
    const ids = [11024, 656, 44519, 990, 30];
    tokens.forEach((tok, i) => {
      const x = 90 + i * 136;
      const shown = smooth * 5 > i;
      box(x, 62, 108, 44, tok, "#7aa2ff", shown);
      arrow(x + 54, 108, x + 54, 146, "#4d6182", shown ? (smooth * 2) % 1 : -1);
      box(x, 148, 108, 44, String(ids[i]), "#b38cff", shown);
    });
    return;
  }

  if (visualKey === "arch_highway") {
    ctx.strokeStyle = "#7aa2ff";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(70, 128);
    ctx.lineTo(width - 70, 128);
    ctx.stroke();
    for (let i = 0; i < 6; i += 1) {
      const x = 120 + i * 116;
      box(x, 64, 78, 36, `L${i * 6 + 1}`, "#42c97a", Math.abs(smooth * 6 - i) < 1);
      arrow(x + 39, 100, x + 39, 126, "#42c97a");
    }
    const runnerX = 80 + smooth * (width - 160);
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(runnerX, 128, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#8b98ad";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.fillText("Residual Stream (clean gradient highway)", width / 2, 180);
    return;
  }

  if (visualKey === "arch_layer" || visualKey === "rope_prenorm") {
    box(70, 100, 118, 52, "RMSNorm", "#e2b14a", smooth < 0.3);
    arrow(188, 126, 232, 126, "#7aa2ff", smooth < 0.4 ? smooth * 2.5 : -1);
    box(232, 100, 138, 52, "Attention", "#7aa2ff", smooth >= 0.2 && smooth < 0.6);
    arrow(370, 126, 424, 126, "#7aa2ff", smooth >= 0.3 && smooth < 0.7 ? (smooth - 0.3) * 2.5 : -1);
    box(424, 100, 118, 52, "RMSNorm", "#e2b14a", smooth >= 0.5 && smooth < 0.75);
    arrow(542, 126, 588, 126, "#b38cff", smooth >= 0.6 ? (smooth - 0.6) * 2.5 : -1);
    box(588, 100, 150, 52, "SwiGLU MLP", "#b38cff", smooth >= 0.7);
    ctx.strokeStyle = "#42c97a";
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(46, 126);
    ctx.lineTo(46, 56);
    ctx.lineTo(758, 56);
    ctx.lineTo(758, 126);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#42c97a";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.fillText("identity residual skip (+)", width / 2, 42);
    return;
  }

  if (visualKey === "arch_logits" || visualKey === "dec_temp" || visualKey === "dec_topp") {
    const words = ["Paris", "Lyon", "France", "London", "Rome", "Moon"];
    const base = [0.92, 0.58, 0.42, 0.28, 0.16, 0.08];
    const sharpen = visualKey === "dec_temp" ? 0.6 + smooth * 1.4 : 1;
    words.forEach((word, i) => {
      const h = Math.pow(base[i], sharpen) * 145;
      const x = 100 + i * 112;
      const kept = visualKey !== "dec_topp" || i < 2 + Math.floor(smooth * 3);
      ctx.fillStyle = kept ? (i === 0 ? "#42c97a" : "#7aa2ff") : "#283244";
      ctx.beginPath();
      ctx.roundRect(x, 198 - h, 68, h, 5);
      ctx.fill();
      ctx.fillStyle = "#c9d4e5";
      ctx.font = "12px monospace";
      ctx.textAlign = "center";
      ctx.fillText(word, x + 34, 218);
    });
    return;
  }

  if (visualKey === "arch_loop") {
    box(110, 82, 160, 56, "Prompt Tokens", "#7aa2ff", true);
    arrow(270, 110, 340, 110, "#7aa2ff", smooth);
    box(340, 82, 160, 56, "LLM + KV Cache", "#42c97a", true);
    arrow(500, 110, 570, 110, "#b38cff", smooth);
    box(570, 82, 140, 56, "Next Token", "#b38cff", pulse > 0.4);
    ctx.strokeStyle = "#b38cff";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(640, 140);
    ctx.lineTo(640, 196);
    ctx.lineTo(420, 196);
    ctx.lineTo(420, 142);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#b38cff";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.fillText("append & reuse cached K, V", 530, 214);
    return;
  }

  if (visualKey === "attn_qkv") {
    box(76, 98, 120, 54, "Token Vector", "#e6ecf5", true);
    arrow(196, 125, 310, 62, "#7aa2ff", smooth);
    arrow(196, 125, 310, 125, "#e2b14a", smooth);
    arrow(196, 125, 310, 188, "#42c97a", smooth);
    box(310, 36, 200, 48, "Q — what I need", "#7aa2ff", true);
    box(310, 100, 200, 48, "K — what I offer", "#e2b14a", true);
    box(310, 164, 200, 48, "V — info I carry", "#42c97a", true);
    box(570, 74, 180, 102, "Matched Blend", "#b38cff", smooth > 0.55);
    arrow(510, 60, 570, 105, "#7aa2ff");
    arrow(510, 124, 570, 125, "#e2b14a");
    arrow(510, 188, 570, 145, "#42c97a");
    return;
  }

  if (visualKey === "attn_scores" || visualKey === "attn_mask" || visualKey === "attn_blend") {
    const n = 5;
    const cell = 34;
    const startX = width / 2 - (n * cell) / 2;
    const startY = 38;
    for (let r = 0; r < n; r += 1) {
      for (let c = 0; c < n; c += 1) {
        const masked = visualKey === "attn_mask" && c > r;
        const glow = Math.exp(-Math.abs(r - c) * 0.7) * (0.55 + 0.45 * pulse);
        ctx.fillStyle = masked
          ? "#101622"
          : `rgba(122,162,255,${(0.18 + glow * 0.72).toFixed(2)})`;
        ctx.strokeStyle = masked ? "#2b3547" : "#6489db";
        ctx.fillRect(startX + c * cell, startY + r * cell, cell - 2, cell - 2);
        ctx.strokeRect(startX + c * cell, startY + r * cell, cell - 2, cell - 2);
        if (masked) {
          ctx.fillStyle = "#56637a";
          ctx.font = "11px monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("−∞", startX + c * cell + cell / 2, startY + r * cell + cell / 2);
        }
      }
    }
    ctx.fillStyle = "#8b98ad";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    const note = visualKey === "attn_mask"
      ? "Upper triangle masked so tokens cannot peek ahead"
      : visualKey === "attn_scores"
        ? "Scores scaled by 1/√dₖ stay in softmax's healthy zone"
        : "Weighted rows blend Value vectors into next layer";
    ctx.fillText(note, width / 2, 226);
    return;
  }

  if (visualKey === "rope_clock") {
    const cx1 = 270;
    const cx2 = 540;
    const cy = 128;
    const r = 68;
    [cx1, cx2].forEach((cx, i) => {
      ctx.strokeStyle = "#303d52";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
      const angle = (i === 0 ? 0.5 : 1.7) + smooth * Math.PI * 1.4;
      const hx = cx + Math.cos(angle) * r;
      const hy = cy + Math.sin(angle) * r;
      ctx.strokeStyle = i === 0 ? "#7aa2ff" : "#b38cff";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(hx, hy);
      ctx.stroke();
      ctx.fillStyle = "#e6ecf5";
      ctx.font = "12px monospace";
      ctx.textAlign = "center";
      ctx.fillText(i === 0 ? "Token m (Q)" : "Token n (K)", cx, cy + 92);
    });
    ctx.fillStyle = "#42c97a";
    ctx.font = "13px monospace";
    ctx.textAlign = "center";
    ctx.fillText("Δθ stays constant = (m − n) · θ", width / 2, 34);
    return;
  }

  if (visualKey === "rope_gqa") {
    for (let i = 0; i < 8; i += 1) {
      const qx = 80 + i * 86;
      box(qx, 48, 66, 38, `Q${i}`, "#7aa2ff", true);
      const kvIdx = Math.floor(i / 4);
      const kx = kvIdx === 0 ? 186 : 530;
      arrow(qx + 33, 86, kx + 75, 162, kvIdx === 0 ? "#42c97a" : "#e2b14a");
    }
    box(186, 162, 150, 44, "Shared KV 0", "#42c97a", true);
    box(530, 162, 150, 44, "Shared KV 1", "#e2b14a", true);
    return;
  }

  if (visualKey === "rope_swiglu") {
    box(90, 100, 110, 50, "Input x", "#e6ecf5", true);
    arrow(200, 115, 270, 74, "#7aa2ff", smooth);
    arrow(200, 135, 270, 174, "#b38cff", smooth);
    box(270, 48, 170, 48, "SiLU(Gate)", "#7aa2ff", true);
    box(270, 150, 170, 48, "Up Proj", "#b38cff", true);
    arrow(440, 72, 520, 118, "#7aa2ff");
    arrow(440, 174, 520, 132, "#b38cff");
    box(520, 100, 70, 50, "⊙", "#42c97a", true);
    arrow(590, 125, 640, 125, "#42c97a", smooth);
    box(640, 100, 116, 50, "Down Proj", "#e2b14a", true);
    return;
  }

  if (visualKey === "bpe_bytes" || visualKey === "bpe_merge" || visualKey === "bpe_vocab" || visualKey === "bpe_quirk") {
    const stageA = ["l", "o", "w", " ", "l", "o", "w", "e", "r"];
    const stageB = ["lo", "w", " ", "lo", "w", "er"];
    const stageC = ["low", " ", "lower"];
    const list = smooth < 0.35 ? stageA : smooth < 0.7 ? stageB : stageC;
    const totalW = list.length * 76;
    const startX = width / 2 - totalW / 2;
    list.forEach((tok, i) => {
      box(startX + i * 76, 98, 66, 48, tok === " " ? "▁" : tok, tok.length > 1 ? "#42c97a" : "#7aa2ff", tok.length > 1);
    });
    ctx.fillStyle = "#8b98ad";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.fillText(`Sequence shrinks: ${stageA.length} → ${list.length} tokens as frequent pairs merge`, width / 2, 186);
    return;
  }

  if (visualKey === "dec_phases" || visualKey === "sys_mem") {
    box(110, 62, 230, 120, "Fast Desk (SRAM)", "#42c97a", pulse > 0.5);
    box(490, 62, 230, 120, "Warehouse (HBM)", "#e2b14a", true);
    arrow(490, 122, 340, 122, "#e2b14a", smooth);
    ctx.fillStyle = "#e2b14a";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.fillText("Slow trips haul weights & KV cache", width / 2, 214);
    return;
  }

  if (visualKey === "dec_kv") {
    const cols = 10;
    const filled = Math.max(1, Math.round(smooth * cols));
    for (let i = 0; i < cols; i += 1) {
      const x = 110 + i * 62;
      box(x, 86, 52, 74, i < filled ? `t${i + 1}` : "", i < filled ? "#b38cff" : "#2f3d54", i < filled);
    }
    ctx.fillStyle = "#8b98ad";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.fillText("KV Cache grows linearly with every new token × layers × heads", width / 2, 198);
    return;
  }

  if (visualKey === "sc_lora") {
    box(160, 56, 220, 136, "Frozen W₀ (8B)", "#4f6280", false);
    ctx.fillStyle = "#7aa2ff";
    ctx.font = "700 24px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("+", 432, 126);
    box(482, 58, 44, 132, "B", "#42c97a", true);
    box(544, 102, 150, 44, "A (rank r)", "#b38cff", true);
    ctx.fillStyle = "#8b98ad";
    ctx.font = "12px monospace";
    ctx.fillText("Only ~0.1–1% trainable params!", 588, 216);
    return;
  }

  if (visualKey === "sc_dpo" || visualKey === "sc_grpo" || visualKey === "sc_chinchilla") {
    box(120, 74, 180, 52, "Good / Verified", "#42c97a", true);
    box(120, 142, 180, 52, "Rejected / Wrong", "#ff6e7f", true);
    arrow(300, 100, 560, 74, "#42c97a", smooth);
    arrow(300, 168, 560, 194, "#ff6e7f", smooth);
    box(560, 48, 170, 50, "Boost log-prob ↑", "#42c97a", true);
    box(560, 170, 170, 50, "Push down ↓", "#ff6e7f", true);
    return;
  }

  if (visualKey === "sys_flash" || visualKey === "sys_fsdp" || visualKey === "sys_paged") {
    for (let i = 0; i < 4; i += 1) {
      const active = Math.floor(smooth * 4) % 4 === i;
      box(110 + i * 160, 88, 130, 82, visualKey === "sys_fsdp" ? `GPU ${i}` : `Tile / Page ${i}`, "#7aa2ff", active);
    }
    ctx.fillStyle = "#42c97a";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.fillText(
      visualKey === "sys_fsdp"
        ? "Shards weights across GPUs — gather one layer at a time"
        : "Small tiles / pages eliminate giant HBM writes & gaps",
      width / 2,
      206
    );
    return;
  }

  if (visualKey === "vis_patches" || visualKey === "vis_merge") {
    const step = visualKey === "vis_merge" && smooth > 0.5 ? 2 : 1;
    const size = 34 * step;
    const cols = 4 / step;
    for (let r = 0; r < cols; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        const hue = 200 + (r + c) * 24;
        ctx.fillStyle = `hsl(${hue}, 65%, 45%)`;
        ctx.fillRect(110 + c * (size + 4), 56 + r * (size + 4), size, size);
      }
    }
    arrow(285, 126, 370, 126, "#7aa2ff", smooth);
    const total = visualKey === "vis_merge" && smooth > 0.5 ? 4 : 7;
    for (let i = 0; i < total; i += 1) {
      box(390 + i * 52, 102, 42, 48, `P${i}`, "#b38cff", i === Math.floor(smooth * total) % total);
    }
    return;
  }

  if (visualKey === "vis_clip" || visualKey === "vis_vlm") {
    box(110, 56, 170, 54, "Image Tower", "#7aa2ff", true);
    box(110, 142, 170, 54, "Text Prompt", "#42c97a", true);
    arrow(280, 83, 410, 122, "#7aa2ff", smooth);
    arrow(280, 169, 410, 130, "#42c97a", smooth);
    box(410, 96, 156, 58, visualKey === "vis_clip" ? "Shared Map" : "Projector", "#b38cff", true);
    arrow(566, 125, 626, 125, "#e2b14a", smooth);
    box(626, 96, 124, 58, visualKey === "vis_clip" ? "Match ↑" : "LLM", "#e2b14a", true);
    return;
  }

  const startPt = { x: 130, y: 184 };
  const endPt = { x: 690, y: 66 };
  ctx.strokeStyle = "#2f3d54";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(startPt.x, startPt.y);
  if (visualKey === "diff_flow") {
    ctx.lineTo(endPt.x, endPt.y);
  } else {
    ctx.quadraticCurveTo(410, 224, endPt.x, endPt.y);
  }
  ctx.stroke();

  const t = visualKey === "diff_forward" ? smooth : 1 - smooth;
  const cx = startPt.x + (endPt.x - startPt.x) * t;
  const cy = visualKey === "diff_flow"
    ? startPt.y + (endPt.y - startPt.y) * t
    : (1 - t) * (1 - t) * startPt.y + 2 * (1 - t) * t * 224 + t * t * endPt.y;

  ctx.fillStyle = "#7aa2ff";
  ctx.beginPath();
  ctx.arc(cx, cy, 11, 0, Math.PI * 2);
  ctx.fill();

  box(64, 156, 130, 50, "Clean x₀", "#42c97a", t < 0.25);
  box(626, 40, 130, 50, "Noise ε", "#e2b14a", t > 0.75);
}

function mountExplainerPlayer(container, key) {
  stopActiveExplainer();
  const scenes = EXPLAINER_SCRIPTS[key];
  if (!container || !scenes || scenes.length === 0) {
    return;
  }

  let sceneIdx = 0;
  let isPlaying = false;
  let isMuted = false;
  let rate = 1.0;
  let sceneStartMs = performance.now();
  let rafId = null;
  let fallbackTimerId = null;
  let disposed = false;

  container.innerHTML = `
    <div class="explainer-shell">
      <div class="explainer-top">
        <div>
          <span class="explainer-badge">ANIMATED AUDIO WALKTHROUGH</span>
          <h3 id="expSceneTitle" class="explainer-title"></h3>
        </div>
        <span id="expCounter" class="explainer-counter"></span>
      </div>
      <canvas id="expCanvas" class="explainer-canvas" width="820" height="248"></canvas>
      <p id="expCaption" class="explainer-caption"></p>
      <div id="expTimeline" class="explainer-timeline"></div>
      <div class="explainer-controls">
        <button id="expPrev" class="btn" type="button">← Prev</button>
        <button id="expPlay" class="btn btn-primary" type="button">▶ Play Narrated</button>
        <button id="expNext" class="btn" type="button">Next →</button>
        <button id="expMute" class="btn btn-ghost" type="button">🔊 Audio On</button>
        <select id="expRate" class="select-input" style="width:auto" aria-label="Playback speed">
          <option value="0.85">0.85×</option>
          <option value="1" selected>1.0×</option>
          <option value="1.25">1.25×</option>
          <option value="1.5">1.5×</option>
        </select>
        <select id="expVoice" class="select-input" style="width:auto;max-width:190px" aria-label="Voice"></select>
      </div>
    </div>
  `;

  const titleEl = container.querySelector("#expSceneTitle");
  const counterEl = container.querySelector("#expCounter");
  const captionEl = container.querySelector("#expCaption");
  const timelineEl = container.querySelector("#expTimeline");
  const playBtn = container.querySelector("#expPlay");
  const muteBtn = container.querySelector("#expMute");
  const rateEl = container.querySelector("#expRate");
  const voiceEl = container.querySelector("#expVoice");
  const canvas = container.querySelector("#expCanvas");
  const ctx = canvas.getContext("2d");

  function populateVoices() {
    const voices = getPreferredVoices();
    if (voices.length === 0) {
      voiceEl.innerHTML = `<option value="">Caption mode</option>`;
      return;
    }
    voiceEl.innerHTML = voices
      .slice(0, 8)
      .map((voice, idx) => `<option value="${idx}">${escapeHtml(voice.name)}</option>`)
      .join("");
  }

  function clearSpeech() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    if (fallbackTimerId !== null) {
      window.clearTimeout(fallbackTimerId);
      fallbackTimerId = null;
    }
  }

  function renderTimeline() {
    timelineEl.innerHTML = scenes
      .map((scene, idx) => {
        const cls = idx === sceneIdx ? "timeline-seg is-active" : idx < sceneIdx ? "timeline-seg is-past" : "timeline-seg";
        return `<button type="button" class="${cls}" data-scene-idx="${idx}" title="${escapeHtml(scene.title)}"></button>`;
      })
      .join("");
  }

  function renderMeta() {
    const scene = scenes[sceneIdx];
    titleEl.textContent = scene.title;
    counterEl.textContent = `Scene ${sceneIdx + 1} / ${scenes.length}`;
    captionEl.textContent = scene.caption;
    playBtn.textContent = isPlaying ? "⏸ Pause" : "▶ Play Narrated";
    muteBtn.textContent = isMuted ? "🔇 Muted" : "🔊 Audio On";
    renderTimeline();
  }

  function drawFrame(now) {
    if (disposed) {
      return;
    }
    const elapsed = (now - sceneStartMs) / 1000;
    const progress = isPlaying ? (elapsed / 4.2) % 1 : 0.65;
    drawVisualScene(ctx, canvas.width, canvas.height, scenes[sceneIdx].visual, progress);
    if (isPlaying) {
      rafId = window.requestAnimationFrame(drawFrame);
    }
  }

  function advanceAfterScene() {
    if (disposed || !isPlaying) {
      return;
    }
    if (sceneIdx + 1 < scenes.length) {
      sceneIdx += 1;
      startCurrentScene();
    } else {
      isPlaying = false;
      renderMeta();
    }
  }

  function startCurrentScene() {
    clearSpeech();
    sceneStartMs = performance.now();
    renderMeta();
    if (rafId !== null) {
      window.cancelAnimationFrame(rafId);
    }
    rafId = window.requestAnimationFrame(drawFrame);

    if (!isPlaying) {
      return;
    }
    const scene = scenes[sceneIdx];
    const hasSpeech = !isMuted && "speechSynthesis" in window;
    if (!hasSpeech) {
      fallbackTimerId = window.setTimeout(advanceAfterScene, 5500 / rate);
      return;
    }
    const utterance = new SpeechSynthesisUtterance(scene.speech);
    utterance.rate = rate;
    const voices = getPreferredVoices();
    const chosen = voices[Number(voiceEl.value)];
    if (chosen) {
      utterance.voice = chosen;
    }
    utterance.onend = () => advanceAfterScene();
    utterance.onerror = () => {
      fallbackTimerId = window.setTimeout(advanceAfterScene, 4200 / rate);
    };
    window.speechSynthesis.speak(utterance);
  }

  container.querySelector("#expPrev").addEventListener("click", () => {
    sceneIdx = (sceneIdx - 1 + scenes.length) % scenes.length;
    startCurrentScene();
  });

  container.querySelector("#expNext").addEventListener("click", () => {
    sceneIdx = (sceneIdx + 1) % scenes.length;
    startCurrentScene();
  });

  playBtn.addEventListener("click", () => {
    isPlaying = !isPlaying;
    startCurrentScene();
  });

  muteBtn.addEventListener("click", () => {
    isMuted = !isMuted;
    renderMeta();
    if (isPlaying) {
      startCurrentScene();
    }
  });

  rateEl.addEventListener("change", () => {
    rate = Number(rateEl.value);
    if (isPlaying) {
      startCurrentScene();
    }
  });

  timelineEl.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-scene-idx]");
    if (!btn) {
      return;
    }
    sceneIdx = Number(btn.dataset.sceneIdx);
    startCurrentScene();
  });

  if ("speechSynthesis" in window) {
    window.speechSynthesis.onvoiceschanged = populateVoices;
  }
  populateVoices();
  renderMeta();
  drawFrame(performance.now());

  activeExplainerCleanup = () => {
    disposed = true;
    clearSpeech();
    if (rafId !== null) {
      window.cancelAnimationFrame(rafId);
    }
  };
}
