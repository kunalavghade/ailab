window.AI_LAB_DATA = {
  modules: [
    {
      id: "attention",
      index: "01",
      title: "Attention & Self-Attention",
      shortTitle: "Attention",
      tags: ["Transformer", "Q·Kᵀ/√dₖ", "Causal Mask"],
      lead: "How a model lets every token look at earlier tokens and decide which words matter right now.",
      intuition: "Think of a library search. Each token writes a Query ('what I need'), a Key ('what I offer'), and a Value ('the info I carry'). Dot products match Queries against Keys; softmax turns scores into percentages; the output is a weighted blend of Values.",
      formula: "Attention(Q, K, V) = softmax( (Q · Kᵀ) / √dₖ + M ) · V\nShapes: Q, K, V ∈ [B, H, T, dₖ]   Scores ∈ [B, H, T, T]   Output ∈ [B, H, T, dₖ]",
      labType: "attention",
      labTitle: "Interactive Causal Self-Attention Heatmap",
      labHint: "Toggle the causal mask to compare GPT (decoder-only) vs BERT/ViT (bidirectional), and change temperature to watch attention sharpen or flatten.",
      depthCards: [
        {
          title: "Why divide by √dₖ?",
          body: "When Q and K have unit variance, Q·Kᵀ has variance dₖ. Without scaling, large dot products push softmax into flat saturation regions where gradients nearly vanish."
        },
        {
          title: "Why multi-head instead of one big head?",
          body: "Separate projections let one head track syntax, another track coreference, and another copy exact names in parallel inside the same residual stream width."
        },
        {
          title: "Causal mask M",
          body: "Decoder LLMs add −∞ to future positions (j > i) before softmax so token i never peeks ahead during parallel teacher-forced training."
        },
        {
          title: "The O(T²) trap",
          body: "Materializing the [T, T] attention matrix costs quadratic time and memory in sequence length T. FlashAttention fuses the loop in SRAM to avoid writing [T, T] to HBM."
        }
      ],
      code: `def scaled_dot_product_attention(q, k, v, is_causal=True):
    d_k = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
    if is_causal:
        seq_len = q.shape[-2]
        mask = torch.triu(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights`,
      checkpoints: [
        { id: "attn-1", text: "Explain Query, Key, and Value in one sentence without formulas." },
        { id: "attn-2", text: "Trace exact tensor shapes [B, H, T, dₖ] from input x to output." },
        { id: "attn-3", text: "Explain why missing √dₖ kills softmax gradients at large head dimension." },
        { id: "attn-4", text: "Contrast causal masking (GPT) with bidirectional attention (ViT / encoder)." }
      ]
    },
    {
      id: "transformer",
      index: "02",
      title: "Decoder LLM, RoPE & GQA",
      shortTitle: "LLM Architecture",
      tags: ["RoPE", "RMSNorm", "SwiGLU", "GQA"],
      lead: "The exact modern Llama/Qwen/GPT decoder block used in production frontier models.",
      intuition: "Every layer reads the shared residual stream ('working memory'), runs Attention to mix information across tokens, runs an MLP to think per-token, and adds the delta back. RoPE rotates Q and K vectors like clock hands so their angle naturally encodes distance.",
      formula: "h = x + Attn(RMSNorm(x))      y = h + SwiGLU(RMSNorm(h))\nSwiGLU(u) = (SiLU(u W_gate) ⊙ (u W_up)) W_down\nRoPE angle: θᵢ = base^(−2i / d)   dot(Rₘq, Rₙk) depends only on (m − n)",
      labType: "rope",
      labTitle: "Interactive RoPE Decay & LLM Parameter Calculator",
      labHint: "Drag the RoPE base (10k Llama-2 vs 500k+ long-context) and adjust model dimensions to see parameter counts match real 7B/8B/70B LLMs.",
      depthCards: [
        {
          title: "Pre-Norm vs Post-Norm",
          body: "Modern LLMs normalize BEFORE attention/MLP (Pre-Norm) so the residual path stays an unscaled identity highway, keeping gradients clean across 80–128+ layers."
        },
        {
          title: "RMSNorm over LayerNorm",
          body: "Drops mean-centering and bias terms, normalizing only by root-mean-square magnitude — simpler, faster kernels, same stability."
        },
        {
          title: "Grouped-Query Attention (GQA)",
          body: "Shares each K/V head across G query heads. At inference time GQA cuts KV-cache memory by factor G with minimal quality drop."
        },
        {
          title: "Why SwiGLU needs 8/3·d hidden size",
          body: "SwiGLU uses 3 matrices (gate, up, down) instead of 2, so frontier models shrink hidden_dim from 4d to ≈2.67d to keep parameter count balanced."
        }
      ],
      code: `class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = GroupedQueryAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))`,
      checkpoints: [
        { id: "tr-1", text: "Sketch the modern Pre-Norm decoder block and trace the residual stream." },
        { id: "tr-2", text: "Explain why RoPE encodes relative distance (m − n) instead of raw index." },
        { id: "tr-3", text: "Calculate parameter count of a 7B/8B class model by hand within 10%." },
        { id: "tr-4", text: "Explain how GQA shrinks KV cache without dropping query head expressiveness." }
      ]
    },
    {
      id: "tokenization",
      index: "03",
      title: "Tokenization & BPE",
      shortTitle: "Tokenization",
      tags: ["BPE", "Vocab", "Byte-Level"],
      lead: "Why LLMs struggle with spelling, math digits, and non-English byte ratios starts right here.",
      intuition: "Models never read letters or words directly — they read integer IDs from a learned dictionary. BPE starts with raw characters/bytes and repeatedly glues the most frequent neighbor pair into one new token, trading dictionary size for shorter sequences.",
      formula: "Sequence length T ≈ len(bytes) / compression_ratio\nEmbedding matrix size = vocab_size × d_model",
      labType: "bpe",
      labTitle: "Live Byte-Pair Encoding (BPE) Trainer",
      labHint: "Type any phrase, click Merge Next Pair step by step, and watch vocabulary size grow while token count shrinks.",
      depthCards: [
        {
          title: "Byte-level BPE (GPT-2/3/4, Llama-3)",
          body: "Operates on UTF-8 bytes (256 base symbols), guaranteeing zero <UNK> tokens for any emoji, code symbol, or language."
        },
        {
          title: "Why vocab size jumped 32k → 128k+",
          body: "Larger vocab compresses non-English text and code into fewer tokens (faster inference & longer effective context), at the cost of a bigger embedding/lm_head matrix."
        },
        {
          title: "Classic tokenizer failure modes",
          body: "Counting letters in 'strawberry', arithmetic carry bugs (inconsistent digit grouping), trailing spaces, and rare token under-training."
        },
        {
          title: "Pre-tokenization regex",
          body: "Splits text into word/number/punctuation chunks first so BPE never merges across unrelated words like 'dog.' and 'the'."
        }
      ],
      code: `def merge_pair(tokens, pair, new_id):
    merged = []
    idx = 0
    while idx < len(tokens):
        if idx + 1 < len(tokens) and (tokens[idx], tokens[idx + 1]) == pair:
            merged.append(new_id)
            idx += 2
        else:
            merged.append(tokens[idx])
            idx += 1
    return merged`,
      checkpoints: [
        { id: "tok-1", text: "Run BPE manually by merging the top adjacent pair for 3 iterations." },
        { id: "tok-2", text: "Explain the trade-off between a 32k vocab and a 128k vocab." },
        { id: "tok-3", text: "Explain why byte-level BPE never produces an unknown token." }
      ]
    },
    {
      id: "decoding",
      index: "04",
      title: "Sampling, Decoding & KV Cache",
      shortTitle: "Decoding & KV",
      tags: ["Top-P", "Temperature", "KV Cache"],
      lead: "How raw next-token logits become coherent text — and why cached Keys/Values eat GPU memory.",
      intuition: "Each forward pass outputs one score (logit) per vocabulary token. Temperature controls boldness, Top-K and Top-P chop off weird low-probability tails. KV Cache stores past K/V vectors so generating token 500 does not recompute tokens 1–499.",
      formula: "pᵢ = softmax( zᵢ / T )\nKV Cache (bytes) = 2 · n_layers · n_kv_heads · d_head · seq_len · batch · bytes_per_elem",
      labType: "decoding",
      labTitle: "Live Logit Sampler & KV-Cache Calculator",
      labHint: "Adjust Temperature, Top-K, and Top-P to see surviving tokens and entropy. Below, compare MHA vs GQA KV-cache RAM at 128k context.",
      depthCards: [
        {
          title: "Temperature → 0 vs > 1",
          body: "T → 0 collapses toward greedy argmax (deterministic, repetitive). T > 1 flattens probabilities (creative, higher hallucination risk)."
        },
        {
          title: "Why Top-P beats fixed Top-K",
          body: "When the model is confident ('Paris'), Top-P keeps 1 token. When genuinely uncertain, Top-P expands dynamically instead of blindly forcing K choices."
        },
        {
          title: "Prefill vs Decode phases",
          body: "Prefill processes the whole prompt in parallel (compute-bound). Decode generates 1 token at a time reading weights + KV cache from HBM (memory-bandwidth bound)."
        },
        {
          title: "Multi-Head Latent Attention (MLA)",
          body: "DeepSeek-style MLA projects K/V into a tiny shared latent vector before caching, drastically shrinking memory per token beyond standard GQA."
        }
      ],
      code: `def sample_next_token(logits, temperature=0.8, top_k=20, top_p=0.9):
    scaled = logits / max(temperature, 1e-5)
    probs = torch.softmax(scaled, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    if top_k > 0:
        sorted_probs[top_k:] = 0
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    keep = cumulative - sorted_probs <= top_p
    sorted_probs = sorted_probs * keep
    sorted_probs = sorted_probs / sorted_probs.sum()
    choice = torch.multinomial(sorted_probs, 1)
    return sorted_idx[choice]`,
      checkpoints: [
        { id: "dec-1", text: "Explain why Top-P adapts better than fixed Top-K across confident vs ambiguous tokens." },
        { id: "dec-2", text: "Calculate KV cache size for Llama-3-8B at 128k context, bf16, batch=1." },
        { id: "dec-3", text: "Explain the difference between compute-bound prefill and memory-bound decode." }
      ]
    },
    {
      id: "scaling-post",
      index: "05",
      title: "Scaling, LoRA, DPO & GRPO",
      shortTitle: "Scaling & Align",
      tags: ["Chinchilla", "LoRA", "DPO", "GRPO"],
      lead: "How frontier labs budget trillions of FLOPs — then turn a raw next-token predictor into a helpful reasoner.",
      intuition: "Pretraining builds raw knowledge (next-token prediction on huge clean corpora). SFT teaches format/chat. LoRA freezes the giant model and learns a tiny low-rank sticky note (A·B). DPO and GRPO push outputs toward preferred or verifiable answers.",
      formula: "FLOPs ≈ 6 · N · D   (Chinchilla optimal: D ≈ 20 · N)\nLoRA: W' = W₀ + (α / r) · B · A     A ∈ [r, d_in], B ∈ [d_out, r]\nDPO loss: −log σ( β [log π/π_ref(y⁺) − log π/π_ref(y⁻)] )",
      labType: "scaling",
      labTitle: "Chinchilla Compute Budget & LoRA Calculator",
      labHint: "Slide total FLOPs (from 10²⁰ to 10²⁵) to see compute-optimal model size vs tokens, and check how much RAM/params LoRA saves.",
      depthCards: [
        {
          title: "Inference-optimal overtraining",
          body: "Chinchilla minimizes training loss for a fixed FLOP budget (D≈20N). Production models (Llama-3 8B on 15T tokens) intentionally overtrain far past 20N to stay tiny and cheap at serving time."
        },
        {
          title: "Why LoRA works",
          body: "Fine-tuning updates have low intrinsic rank. Initializing B=0 makes ΔW=0 at step 0, matching the pretrained model cleanly while cutting optimizer state memory massively."
        },
        {
          title: "DPO vs PPO",
          body: "DPO eliminates the separate reward model and online rollouts by reparameterizing RLHF directly as a binary preference loss against a frozen reference policy π_ref."
        },
        {
          title: "GRPO (DeepSeek-R1 style)",
          body: "Samples a group of G completions per prompt, scores them with verifiable rewards (math/code tests), and normalizes advantages inside the group — no separate critic model."
        }
      ],
      code: `def dpo_loss(pi_logp_win, pi_logp_lose, ref_logp_win, ref_logp_lose, beta=0.1):
    chosen_ratio = pi_logp_win - ref_logp_win
    rejected_ratio = pi_logp_lose - ref_logp_lose
    logits = beta * (chosen_ratio - rejected_ratio)
    return -F.logsigmoid(logits).mean()`,
      checkpoints: [
        { id: "sc-1", text: "Explain why labs deliberately train 8B models on 15T tokens instead of Chinchilla's ~160B." },
        { id: "sc-2", text: "Explain why LoRA initializes matrix B to zeros and A randomly." },
        { id: "sc-3", text: "Contrast SFT, DPO, and GRPO in terms of what signal and extra models each needs." }
      ]
    },
    {
      id: "systems",
      index: "06",
      title: "FlashAttention, FSDP & vLLM",
      shortTitle: "LLM Systems",
      tags: ["FlashAttention", "FSDP", "PagedAttention"],
      lead: "Why frontier AI breaks on GPU memory bandwidth and networking long before raw FLOPs run out.",
      intuition: "GPUs are ridiculously fast calculators with a tiny fast desk (SRAM) and a huge slow warehouse (HBM). FlashAttention keeps attention tiles on the desk. FSDP shards weights across GPUs like splitting a big textbook across teammates. PagedAttention manages KV cache like OS virtual memory.",
      formula: "Arithmetic Intensity = FLOPs / Bytes_Moved\nRidge Point = Peak_TFLOPs / HBM_Bandwidth_TB_per_s\nBelow ridge → memory-bound (decode) | Above ridge → compute-bound (prefill)",
      labType: "roofline",
      labTitle: "Interactive GPU Roofline Estimator (Prefill vs Decode)",
      labHint: "Pick a GPU preset and vary batch size to watch token generation move from memory-bandwidth starved toward compute saturation.",
      depthCards: [
        {
          title: "FlashAttention online softmax",
          body: "Computes exact attention block-by-block in fast SRAM using running max + sum rescaling, avoiding writing the huge [T, T] matrix to HBM (same math, major speedup & O(T) memory)."
        },
        {
          title: "ZeRO / FSDP sharding",
          body: "ZeRO-1 shards optimizer states, ZeRO-2 adds gradients, ZeRO-3 / FSDP shards model weights too — gathering one layer right before compute and freeing it right after."
        },
        {
          title: "Tensor vs Pipeline Parallelism",
          body: "TP splits individual matrix multiplies inside a fast NVLink node. PP splits whole layers across nodes, paying pipeline-bubble overhead."
        },
        {
          title: "PagedAttention & Speculative Decoding",
          body: "PagedAttention eliminates contiguous KV-cache fragmentation (serving many more concurrent requests). Speculative decoding drafts K tokens cheaply and verifies all K in one target forward pass."
        }
      ],
      code: `for k_block, v_block in zip(k_tiles, v_tiles):
    s = (q_block @ k_block.T) * scale
    m_new = torch.maximum(m, s.max(dim=-1, keepdim=True).values)
    alpha = torch.exp(m - m_new)
    p = torch.exp(s - m_new)
    l = l * alpha + p.sum(dim=-1, keepdim=True)
    acc = acc * alpha + p @ v_block
    m = m_new
out = acc / l`,
      checkpoints: [
        { id: "sys-1", text: "Explain why bf16 decode at batch=1 wastes 95%+ of GPU compute cores." },
        { id: "sys-2", text: "Explain FlashAttention's online softmax trick without changing the math." },
        { id: "sys-3", text: "Explain when to pick DDP vs FSDP vs Tensor Parallelism." },
        { id: "sys-4", text: "Explain how PagedAttention mirrors OS virtual-memory paging." }
      ]
    },
    {
      id: "vision-vlm",
      index: "07",
      title: "Vision Transformers, CLIP & VLMs",
      shortTitle: "Vision & VLMs",
      tags: ["ViT", "CLIP", "VLM", "SigLIP"],
      lead: "How modern AI sees images using the exact same Transformer architecture as LLMs.",
      intuition: "Slice an image into square patches (like puzzle tiles), flatten each tile into a vector, and feed the list of tile vectors straight into a Transformer encoder. CLIP aligns image and text vectors into one shared map; VLMs plug those visual tokens directly into an LLM.",
      formula: "Patches N = (H / P) × (W / P)\nPatch dim = P · P · C   (e.g. 16×16×3 = 768)\nCLIP InfoNCE pulls matching (imgᵢ, txtᵢ) pairs together & pushes i ≠ j apart",
      labType: "vit",
      labTitle: "Interactive ViT Patch-Token Tokenizer",
      labHint: "Click any patch to inspect its flattened token index and 2D positional embedding coordinates. Switch patch size to see token count explode.",
      depthCards: [
        {
          title: "Why ViT replaced pure CNNs at scale",
          body: "CNNs bake in translation equivariance and locality (great on small data). ViTs drop those assumptions and gain global attention from layer 1, winning once data and compute scale."
        },
        {
          title: "CLIP & SigLIP contrastive pretraining",
          body: "Dual encoders embed an image and caption into one unit hypersphere. Cosine similarity across an N×N batch (32k+ pairs) learns open-vocabulary vision without fixed ImageNet labels."
        },
        {
          title: "How modern VLMs work (LLaVA, Qwen-VL)",
          body: "Vision encoder (CLIP/SigLIP) → lightweight projector (MLP or cross-attention/resampler) → LLM backbone. Dynamic resolution / tiling lets models read fine text & UI screenshots."
        },
        {
          title: "The visual token budget trap",
          body: "A single 1024×1024 image with P=14 yields ~5,300 tokens before pooling/merging. Production VLMs merge adjacent 2×2 patch tokens to cut KV cache and prefill cost 4×."
        }
      ],
      code: `class PatchEmbed(nn.Module):
    def __init__(self, patch_size=16, in_chans=3, d_model=768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, img):
        tokens = self.proj(img)
        return tokens.flatten(2).transpose(1, 2)`,
      checkpoints: [
        { id: "vis-1", text: "Compute patch token count for a 448×448 image at patch size 14." },
        { id: "vis-2", text: "Explain CLIP's symmetric InfoNCE contrastive loss over an N×N batch." },
        { id: "vis-3", text: "Trace the 3 parts of a modern VLM: vision tower → projector → LLM." }
      ]
    },
    {
      id: "diffusion",
      index: "08",
      title: "Diffusion & Flow Matching",
      shortTitle: "Diffusion & Flow",
      tags: ["DDPM", "DiT", "Latent", "Flow"],
      lead: "How modern image & video generators (Flux, SD3, Sora) turn pure Gaussian noise into crisp pixels.",
      intuition: "It is easy to ruin a photo by adding small dashes of static until it looks like TV snow. Train a neural network (now usually a Diffusion Transformer, DiT) to reverse one tiny step — predict the noise or velocity field at timestep t — then step backward from noise to image.",
      formula: "Forward (closed form):  xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε,    ε ~ N(0, I)\nFlow Matching path:     xₜ = (1 − t) · x₀ + t · ε,    target v = ε − x₀",
      labType: "diffusion",
      labTitle: "Interactive Forward Noise & Schedule Explorer",
      labHint: "Scrub timestep t from clean image to pure noise, and switch between Linear vs Cosine noise schedules to see why Cosine preserves structure longer.",
      depthCards: [
        {
          title: "Latent diffusion (why not raw pixels?)",
          body: "Running attention on 1024×1024×3 pixels is brutal. A pretrained VAE compresses images 8× spatially (128×128×4/16 latents), shrinking compute by ~64× while keeping perceptual quality."
        },
        {
          title: "U-Net → Diffusion Transformer (DiT)",
          body: "Modern generators replace U-Nets with patchified Transformers conditioned via adaLN (adaptive LayerNorm modulated by timestep + text embedding), scaling smoothly like LLMs."
        },
        {
          title: "Classifier-Free Guidance (CFG)",
          body: "Runs the denoiser twice per step (with prompt and with empty prompt) and extrapolates: ε_guided = ε_uncond + s·(ε_cond − ε_uncond), trading diversity for prompt fidelity."
        },
        {
          title: "Why Flow Matching dominates new models",
          body: "Replaces curved DDPM noise schedules with straight linear paths between data and noise — simpler objective, faster ODE sampling in fewer steps (SD3, Flux, video models)."
        }
      ],
      code: `def flow_matching_loss(model, x0, cond):
    noise = torch.randn_like(x0)
    t = torch.rand(x0.shape[0], device=x0.device)
    t_view = t.view(-1, 1, 1, 1)
    xt = (1.0 - t_view) * x0 + t_view * noise
    pred_velocity = model(xt, t, cond)
    target_velocity = noise - x0
    return F.mse_loss(pred_velocity, target_velocity)`,
      checkpoints: [
        { id: "dif-1", text: "Explain why forward diffusion jumps straight to any timestep t in closed form." },
        { id: "dif-2", text: "Explain why latent diffusion uses a VAE before running the DiT." },
        { id: "dif-3", text: "Explain Classifier-Free Guidance (CFG) in one equation." },
        { id: "dif-4", text: "State why Flow Matching trajectories need fewer sampling steps than DDPM." }
      ]
    }
  ],
  papers: [
    {
      id: "paper-transformer",
      year: "2017",
      title: "Attention Is All You Need",
      venue: "Vaswani et al.",
      takeaway: "Replaced recurrence with parallel self-attention, unlocking massive GPU scaling."
    },
    {
      id: "paper-vit",
      year: "2020",
      title: "An Image is Worth 16x16 Words (ViT)",
      venue: "Dosovitskiy et al.",
      takeaway: "Patchified images directly into Transformer tokens, unifying vision and language architectures."
    },
    {
      id: "paper-clip",
      year: "2021",
      title: "Learning Transferable Visual Models From Natural Language Supervision (CLIP)",
      venue: "Radford et al.",
      takeaway: "Contrastive image-text pretraining created the foundation encoder behind modern VLMs."
    },
    {
      id: "paper-rope",
      year: "2021",
      title: "RoFormer: Enhanced Transformer with Rotary Position Embedding",
      venue: "Su et al.",
      takeaway: "Encodes relative token distance directly inside Q·K rotation angles."
    },
    {
      id: "paper-lora",
      year: "2021",
      title: "LoRA: Low-Rank Adaptation of Large Language Models",
      venue: "Hu et al.",
      takeaway: "Freezes base weights and learns rank-r updates (B·A) with zero extra inference latency once merged."
    },
    {
      id: "paper-chinchilla",
      year: "2022",
      title: "Training Compute-Optimal Large Language Models (Chinchilla)",
      venue: "Hoffmann et al.",
      takeaway: "Showed earlier LLMs were massively under-trained; D ≈ 20·N minimizes loss per training FLOP."
    },
    {
      id: "paper-flash",
      year: "2022",
      title: "FlashAttention: Fast and Memory-Efficient Exact Attention",
      venue: "Dao et al.",
      takeaway: "IO-aware SRAM tiling with online softmax eliminates writing the [T, T] attention matrix to HBM."
    },
    {
      id: "paper-dit",
      year: "2022",
      title: "Scalable Diffusion Models with Transformers (DiT)",
      venue: "Peebles & Xie",
      takeaway: "Replaced diffusion U-Nets with patchified Transformers using adaLN-Zero conditioning."
    },
    {
      id: "paper-dpo",
      year: "2023",
      title: "Direct Preference Optimization (DPO)",
      venue: "Rafailov et al.",
      takeaway: "Replaces PPO + separate reward model with a simple closed-form preference classification loss."
    },
    {
      id: "paper-vllm",
      year: "2023",
      title: "Efficient Memory Management for LLM Serving with PagedAttention",
      venue: "Kwon et al.",
      takeaway: "Stores KV cache in non-contiguous blocks to cut waste and boost serving throughput."
    },
    {
      id: "paper-spec",
      year: "2023",
      title: "Fast Inference from Transformers via Speculative Decoding",
      venue: "Leviathan et al.",
      takeaway: "A tiny draft model proposes K tokens verified in parallel by the large target model."
    },
    {
      id: "paper-r1",
      year: "2025",
      title: "DeepSeek-R1: Incentivizing Reasoning Capability via RL",
      venue: "DeepSeek-AI",
      takeaway: "Demonstrated GRPO with verifiable rewards eliciting chain-of-thought reasoning without a critic model."
    }
  ]
};
