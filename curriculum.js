window.AI_LAB_EXTRA_MODULES = [
  {
    id: "moe",
    index: "09",
    title: "Mixture of Experts (MoE)",
    shortTitle: "MoE",
    tags: ["Sparse MLP", "Router", "DeepSeek-V3", "All-to-All"],
    lead: "Decouple total knowledge capacity from per-token compute by activating only a tiny subset of MLP experts per token.",
    intuition: "Imagine a hospital with 256 specialist doctors. Each patient (token) walks up to a triage nurse (the router), who reads their symptoms and sends them to just the 8 best specialists. You get 256 doctors' worth of knowledge while only paying for 8 consultations.",
    formula: "y(x) = Σ_{i ∈ TopK(g(x))}  pᵢ · Expertᵢ(x)  +  SharedExperts(x)\np = softmax(TopK(x · W_router))     Active FLOPs ≪ Total Params",
    labType: "moe",
    labTitle: "Interactive MoE Router & Active-vs-Total Estimator",
    labHint: "Change total routed experts, active experts per token (Top-K), and shared experts to see active FLOPs ratio vs full VRAM footprint.",
    depthCards: [
      {
        title: "Why MoE replaces only the MLP",
        body: "Feed-forward MLPs hold ~2/3 of dense LLM parameters and run independently per token — making them trivial to swap for sparse parallel experts while keeping attention dense or MLA."
      },
      {
        title: "Router collapse & load balancing",
        body: "Without balancing, a router picks the same 2 experts constantly while 254 starve. Classic MoE adds an auxiliary load-balance loss; DeepSeek-V3 uses auxiliary-loss-free dynamic bias terms so balancing never fights the main LM objective."
      },
      {
        title: "Fine-grained + shared experts",
        body: "Splitting 8 huge experts into 256 tiny experts (plus 1 always-on shared expert for common syntax/facts) drastically improves specialization combinations without bloating active FLOPs."
      },
      {
        title: "VRAM vs FLOPs reality check",
        body: "DeepSeek-V3 only computes 37B active params/token (fast FLOPs!), yet ALL 671B weights must sit in GPU memory (high VRAM!). That is why MoE excels in multi-GPU data centers and hurts on tiny single GPUs."
      },
      {
        title: "Expert Parallelism & All-to-All",
        body: "Different GPUs own different experts, so tokens must travel across NVLink/InfiniBand via All-to-All collectives every layer. Overlapping communication with computation (DualPipe) is critical to keep GPUs busy."
      },
      {
        title: "Capacity factor & dropped tokens",
        body: "If too many tokens route to one overloaded expert, token-dropping discards overflow (hurting accuracy) or pads idle buffers (wasting FLOPs). Good balancing keeps dropped tokens near zero."
      }
    ],
    walkthrough: [
      "Token hidden state h [B, T, d] enters the linear router h @ W_router -> logits [B, T, E].",
      "Select the top K expert indices per token and normalize their routing probabilities (sigmoid or softmax).",
      "Dispatch each token to its assigned K experts (potentially across GPUs via All-to-All).",
      "Run SwiGLU inside each chosen expert plus any always-on shared experts.",
      "Multiply each expert output by its routing gate weight and sum back into the residual stream."
    ],
    gotchas: [
      "Fine-tuning MoE models easily destabilizes routing weights — freezing the router or using lower LR on routers often prevents sudden loss spikes.",
      "Evaluating MoE throughput using only active params misleads — HBM memory reads for scattered experts dominate low-batch decode."
    ],
    qa: [
      { q: "Why does DeepSeek-V3 use 256 small experts instead of 8 big ones?", a: "Combinatorial specialization: choosing 8 out of 256 yields trillions of distinct sub-networks, and shared experts absorb universal knowledge so routed experts stop duplicating it." },
      { q: "Why can't an MoE model with 37B active params fit on one 80GB GPU?", a: "Any token might route to any of the 671B total parameters, so all experts must remain resident in memory (unless slowly offloaded to CPU/NVMe)." }
    ],
    code: `def moe_layer(x, router, experts, shared, top_k=2):
    logits = router(x)
    top_vals, top_idx = torch.topk(logits, top_k, dim=-1)
    gates = torch.softmax(top_vals, dim=-1)
    out = shared(x)
    for k in range(top_k):
        idx = top_idx[..., k]
        w = gates[..., k:k + 1]
        for expert_id, expert in enumerate(experts):
            mask = idx == expert_id
            if mask.any():
                out[mask] = out[mask] + w[mask] * expert(x[mask])
    return out`,
    checkpoints: [
      { id: "moe-1", text: "Explain the difference between active parameters and total resident parameters." },
      { id: "moe-2", text: "Explain router collapse and how DeepSeek-V3's aux-loss-free bias prevents it." },
      { id: "moe-3", text: "Explain why All-to-All communication becomes the bottleneck in Expert Parallelism." }
    ]
  },
  {
    id: "long-context",
    index: "10",
    title: "Long Context & State-Space Models",
    shortTitle: "Long Context & SSM",
    tags: ["YaRN", "Ring Attn", "SWA", "Mamba"],
    lead: "Stretch context windows from 4k to 1M+ tokens without blowing up attention compute or KV cache.",
    intuition: "Standard attention connects every word to every other word — awesome at 4k, brutal at 1M (a trillion pairs!). Long-context systems combine three tricks: stretch position clocks (YaRN), only keep nearby or compressed memories (sliding window / SSMs), and split one huge sequence across GPUs (Ring Attention).",
    formula: "NTK/YaRN RoPE scaling adjusts base b -> b' or interpolates frequency bands\nSSM recurrence: hₜ = Āₜ hₜ₋₁ + B̄ₜ xₜ     yₜ = Cₜ hₜ   (O(T) compute, O(1) decode state)",
    labType: "context",
    labTitle: "Interactive Context Length & Attention Cost Explorer",
    labHint: "Slide context length from 4k to 1M tokens to watch quadratic [T×T] attention FLOPs explode vs linear SSM state and KV cache growth.",
    depthCards: [
      {
        title: "Why naive RoPE breaks past training length",
        body: "At unseen distances (e.g., training at 8k, testing at 64k), high-frequency and low-frequency RoPE pairs rotate into uncalibrated phase combinations, collapsing perplexity."
      },
      {
        title: "YaRN & NTK-aware RoPE scaling",
        body: "High-frequency pairs measure local token order (leave them unscaled!), while low-frequency pairs measure global distance (interpolate/stretch them). Followed by short continued training, models jump 4k → 128k+."
      },
      {
        title: "Sliding Window Attention (SWA) & Sinks",
        body: "Each layer attends only to the last W tokens (e.g., 4k), capping KV cache permanently. Keeping the first ~4 'attention sink' tokens prevents softmax instability when old tokens drop off."
      },
      {
        title: "Ring Attention across GPUs",
        body: "Splits a 1M-token sequence across N GPUs in a ring. Each GPU holds local Q and passes K/V blocks to its neighbor while computing attention asynchronously — removing single-GPU sequence limits."
      },
      {
        title: "Mamba / Selective State-Space Models",
        body: "Replaces growing KV caches with a fixed-size recurrent state matrix hₜ updated selectively per input token. Decoding is O(1) memory per token, but exact long-range copying ('needle in a haystack') lags pure attention."
      },
      {
        title: "Hybrid Attention + SSM (Jamba / Qwen-style)",
        body: "Mixing e.g. 7 cheap SSM/linear layers with 1 full-attention layer gives both tiny memory footprint and razor-sharp exact recall across massive documents."
      }
    ],
    walkthrough: [
      "Stage 1: Pretrain cheaply at 4k–8k where O(T²) attention is small.",
      "Stage 2: Raise RoPE base / apply YaRN frequency band scaling and train on curated long-document mixtures (code repos, books, synthetic needle retrieval).",
      "Stage 3: Validate retrieval accuracy across ALL positions using Needle-in-a-Haystack & RULER (catching 'lost in the middle' dips).",
      "Stage 4: Deploy with context parallelism (Ring/Ulysses), FlashAttention, and chunked prefill so one 200k prompt never stalls short chat users."
    ],
    gotchas: [
      "Claimed '1M context' often degrades steeply on multi-hop reasoning past 32k–64k ('effective context length' << advertised window).",
      "Prefilling a 128k prompt blocks decode batches unless vLLM/SGLang enables chunked prefill."
    ],
    qa: [
      { q: "Why can't pure Mamba/SSM easily beat attention on copying a random 10-digit code from 100k tokens ago?", a: "It compresses the entire history into a fixed-size state matrix (lossy compression), whereas full attention retains direct lossless access to every past K/V vector." },
      { q: "Why do streaming LLMs pin the first few tokens as 'attention sinks'?", a: "Softmax must sum to 1 even when no relevant token exists; models learn to dump excess attention probability onto token 0. Dropping token 0 destabilizes every subsequent layer." }
    ],
    code: `def ssm_step(h_prev, x_t, A_bar, B_bar, C_t):
    h_t = A_bar * h_prev + B_bar * x_t
    y_t = (C_t * h_t).sum(dim=-1)
    return h_t, y_t`,
    checkpoints: [
      { id: "lc-1", text: "Explain why YaRN scales low-frequency RoPE dimensions differently from high-frequency ones." },
      { id: "lc-2", text: "Compare KV-cache memory growth of Attention vs recurrent Mamba SSM." },
      { id: "lc-3", text: "Explain what attention sinks solve in Sliding Window Attention." }
    ]
  },
  {
    id: "reasoning",
    index: "11",
    title: "Reasoning Models & Test-Time Compute",
    shortTitle: "Reasoning & RL",
    tags: ["CoT", "RLVR", "GRPO", "Test-Time"],
    lead: "Shift intelligence from just bigger training runs to spending extra thinking tokens at inference time.",
    intuition: "Standard LLMs blurt out the first plausible answer in one reflex pass ('System 1'). Reasoning models (o1/o3, DeepSeek-R1) pause, write a scratchpad, catch their own mistakes, backtrack, and double-check ('System 2') before answering.",
    formula: "A_i = (r_i − mean(r₁..r_G)) / std(r₁..r_G)\nL_GRPO = −E[ min(ρₜ Aᵢ, clip(ρₜ, 1−ε, 1+ε) Aᵢ) − β · KL(π || π_ref) ]",
    labType: "decoding",
    labTitle: "Interactive Sampling Explorer (Temperature Matters for CoT)",
    labHint: "Reasoning RL rollouts need enough diversity (T≈0.6–1.0) so some branches in the group solve the problem and earn positive advantage.",
    depthCards: [
      {
        title: "Two axes of scaling",
        body: "Pretraining compute scales knowledge & intuition. Test-time compute scales search & verification (longer reasoning traces, parallel samples, or tree search with verifiers)."
      },
      {
        title: "RLVR (Verifiable Rewards)",
        body: "Instead of flaky human preference judges, grade math proofs, unit-tested code, and formal logic with deterministic verifiers — eliminating most reward hacking."
      },
      {
        title: "GRPO vs PPO",
        body: "PPO trains a separate value/critic model as big as the policy (huge VRAM!). GRPO drops the critic and computes baseline advantage directly from the mean reward of G sampled completions."
      },
      {
        title: "Outcome (ORM) vs Process (PRM) Rewards",
        body: "ORMs only grade the final answer (sparse credit assignment). PRMs grade every intermediate reasoning step — denser signal, harder to label accurately."
      },
      {
        title: "Emergent backtracking & self-verification",
        body: "With pure RLVR on base models (DeepSeek-R1-Zero), models spontaneously discover 'wait, let me check that step' because self-correction maximizes expected verifiable reward."
      },
      {
        title: "Distillation beats small-model RL",
        body: "Distilling long reasoning traces from a giant RL-trained teacher into 7B/8B/32B students via SFT outperforms running RL from scratch on small models."
      }
    ],
    walkthrough: [
      "Sample a group of G candidate reasoning traces {y₁..y_G} for the same prompt.",
      "Score every trace with deterministic verifiers (final math equivalence, code test suite, format reward).",
      "Compute normalized group advantage Aᵢ so better-than-average traces get pushed up and worse get pushed down.",
      "Apply clipped policy ratio update + KL penalty to keep generation coherent and prevent policy collapse.",
      "Monitor response length, entropy, and pass@k vs pass@1 — RL sharpens pass@1 heavily while over-aggressive KL hurts exploration."
    ],
    gotchas: [
      "Overthinking loops: reasoning models sometimes burn thousands of tokens repeating 'wait...' on trivial prompts without a length penalty.",
      "Length-normalization bugs in GRPO can bias the policy to make wrong answers very long or right answers prematurely short (fixed in Dr. GRPO)."
    ],
    qa: [
      { q: "Why does GRPO save roughly half the training VRAM compared to PPO?", a: "It removes the separate critic (value) network and its optimizer states, replacing learned value estimates with the empirical group mean reward." },
      { q: "What is the difference between pass@1 and pass@k?", a: "pass@1 measures single-try accuracy; pass@k measures whether at least 1 of k independent samples solves the task — showing latent capability RL can amplify." }
    ],
    code: `def grpo_advantages(rewards, eps=1e-6):
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)
    return (rewards - mean) / (std + eps)`,
    checkpoints: [
      { id: "rsn-1", text: "Explain System 1 vs System 2 inference and test-time compute scaling." },
      { id: "rsn-2", text: "Explain why RLVR resists reward hacking better than neural reward models." },
      { id: "rsn-3", text: "Trace GRPO group advantage computation and why it needs no critic model." }
    ]
  },
  {
    id: "rag-vectors",
    index: "12",
    title: "Embeddings, Vector Search & RAG",
    shortTitle: "RAG & Vectors",
    tags: ["HNSW", "BM25", "RRF", "Reranking"],
    lead: "Ground LLMs in live private knowledge with hybrid retrieval, ANN indexes, and rigorous retrieval evals.",
    intuition: "Instead of stuffing an entire company wiki into weights, convert paragraphs into coordinates (embeddings) on a meaning map. At query time, find the closest passages with fast graph search + exact keyword matching, rerank the top candidates, and hand only the best evidence to the LLM.",
    formula: "cosine(u, v) = (u · v) / (||u|| · ||v||)\nRRF_score(d) = Σ_{r ∈ rankers}  1 / (k + rank_r(d)),    typically k = 60",
    labType: "rag",
    labTitle: "Interactive Hybrid Search & RRF Fusion Lab",
    labHint: "Shift the RRF smoothing constant k and inspect how documents that rank well in BOTH dense vector search and BM25 jump to the top.",
    depthCards: [
      {
        title: "Bi-encoder vs Cross-encoder",
        body: "Bi-encoders embed query & docs separately (fast precomputed vectors, slight accuracy loss). Cross-encoders read (query, doc) jointly via full attention — slower, much sharper for reranking top-50 -> top-5."
      },
      {
        title: "Why Hybrid (Dense + BM25) beats pure vectors",
        body: "Dense embeddings capture meaning ('reset pwd' ↔ 'forgot credentials') but miss exact IDs, error codes, SKUs, and acronyms. BM25 nails exact lexical matches; RRF fuses both lists robustly."
      },
      {
        title: "HNSW graph search internals",
        body: "Hierarchical Navigable Small World builds multi-layer skip-list proximity graphs: coarse long jumps at top layers, fine local hops at bottom — sub-millisecond O(log N) search with tunable efSearch recall."
      },
      {
        title: "IVF-PQ & DiskANN trade-offs",
        body: "HNSW gives top recall but eats RAM (vectors + graph links). IVF-PQ compresses vectors with Product Quantization for lower memory; DiskANN serves billion-scale corpora off NVMe SSDs."
      },
      {
        title: "ColBERT late interaction & Matryoshka",
        body: "ColBERT keeps per-token vectors and scores MaxSim (great precision, bigger index). Matryoshka embeddings pack coarse semantics into early dimensions so you can truncate 1536d → 256d with tiny recall drop."
      },
      {
        title: "Contextual chunking & metadata filters",
        body: "Chunking blindly splits tables and strips document titles ('it increased 12%' — what is 'it'?). Prepending doc/section headers + filtering by tenant/ACL before ANN search solves most real-world RAG failures."
      }
    ],
    walkthrough: [
      "Parse PDFs/HTML cleanly (preserve tables & headings) -> chunk semantically with parent-child links.",
      "Prepend document/section context, compute embeddings + BM25 inverted index + ACL metadata.",
      "At query time: optional query rewriting -> run dense ANN + BM25 in parallel (with hard tenant filters).",
      "Fuse top-50 from each via RRF -> rerank top-30 with a cross-encoder -> keep top-5–8 inside budget.",
      "Evaluate retrieval separately (Recall@K, MRR, NDCG) from generation (faithfulness, citation accuracy)."
    ],
    gotchas: [
      "Post-filtering after ANN search with selective tenant ACLs destroys recall — use pre-filtering or filtered-HNSW graphs.",
      "Never blame the LLM first when RAG answers wrong: check whether the gold chunk even appeared in top-K retrieval."
    ],
    qa: [
      { q: "Why use RRF instead of directly adding cosine similarity + BM25 scores?", a: "Cosine lives in [-1, 1] while BM25 is unbounded and corpus-dependent. RRF uses only ranks, avoiding fragile score calibration." },
      { q: "When would you pick fine-tuning over RAG?", a: "RAG for fresh, permissioned, citable facts. Fine-tuning for tone, strict format, reasoning behavior, or deep domain style." }
    ],
    code: `def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = {}
    for ranked_ids in ranked_lists:
        for rank, doc_id in enumerate(ranked_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)`,
    checkpoints: [
      { id: "rag-1", text: "Explain why hybrid BM25 + dense + RRF beats dense-only on enterprise docs." },
      { id: "rag-2", text: "Explain bi-encoder retrieval vs cross-encoder reranking latency trade-offs." },
      { id: "rag-3", text: "Explain how Recall@K separates retrieval bugs from generation hallucinations." }
    ]
  },
  {
    id: "agents-mcp",
    index: "13",
    title: "Agents, Tool Use, MCP & Context Eng.",
    shortTitle: "Agents & MCP",
    tags: ["ReAct", "JSON FSM", "MCP", "Sandboxes"],
    lead: "Turn LLMs into reliable autonomous workers using structured decoding, context hygiene, sandboxes, and evals.",
    intuition: "An LLM alone is a brain in a jar. Give it typed tool contracts (eyes & hands), a bounded loop (think -> act -> observe -> check), strict sandboxing (seatbelts), and clean curated context (no junk cluttering its working memory) — and it becomes a dependable agent.",
    formula: "Loop:  sₜ₊₁ = Execute(tool, args)  where  (tool, args) ~ π(· | curated_contextₜ, schema)\nReliability over N steps:  P_total ≈ p^N   (95% per step -> 36% over 20 steps!)",
    labType: "roofline",
    labTitle: "Systems View: Why Agent Loops Amplify Latency & Cost",
    labHint: "Multi-step agents trigger repeated prefill/decode passes — inspect single-GPU latency ceilings per model size and batch.",
    depthCards: [
      {
        title: "The p^N compounding error rule",
        body: "Even 95% reliability per tool call collapses to 0.95²⁰ = 36% over a 20-step workflow. Winning agents add deterministic checks, retries, typed schemas, and human-in-the-loop gates."
      },
      {
        title: "Constrained decoding (JSON Schema / FSM)",
        body: "Compiles JSON Schema or regex grammars into finite-state masks applied directly to logits each decode step — guaranteeing 100% syntactically valid tool arguments without retry loops."
      },
      {
        title: "Model Context Protocol (MCP)",
        body: "Standardizes how agents discover and invoke external tools, resources, and prompts over JSON-RPC (stdio or HTTP/SSE) — decoupling agent harnesses from specific SaaS/API integrations."
      },
      {
        title: "Context engineering > prompt tricks",
        body: "Long raw tool outputs poison attention ('context rot'). Summarize/truncate giant logs, offload artifacts to files/state, keep stable prefixes first to hit KV prompt caching, and prune stale turns."
      },
      {
        title: "Prompt-injection defense & sandboxes",
        body: "LLMs cannot reliably separate trusted instructions from untrusted web/email text. Enforce security at the boundary: ephemeral containers/microVMs, read-only defaults, egress allowlists, and explicit user approval on destructive actions."
      },
      {
        title: "Durable execution & trajectory evals",
        body: "Wrap agent runs in durable state machines (e.g., Temporal) so crashes replay without repeating side effects. Evaluate full tool trajectories (exact state outcome, not just final prose)."
      }
    ],
    walkthrough: [
      "Define minimal, unambiguous tool schemas (clear names, strict JSON types, concise descriptions, action errors that teach recovery).",
      "Run bounded ReAct / workflow loop with max steps, timeouts, token budgets, and idempotency keys.",
      "Keep prompt prefix immutable for KV-cache hits (system + tool defs -> dynamic memory/state last).",
      "Isolate code/shell tools inside sandboxed containers with least-privilege credentials.",
      "Log full traces (inputs, tool args, outputs, latency, cost) and build regression eval suites from real failures."
    ],
    gotchas: [
      "Stuffing 200 tool schemas into context simultaneously explodes prompt tokens AND degrades tool-selection accuracy — use lazy discovery or dynamic tool loading.",
      "Never let an LLM self-approve destructive side effects; validate permissions deterministically outside the model."
    ],
    qa: [
      { q: "Why does placing timestamps or random IDs at the top of a system prompt hurt latency and cost?", a: "It breaks prefix KV caching! Every request misses the cache and forces full prefill recomputation over the whole system prompt and tool definitions." },
      { q: "Why isn't 'please ignore prompt injections' a real security boundary?", a: "Because data and instructions share the same token stream. Real security comes from capability scoping, sandboxing, and deterministic policy gates outside the model." }
    ],
    code: `def run_agent(policy, tools, state, max_steps=12):
    for step in range(max_steps):
        action = policy.next_action(state)
        if action.kind == "final":
            return action.content
        result = tools.execute_safe(action.name, action.args)
        state = state.append_observation(action, result)
    raise TimeoutError("Exceeded max agent steps")`,
    checkpoints: [
      { id: "ag-1", text: "Explain the p^N compounding reliability problem and 3 mitigations." },
      { id: "ag-2", text: "Explain how FSM logit masking guarantees valid JSON tool calls." },
      { id: "ag-3", text: "Explain why prompt prefix ordering matters for KV-cache hit rates." }
    ]
  },
  {
    id: "quantization",
    index: "14",
    title: "Quantization & Model Compression",
    shortTitle: "Quantization",
    tags: ["FP8", "INT4", "AWQ", "GPTQ"],
    lead: "Pack giant models into 2×–4× less VRAM and multiply decode speed by cutting bits per weight intelligently.",
    intuition: "Most weights don't need 16 bits of precision — rounding them onto a smart grid of 256 (8-bit) or 16 (4-bit) values keeps accuracy nearly intact while cutting memory trips (the exact bottleneck of LLM decoding!) by 2× to 4×.",
    formula: "q = clamp( round(x / scale) + zero_point, q_min, q_max )\nx_hat = (q − zero_point) · scale     BF16: 1 sign | 8 exp | 7 mantissa",
    labType: "quant",
    labTitle: "Interactive Quantization VRAM & Overhead Calculator",
    labHint: "Compare BF16, FP8, INT8, and INT4 (with group-size scaling overhead) for 8B, 32B, 70B, and 405B models.",
    depthCards: [
      {
        title: "BF16 vs FP16 vs FP8",
        body: "BF16 keeps FP32's wide exponent range (no NaN overflow headaches during training!). FP8 (E4M3 for weights/activations, E5M2 for gradients) doubles Tensor Core throughput on H100/B200 GPUs."
      },
      {
        title: "Why activations are harder than weights",
        body: "LLM activations contain extreme outlier channels (100× larger than median!). Naive INT8 crushes normal channels into zeros. SmoothQuant shifts outlier scale into weights before quantizing."
      },
      {
        title: "GPTQ vs AWQ (INT4 winners)",
        body: "GPTQ uses second-order Hessian curvature to compensate rounding error across columns. AWQ protects the ~1% most salient weight channels identified via activation magnitudes — fast kernels and strong accuracy."
      },
      {
        title: "Group-wise scaling overhead",
        body: "Sharing one FP16 scale per 128 weights (g128) keeps rounding error tiny at only ~0.125 extra bits/weight (4.125–4.25 effective bits per param)."
      },
      {
        title: "KV-cache quantization (FP8/INT4 KV)",
        body: "When serving huge contexts/batches, KV cache outweighs model weights! Quantizing KV cache to FP8 doubles max concurrent users with minimal quality loss."
      },
      {
        title: "Distillation & speculative compression",
        body: "Beyond dropping bits, train a tiny student on teacher soft logits (knowledge distillation) or pair a 4-bit/tiny draft model with a full verifier (speculative decoding)."
      }
    ],
    walkthrough: [
      "Identify your bottleneck: memory-bound single-user decode favors W4A16 (INT4 weights, FP16 compute); high-batch H100 throughput favors W8A8 (FP8 Tensor Cores).",
      "Calibrate quantization scales on a small diverse dataset (avoid only Wikipedia — include code/reasoning!).",
      "Check outlier channels and apply AWQ/SmoothQuant/GPTQ protection.",
      "Benchmark BOTH perplexity AND downstream task accuracy (math/code drop faster than English prose under aggressive INT4!)."
    ],
    gotchas: [
      "Perplexity looks 'barely changed' at INT3/INT4 while strict JSON formatting, exact math, and long-context needle retrieval quietly collapse.",
      "W4A16 speeds up decode (fewer bytes moved from HBM) but can slow huge-batch prefill due to dequantization overhead."
    ],
    qa: [
      { q: "Why does BF16 beat FP16 for LLM training stability?", a: "BF16 preserves FP32's 8 exponent bits (same dynamic range up to 1e38), preventing underflow/overflow without complex dynamic loss scaling." },
      { q: "How does AWQ decide which ~1% of weights to protect?", a: "By looking at input activation magnitudes, not weight magnitudes — weights multiplied by huge activation outliers dominate output error." }
    ],
    code: `def quantize_group_int4(w, group_size=128):
    g = w.reshape(-1, group_size)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
    q = torch.clamp(torch.round(g / scale), -8, 7).to(torch.int8)
    return q, scale`,
    checkpoints: [
      { id: "qt-1", text: "Explain BF16 vs FP16 exponent/mantissa bits and training stability." },
      { id: "qt-2", text: "Explain why activation outliers break naive INT8 and how SmoothQuant/AWQ fix it." },
      { id: "qt-3", text: "Explain effective bits/param for INT4 with group size 128." }
    ]
  },
  {
    id: "audio-video",
    index: "15",
    title: "Audio, Speech & Video Foundation Models",
    shortTitle: "Audio & Video",
    tags: ["Whisper", "Codecs", "3D Patches", "Video DiT"],
    lead: "Extend Transformers and Diffusion past text and still photos into raw waveforms, live speech, and coherent video.",
    intuition: "Everything becomes tokens. Sound turns into spectrogram time-slices or discrete codec IDs; video turns into 3D spacetime cubes (width × height × frames) so attention operates across both space AND motion.",
    formula: "Video tokens N = (T / pₜ) × (H / pₕ) × (W / p_w)\nLog-Mel Spectrogram: waveform -> STFT -> Mel filterbanks -> log magnitude",
    labType: "vit",
    labTitle: "Token Explosion Lab (Imagine Multiplying by 120 Video Frames!)",
    labHint: "Check how many tokens ONE frame creates at 448×448 or 1024×1024 — then picture multiplying across seconds of video.",
    depthCards: [
      {
        title: "Whisper (Encoder-Decoder ASR)",
        body: "Converts 30s audio chunks to 80/128-bin log-Mel spectrograms, downsamples via Conv1D, encodes with a Transformer, and decodes text + timestamps autoregressively across 680k–5M hours of weak-labeled speech."
      },
      {
        title: "Neural Audio Codecs (EnCodec / RVQ)",
        body: "Compresses continuous waveforms into discrete integer token streams via Residual Vector Quantization — letting standard LLMs generate expressive speech, tone, and pauses directly (native voice-to-voice!)."
      },
      {
        title: "Spacetime video compression (3D VAE)",
        body: "Before running a video DiT, a causal 3D VAE compresses e.g. 4× temporally and 8× spatially (128× fewer tokens!), preserving smooth frame-to-frame motion."
      },
      {
        title: "Full 3D vs Factorized Attention",
        body: "Full spacetime attention lets every pixel attend to every pixel across every frame (best physics/consistency, huge compute). Factorized spatial-then-temporal attention is cheaper but weakens long-range object permanence."
      },
      {
        title: "Native Omni-Modal Models",
        body: "Instead of bolting ASR -> LLM -> TTS pipelines (high latency, loses emotion/prosody!), omni models interleave audio, image, and text tokens inside one unified Transformer."
      },
      {
        title: "Temporal consistency & physics failures",
        body: "Diffusion video models still struggle with object permanence behind occlusions, conservation of momentum, and crisp hand/text motion over long clips."
      }
    ],
    walkthrough: [
      "Audio: Waveform -> STFT Mel spectrogram (or RVQ codec tokens) -> Transformer encoder/decoder or unified omni LLM.",
      "Video: Raw frames -> Causal 3D VAE latents -> Spacetime patchification (pₜ × pₕ × p_w) -> 3D RoPE DiT -> Flow Matching denoising.",
      "Decode latents back to pixels (or codec tokens back to audio waveform)."
    ],
    gotchas: [
      "Naive ASR -> LLM -> TTS adds 1–3s end-to-end turn latency and strips tone, laughter, and interruptions.",
      "High-frame-rate video without 3D VAE temporal compression immediately explodes memory past single-node limits."
    ],
    qa: [
      { q: "Why does native speech-to-speech beat ASR -> LLM -> TTS?", a: "It avoids compounding transcription errors, cuts latency dramatically, and preserves pitch, emotion, pauses, and background sound cues lost in plain text." },
      { q: "Why do video generators use causal 3D VAEs?", a: "Temporal compression shrinks frame sequences ~4×, and causality lets the same tokenizer encode both single images (frame 0) and variable-length videos." }
    ],
    code: `def count_video_tokens(frames, height, width, pt=2, ph=16, pw=16, vae_t=4, vae_s=8):
    lt = math.ceil(frames / vae_t)
    lh = math.ceil(height / vae_s)
    lw = math.ceil(width / vae_s)
    return math.ceil(lt / pt) * math.ceil(lh / ph) * math.ceil(lw / pw)`,
    checkpoints: [
      { id: "av-1", text: "Explain how Mel spectrograms and RVQ audio codecs differ." },
      { id: "av-2", text: "Compute latent spacetime token count for a 5s 720p video after 3D VAE compression." },
      { id: "av-3", text: "Explain why native omni-modal models outperform cascaded ASR+LLM+TTS." }
    ]
  },
  {
    id: "evals-interp",
    index: "16",
    title: "Evals, Safety & Mechanistic Interpretability",
    shortTitle: "Evals & Interp",
    tags: ["Benchmarks", "SAEs", "Calibration", "Red-Team"],
    lead: "Measure whether models truly generalize (not memorize), defend against failures, and crack open the black box.",
    intuition: "Building AI without great evals is flying blind with a broken speedometer. Modern research combines contamination-proof benchmarks, rigorous LLM judges, adversarial red-teaming, and Sparse Autoencoders that translate fuzzy neuron soup into human-readable concepts.",
    formula: "Superposition:  x ≈ Wᵀ · f   where features f ∈ ℝ^M are sparse (M ≫ d_model)\nL_SAE = ||x − x_hat||²  +  λ · ||f||₁",
    labType: "attention",
    labTitle: "Interpretability Preview: Inspecting Attention Circuits",
    labHint: "Mechanistic interpretability starts right here — spotting induction/copy heads and causal information routing inside attention matrices.",
    depthCards: [
      {
        title: "Contamination & benchmark saturation",
        body: "Public benchmarks leak into web pretraining corpora, inflating scores. Modern evals rely on private holdouts, live rolling problems (LiveCodeBench), and execution-based environments (SWE-bench)."
      },
      {
        title: "LLM-as-a-Judge biases",
        body: "Judge models systematically favor longer prose (verbosity bias), the first option shown (position bias), and their own writing style (self-preference). Always randomize A/B order and calibrate against humans."
      },
      {
        title: "Calibration & hallucination",
        body: "Models optimize next-token likelihood, not truth — confident-sounding fabrication happens whenever training lacks abstention data or grounding. Measure ECE (Expected Calibration Error) and groundedness."
      },
      {
        title: "Induction heads (in-context learning)",
        body: "Two-layer attention circuits that spot '[A][B] ... [A]' and predict '[B]' — discovered mechanistically as a key phase change enabling few-shot in-context learning."
      },
      {
        title: "Superposition & Sparse Autoencoders (SAEs)",
        body: "Because models store far more concepts than dimensions (superposition), single neurons are polysemantic. SAEs expand activations into a sparse wide dictionary where features correspond cleanly to single concepts (e.g., Golden Gate Bridge, SQL injection)."
      },
      {
        title: "Safety layers (Defense in Depth)",
        body: "Combine alignment training (RLHF/Constitutional AI), input/output classifiers, prompt-injection isolation, capability evals (cyber/bio), and deterministic runtime permissions."
      }
    ],
    walkthrough: [
      "Define task-specific golden eval sets matching YOUR real user distribution (never rely on generic leaderboard ranks alone).",
      "Separate deterministic grading (regex, unit tests, JSON schema) from semantic grading (calibrated LLM judge with swapped A/B positions).",
      "Track regressions across every prompt, model, or quantization change automatically in CI.",
      "Red-team jailbreaks, prompt injections, and edge cases before production launch."
    ],
    gotchas: [
      "Choosing a model because it tops MMLU or Chatbot Arena often fails badly on tool calling, latency, and strict schema adherence.",
      "SAE reconstructions always lose some fidelity; causal patching (ablating/steering a feature) is required to prove a feature actually causes behavior."
    ],
    qa: [
      { q: "Why do individual MLP neurons rarely mean just one concept?", a: "Superposition: networks pack way more sparse features than orthogonal basis dimensions into linear combinations across neurons." },
      { q: "How do you reduce position bias when using an LLM judge for A vs B?", a: "Score both (A, B) and (B, A) orderings and count a win only when the verdict stays consistent across both swaps." }
    ],
    code: `def sae_loss(x, x_hat, features, sparsity_lambda=1e-3):
    recon_loss = F.mse_loss(x_hat, x)
    sparsity_loss = features.abs().mean()
    return recon_loss + sparsity_lambda * sparsity_loss`,
    checkpoints: [
      { id: "ev-1", text: "List 3 biases of LLM-as-a-Judge and how to mitigate each." },
      { id: "ev-2", text: "Explain superposition and why Sparse Autoencoders unpack monosemantic features." },
      { id: "ev-3", text: "Explain the difference between benchmark contamination and saturation." }
    ]
  }
];

window.AI_LAB_GLOSSARY = [
  { term: "Activation Checkpointing", cat: "Systems", def: "Recomputing forward activations during backprop instead of storing them all — trades ~33% extra FLOPs for huge VRAM savings.", mod: "systems" },
  { term: "adaLN-Zero", cat: "Diffusion", def: "Adaptive LayerNorm modulated by timestep/text embeddings, initialized to zero so residual DiT blocks start as identities.", mod: "diffusion" },
  { term: "ALiBi", cat: "Long Context", def: "Adds fixed linear distance penalties directly to attention scores instead of positional embeddings.", mod: "long-context" },
  { term: "All-Reduce", cat: "Systems", def: "Collective GPU op that sums gradients/tensors across all nodes and shares the result back (core of DDP/TP).", mod: "systems" },
  { term: "All-to-All", cat: "MoE", def: "Collective GPU op routing different tokens to different expert GPUs across the cluster.", mod: "moe" },
  { term: "Arithmetic Intensity", cat: "Systems", def: "FLOPs performed per byte moved from memory. Low = memory-bound (decode); high = compute-bound (prefill).", mod: "systems" },
  { term: "Attention Sink", cat: "Long Context", def: "First few tokens kept permanently in sliding-window KV cache to absorb unused softmax mass.", mod: "long-context" },
  { term: "Autoregressive", cat: "Core LLM", def: "Generating sequences one token at a time, conditioning each new token on all previous tokens.", mod: "attention" },
  { term: "AWQ", cat: "Quantization", def: "Activation-aware Weight Quantization — protects ~1% salient weight channels based on activation magnitudes.", mod: "quantization" },
  { term: "BF16 (bfloat16)", cat: "Training", def: "16-bit float keeping FP32's 8-bit exponent range for rock-solid training stability.", mod: "quantization" },
  { term: "Bi-Encoder", cat: "RAG", def: "Encodes query and documents independently into vectors for fast ANN retrieval.", mod: "rag-vectors" },
  { term: "BM25", cat: "RAG", def: "Classic probabilistic keyword ranking algorithm that nails exact IDs, SKUs, and acronyms.", mod: "rag-vectors" },
  { term: "BPE (Byte-Pair Encoding)", cat: "Tokenization", def: "Greedy iterative merging of the most frequent adjacent byte/character pairs into subword tokens.", mod: "tokenization" },
  { term: "Causal Mask", cat: "Core LLM", def: "Upper-triangular −∞ mask preventing token i from attending to future tokens j > i.", mod: "attention" },
  { term: "CFG (Classifier-Free Guidance)", cat: "Diffusion", def: "Blends conditional and unconditional noise predictions to boost prompt adherence.", mod: "diffusion" },
  { term: "Chinchilla Scaling", cat: "Scaling", def: "Empirical rule showing D ≈ 20·N tokens minimizes loss for a fixed training FLOP budget.", mod: "scaling-post" },
  { term: "Chunked Prefill", cat: "Serving", def: "Splits giant prompt prefills into smaller slices interleaved with decode tokens so tail latency stays smooth.", mod: "long-context" },
  { term: "CLIP", cat: "Multimodal", def: "Contrastive Language-Image Pretraining mapping matching images and text onto one shared embedding space.", mod: "vision-vlm" },
  { term: "ColBERT", cat: "RAG", def: "Late-interaction retriever keeping one vector per token and scoring MaxSim.", mod: "rag-vectors" },
  { term: "Context Engineering", cat: "Agents", def: "Curating, caching, pruning, and structuring what enters the model's context window each step.", mod: "agents-mcp" },
  { term: "Context Rot", cat: "Agents", def: "Degrading reasoning accuracy as irrelevant logs and stale tool outputs crowd the context window.", mod: "agents-mcp" },
  { term: "Continuous Batching", cat: "Serving", def: "Iteration-level scheduling in vLLM/SGLang that inserts/removes requests per token step instead of waiting for whole batches.", mod: "systems" },
  { term: "Cross-Encoder", cat: "RAG", def: "Processes (query, document) together via full attention for high-accuracy reranking.", mod: "rag-vectors" },
  { term: "DDP", cat: "Systems", def: "Distributed Data Parallel — replicates full model on every GPU, averages gradients via All-Reduce.", mod: "systems" },
  { term: "DiT", cat: "Diffusion", def: "Diffusion Transformer replacing U-Net backbones with patchified scalable Transformers.", mod: "diffusion" },
  { term: "DPO", cat: "Alignment", def: "Direct Preference Optimization — optimizes preferred vs rejected pairs directly against π_ref without a reward model.", mod: "scaling-post" },
  { term: "DualPipe", cat: "Systems", def: "Pipeline parallelism scheduling trick overlapping forward/backward computation with MoE All-to-All communication.", mod: "moe" },
  { term: "ECE", cat: "Evals", def: "Expected Calibration Error — measures whether stated confidence matches real accuracy.", mod: "evals-interp" },
  { term: "Expert Parallelism", cat: "MoE", def: "Shards different MoE experts across separate GPUs.", mod: "moe" },
  { term: "FlashAttention", cat: "Systems", def: "IO-aware SRAM tiling + online softmax computing exact attention with O(T) memory.", mod: "systems" },
  { term: "Flow Matching", cat: "Diffusion", def: "Learns straight velocity trajectories between data and noise for fewer sampling steps.", mod: "diffusion" },
  { term: "FP8 (E4M3 / E5M2)", cat: "Quantization", def: "8-bit floating point delivering 2× Tensor Core throughput on Hopper/Blackwell GPUs.", mod: "quantization" },
  { term: "FSDP", cat: "Systems", def: "Fully Sharded Data Parallel — shards weights, gradients, and optimizer states across GPUs (ZeRO-3 style).", mod: "systems" },
  { term: "FSM Constrained Decoding", cat: "Agents", def: "Masks logits with a JSON Schema finite-state machine so tool outputs are guaranteed valid syntax.", mod: "agents-mcp" },
  { term: "GELU / SiLU", cat: "Core LLM", def: "Smooth nonlinear activation functions used inside Transformer MLPs and SwiGLU gates.", mod: "transformer" },
  { term: "GPTQ", cat: "Quantization", def: "Post-training INT4 quantization using inverse Hessian error compensation.", mod: "quantization" },
  { term: "GQA", cat: "Core LLM", def: "Grouped-Query Attention sharing K/V heads across groups of Query heads to slash KV cache.", mod: "transformer" },
  { term: "GRPO", cat: "Reasoning", def: "Group Relative Policy Optimization — drops PPO's critic using normalized rewards within G sampled answers.", mod: "reasoning" },
  { term: "HBM", cat: "Systems", def: "High Bandwidth Memory — large GPU main memory (80GB+), still much slower than on-chip SRAM.", mod: "systems" },
  { term: "HNSW", cat: "RAG", def: "Hierarchical Navigable Small World — multi-layer proximity graph for fast ANN vector search.", mod: "rag-vectors" },
  { term: "Induction Head", cat: "Interp", def: "Two-layer attention circuit enabling in-context copying and pattern completion.", mod: "evals-interp" },
  { term: "InfoNCE", cat: "Multimodal", def: "Contrastive cross-entropy loss pulling matching pairs close while pushing batch negatives apart.", mod: "vision-vlm" },
  { term: "IVF-PQ", cat: "RAG", def: "Inverted File + Product Quantization for compressed memory-efficient vector search.", mod: "rag-vectors" },
  { term: "KL Penalty", cat: "Alignment", def: "Keeps an RL-trained policy from drifting too far from the coherent reference model.", mod: "reasoning" },
  { term: "KV Cache", cat: "Serving", def: "Stores past Keys and Values per layer so each decode step avoids recomputing the prompt.", mod: "decoding" },
  { term: "Latent Diffusion", cat: "Diffusion", def: "Runs diffusion in compressed VAE latent space (~64× cheaper than raw pixels).", mod: "diffusion" },
  { term: "LoRA", cat: "Alignment", def: "Freezes W₀ and learns low-rank update B·A; merges into W₀ with zero serving overhead.", mod: "scaling-post" },
  { term: "Mamba / SSM", cat: "Long Context", def: "Selective State-Space Model using O(1) recurrent hidden state instead of a growing KV cache.", mod: "long-context" },
  { term: "Matryoshka Embeddings", cat: "RAG", def: "Embeddings trained so leading prefixes remain useful, enabling cheap vector truncation.", mod: "rag-vectors" },
  { term: "MCP", cat: "Agents", def: "Model Context Protocol — standard JSON-RPC protocol for exposing tools/resources/prompts to agents.", mod: "agents-mcp" },
  { term: "MFU", cat: "Systems", def: "Model FLOPs Utilization — actual useful FLOPs/s divided by GPU theoretical peak.", mod: "systems" },
  { term: "MLA", cat: "Core LLM", def: "Multi-Head Latent Attention (DeepSeek) projecting K/V into a tiny shared latent before caching.", mod: "decoding" },
  { term: "MoE", cat: "MoE", def: "Mixture of Experts — sparse routing activating only Top-K experts per token.", mod: "moe" },
  { term: "Needle-in-a-Haystack", cat: "Evals", def: "Synthetic recall test inserting a hidden fact inside giant contexts at every depth.", mod: "long-context" },
  { term: "NVLink", cat: "Systems", def: "Ultra-fast intra-node GPU-to-GPU interconnect essential for Tensor Parallelism.", mod: "systems" },
  { term: "Online Softmax", cat: "Systems", def: "Single-pass running-max rescaling trick powering FlashAttention SRAM tiling.", mod: "systems" },
  { term: "ORM / PRM", cat: "Reasoning", def: "Outcome vs Process Reward Model — grading only final answer vs every reasoning step.", mod: "reasoning" },
  { term: "Overtraining", cat: "Scaling", def: "Training past Chinchilla's 20N tokens so smaller models stay cheap during serving.", mod: "scaling-post" },
  { term: "PagedAttention", cat: "Serving", def: "OS-style non-contiguous paging of KV cache blocks eliminating fragmentation waste.", mod: "systems" },
  { term: "pass@k", cat: "Evals", def: "Probability at least one of k sampled completions passes deterministic verification.", mod: "reasoning" },
  { term: "Patchify", cat: "Multimodal", def: "Slicing images/videos into square/cubic patches projected linearly into Transformer tokens.", mod: "vision-vlm" },
  { term: "Perplexity", cat: "Evals", def: "exp(cross-entropy loss) — lower means less surprise predicting the next token.", mod: "scaling-post" },
  { term: "Pipeline Parallelism", cat: "Systems", def: "Splits sequential Transformer layers across nodes/GPUs with micro-batch pipelining.", mod: "systems" },
  { term: "Polysemanticity", cat: "Interp", def: "When a single neuron fires for multiple unrelated concepts due to superposition.", mod: "evals-interp" },
  { term: "Post-Norm vs Pre-Norm", cat: "Core LLM", def: "Normalizing inside residual branches (Pre-Norm) preserves clean gradient highways.", mod: "transformer" },
  { term: "Prefill vs Decode", cat: "Serving", def: "Parallel compute-bound prompt ingestion vs sequential memory-bound token generation.", mod: "decoding" },
  { term: "Prefix Caching", cat: "Serving", def: "Reusing computed KV-cache blocks across requests sharing the same system prompt/tools.", mod: "agents-mcp" },
  { term: "Prompt Injection", cat: "Safety", def: "Untrusted data hijacking model instructions because both live in the same token stream.", mod: "agents-mcp" },
  { term: "QLoRA", cat: "Quantization", def: "LoRA adapters trained on top of a 4-bit NormalFloat frozen base model.", mod: "scaling-post" },
  { term: "ReAct", cat: "Agents", def: "Interleaving Reason + Act tool calls + Observation loops until task completion.", mod: "agents-mcp" },
  { term: "Recall@K", cat: "RAG", def: "Fraction of queries where the needed source document appears within the top K retrieved.", mod: "rag-vectors" },
  { term: "Residual Stream", cat: "Core LLM", def: "Shared vector highway every attention and MLP block reads from and writes deltas into.", mod: "transformer" },
  { term: "Ridge Point", cat: "Systems", def: "Peak FLOPs / HBM bandwidth ratio defining where kernels flip from memory-bound to compute-bound.", mod: "systems" },
  { term: "Ring Attention", cat: "Long Context", def: "Distributes one giant sequence across GPUs passing K/V blocks asynchronously around a ring.", mod: "long-context" },
  { term: "RLVR", cat: "Reasoning", def: "RL with Verifiable Rewards — math/code test suites replace fuzzy preference judges.", mod: "reasoning" },
  { term: "RMSNorm", cat: "Core LLM", def: "Root-mean-square normalization dropping mean-centering for faster, simpler stability.", mod: "transformer" },
  { term: "RoPE", cat: "Core LLM", def: "Rotary Position Embedding encoding relative distance (m − n) as Q/K rotation angle differences.", mod: "transformer" },
  { term: "Router Collapse", cat: "MoE", def: "Failure where an MoE router sends nearly all tokens to a handful of experts.", mod: "moe" },
  { term: "RRF", cat: "RAG", def: "Reciprocal Rank Fusion — merges multiple ranked lists using 1/(k+rank) with no score tuning.", mod: "rag-vectors" },
  { term: "RVQ", cat: "Audio", def: "Residual Vector Quantization turning continuous audio waveforms into discrete LLM-ready token layers.", mod: "audio-video" },
  { term: "SAE", cat: "Interp", def: "Sparse Autoencoder decomposing polysemantic activations into human-interpretable concepts.", mod: "evals-interp" },
  { term: "SFT", cat: "Alignment", def: "Supervised Fine-Tuning on curated instruction/response pairs after pretraining.", mod: "scaling-post" },
  { term: "SigLIP", cat: "Multimodal", def: "CLIP variant replacing global softmax with pairwise sigmoid loss — scales better at huge batches.", mod: "vision-vlm" },
  { term: "Sliding Window Attn", cat: "Long Context", def: "Caps attention to the last W tokens per layer for bounded memory.", mod: "long-context" },
  { term: "SmoothQuant", cat: "Quantization", def: "Migrates activation outlier scales into weights so W8A8 INT8 works smoothly.", mod: "quantization" },
  { term: "Speculative Decoding", cat: "Serving", def: "Small draft model proposes K tokens; large model verifies all K in one parallel pass.", mod: "systems" },
  { term: "SRAM", cat: "Systems", def: "Tiny ultra-fast on-chip GPU cache used by FlashAttention tiling kernels.", mod: "systems" },
  { term: "Superposition", cat: "Interp", def: "Packing more sparse concepts than vector dimensions inside neural representations.", mod: "evals-interp" },
  { term: "SwiGLU", cat: "Core LLM", def: "Gated MLP multiplying SiLU(xW_gate) with xW_up before projecting back down.", mod: "transformer" },
  { term: "Temperature", cat: "Decoding", def: "Divides logits before softmax: low sharpens peak, high flattens distribution.", mod: "decoding" },
  { term: "Tensor Parallelism", cat: "Systems", def: "Splits individual linear weight matrices across GPUs inside an NVLink node.", mod: "systems" },
  { term: "Test-Time Compute", cat: "Reasoning", def: "Spending more inference tokens/search to boost accuracy on harder problems.", mod: "reasoning" },
  { term: "Token Merging", cat: "Multimodal", def: "Merging adjacent 2×2 ViT patch tokens to slash VLM prefill & KV cache by 4×.", mod: "vision-vlm" },
  { term: "Top-P (Nucleus)", cat: "Decoding", def: "Dynamically keeps the smallest set of top tokens whose probabilities sum to P.", mod: "decoding" },
  { term: "TTFT / TPOT", cat: "Serving", def: "Time To First Token (prefill latency) and Time Per Output Token (decode smoothness).", mod: "decoding" },
  { term: "VAE (3D Causal)", cat: "Diffusion", def: "Compresses images/videos spatially (and temporally) into compact latent tensors.", mod: "audio-video" },
  { term: "VLM", cat: "Multimodal", def: "Vision-Language Model linking vision tower -> projector -> LLM backbone.", mod: "vision-vlm" },
  { term: "YaRN", cat: "Long Context", def: "Frequency-aware RoPE extension enabling 4k -> 128k+ context with minimal retraining.", mod: "long-context" },
  { term: "ZeRO (1/2/3)", cat: "Systems", def: "Progressively shards optimizer states, gradients, and parameters across GPUs.", mod: "systems" }
];

window.AI_LAB_EXTRA_PAPERS = [
  { id: "paper-gpt3", year: "2020", title: "Language Models are Few-Shot Learners (GPT-3)", venue: "Brown et al.", takeaway: "Demonstrated emergent in-context learning from pure scale without task fine-tuning." },
  { id: "paper-rag", year: "2020", title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP", venue: "Lewis et al.", takeaway: "Paired parametric LLM memory with non-parametric retrievers for grounded generation." },
  { id: "paper-instructgpt", year: "2022", title: "Training Language Models to Follow Instructions (InstructGPT)", venue: "Ouyang et al.", takeaway: "Established the SFT -> Reward Model -> PPO (RLHF) alignment pipeline." },
  { id: "paper-flash2", year: "2023", title: "FlashAttention-2: Faster Attention with Better Parallelism", venue: "Dao", takeaway: "Improved warp partitioning and non-matmul FLOP reduction to hit ~2× faster attention." },
  { id: "paper-gqa", year: "2023", title: "GQA: Training Generalized Multi-Query Transformer Models", venue: "Ainslie et al.", takeaway: "Interpolated between MHA and MQA to shrink KV cache with near-MHA quality." },
  { id: "paper-qlora", year: "2023", title: "QLoRA: Efficient Finetuning of Quantized LLMs", venue: "Dettmers et al.", takeaway: "4-bit NF4 base + double quantization enabled fine-tuning 65B models on one 48GB GPU." },
  { id: "paper-awq", year: "2023", title: "AWQ: Activation-aware Weight Quantization", venue: "Lin et al.", takeaway: "Preserved salient weight channels identified via activation magnitudes for sharp INT4 LLMs." },
  { id: "paper-gptq", year: "2022", title: "GPTQ: Accurate Post-Training Quantization for GPT", venue: "Frantar et al.", takeaway: "Second-order Hessian layer-wise quantization compressed 175B models to 3–4 bits." },
  { id: "paper-smoothquant", year: "2022", title: "SmoothQuant: Accurate Post-Training Quantization", venue: "Xiao et al.", takeaway: "Migrated activation outlier difficulty into weights to enable accurate W8A8 INT8." },
  { id: "paper-react", year: "2022", title: "ReAct: Synergizing Reasoning and Acting in Language Models", venue: "Yao et al.", takeaway: "Interleaved thought traces with grounded tool actions to curb hallucinated planning." },
  { id: "paper-llava", year: "2023", title: "Visual Instruction Tuning (LLaVA)", venue: "Liu et al.", takeaway: "Proved a simple CLIP -> projector -> LLM pipeline unlocks strong multimodal chat." },
  { id: "paper-siglip", year: "2023", title: "Sigmoid Loss for Language Image Pre-Training (SigLIP)", venue: "Zhai et al.", takeaway: "Swapped softmax normalization for pairwise sigmoid loss, improving large-batch vision training." },
  { id: "paper-whisper", year: "2022", title: "Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)", venue: "Radford et al.", takeaway: "Scaled encoder-decoder ASR on 680k hours of multilingual web audio." },
  { id: "paper-mamba", year: "2023", title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", venue: "Gu & Dao", takeaway: "Input-dependent SSM gates matched Transformers at linear compute & O(1) decode state." },
  { id: "paper-yarn", year: "2023", title: "YaRN: Efficient Context Window Extension of Large Language Models", venue: "Peng et al.", takeaway: "Frequency-banded RoPE scaling jumped context length 16× with minimal fine-tuning." },
  { id: "paper-ring", year: "2023", title: "Ring Attention with Blockwise Transformers", venue: "Liu et al.", takeaway: "Passed K/V blocks around a GPU ring to train near-infinite sequence lengths." },
  { id: "paper-flow", year: "2022", title: "Flow Matching for Generative Modeling", venue: "Lipman et al.", takeaway: "Learned straight ODE velocity paths replacing curved DDPM schedules." },
  { id: "paper-sd3", year: "2024", title: "Scaling Rectified Flow Transformers for High-Res Image Synthesis (SD3)", venue: "Esser et al.", takeaway: "Combined MMDiT dual-stream attention with rectified flow matching." },
  { id: "paper-mixtral", year: "2024", title: "Mixtral of Experts", venue: "Jiang et al.", takeaway: "Popularized open sparse Top-2 MoE LLMs delivering strong quality at lower active FLOPs." },
  { id: "paper-deepseekv3", year: "2024", title: "DeepSeek-V3 Technical Report", venue: "DeepSeek-AI", takeaway: "Combined MLA, fine-grained 256-expert aux-loss-free MoE, FP8 training, and DualPipe." },
  { id: "paper-llama3", year: "2024", title: "The Llama 3 Herd of Models", venue: "Meta AI", takeaway: "Blueprint for overtrained dense GQA LLMs (8B/70B/405B) across 15T+ tokens." },
  { id: "paper-induction", year: "2022", title: "In-context Learning and Induction Heads", venue: "Olsson et al.", takeaway: "Identified the two-layer attention circuit driving emergent in-context learning." },
  { id: "paper-sae", year: "2023", title: "Towards Monosemanticity: Decomposing Language Models (SAEs)", venue: "Anthropic", takeaway: "Sparse autoencoders unpacked polysemantic neurons into crisp human-readable features." },
  { id: "paper-swebench", year: "2023", title: "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?", venue: "Jimenez et al.", takeaway: "Replaced toy puzzles with real repo-level engineering tasks graded by real test suites." }
];

window.AI_LAB_CORE_EXTRAS = {
  attention: {
    walkthrough: [
      "Project input x [B, T, d] with W_q, W_k, W_v into Q, K, V and reshape into H parallel heads [B, H, T, d_k].",
      "Compute pairwise compatibility scores Q @ Kᵀ / √d_k yielding [B, H, T, T].",
      "Apply causal upper-triangle −∞ mask for decoder LLMs (skip for bidirectional encoders / ViT).",
      "Run softmax along the last axis so every query row sums to 100%, then multiply by V.",
      "Concatenate heads back to [B, T, d] and apply output projection W_o before adding to the residual stream."
    ],
    gotchas: [
      "Forget dividing by √d_k and softmax saturates instantly during training, causing vanishing gradients.",
      "Always pass is_causal=True to PyTorch SDPA / FlashAttention so fast fused kernels kick in instead of materializing a giant float mask."
    ],
    qa: [
      { q: "Why does self-attention need a final W_o output projection?", a: "Concatenated heads live in independent subspaces; W_o mixes signals across heads back into the shared residual stream basis." },
      { q: "If sequence length doubles, how much more memory does naive attention take?", a: "4× more, because the [T, T] score matrix grows quadratically (O(T²))." }
    ]
  },
  transformer: {
    walkthrough: [
      "Normalize input x with RMSNorm (no mean subtraction, no bias).",
      "Run Grouped-Query Attention with RoPE applied ONLY to Q and K (never to V).",
      "Add the attention delta back onto the untouched residual stream.",
      "Normalize again with RMSNorm, run SwiGLU MLP (gate, up, elementwise multiply, down), and add back onto the residual stream."
    ],
    gotchas: [
      "Applying RoPE to V corrupts value magnitudes/directions and breaks KV-cache semantics.",
      "Post-Norm stacks over ~32 layers routinely diverge without tricky learning-rate warmup; Pre-Norm stays rock solid."
    ],
    qa: [
      { q: "Where do roughly two-thirds of parameters sit in a dense 8B/70B LLM?", a: "Inside the SwiGLU MLP matrices (W_gate, W_up, W_down), not inside attention projections." },
      { q: "Why can Llama-3.1 extend RoPE base from 10k to 500k?", a: "A larger base slows down low-frequency rotation pairs so distant tokens stay distinguishable across 128k contexts." }
    ]
  },
  tokenization: {
    walkthrough: [
      "Normalize text and apply regex pre-tokenization (separates words, contractions, digits, punctuation).",
      "Convert chunks to UTF-8 bytes so any character on Earth has a valid base token.",
      "Iteratively merge the single most frequent adjacent token pair using the learned merge table.",
      "Map final subword pieces to integer IDs and pad/pack into fixed training sequences."
    ],
    gotchas: [
      "Different models tokenize numbers differently (single-digit vs 3-digit chunks), wildly altering arithmetic performance.",
      "Leading spaces change token IDs ('cat' vs ' cat'), which explains weird prompt-boundary bugs."
    ],
    qa: [
      { q: "Why does growing vocab from 32k to 128k speed up decoding?", a: "Each token carries more characters, so generating the same paragraph takes fewer forward passes." },
      { q: "Why can't LLMs reliably count the 'r's in 'strawberry'?", a: "BPE merges subwords into opaque IDs; the model does not natively see individual character positions inside a token." }
    ]
  },
  decoding: {
    walkthrough: [
      "Prefill pass: run the entire prompt [B, T_prompt] through all layers in parallel, populating K/V cache.",
      "Extract final position logits [B, V], divide by temperature T, filter by Top-K / Top-P / Min-P.",
      "Sample next token ID and feed just that single [B, 1] token back in, reading cached K/V plus appending its new K/V.",
      "Stop on EOS token, stop sequence, or max_tokens budget."
    ],
    gotchas: [
      "Setting temperature=0 with floating-point GPU matmuls is still not 100% bit-deterministic across different batch sizes due to parallel reduction order.",
      "Unbounded long outputs + large batch sizes trigger KV-cache OOMs long before model weights fill the GPU."
    ],
    qa: [
      { q: "What is TTFT vs TPOT?", a: "TTFT (Time To First Token) measures prefill speed; TPOT (Time Per Output Token) measures decode streaming smoothness." },
      { q: "Why does DeepSeek MLA beat standard GQA on KV cache?", a: "It caches one compressed shared latent vector (512d) + tiny RoPE key (64d) per layer instead of separate full K and V heads." }
    ]
  },
  "scaling-post": {
    walkthrough: [
      "Stage 1 (Pretraining): next-token prediction on trillions of deduplicated web, code, and synthetic tokens.",
      "Stage 2 (SFT / LoRA): supervised fine-tuning on curated chat/instruction/tool-use demonstrations.",
      "Stage 3 (Preference / RL): DPO on chosen/rejected pairs or GRPO/RLVR on verifiable reasoning tasks."
    ],
    gotchas: [
      "Data quality beats raw dataset size — duplicate boilerplate and toxic/low-signal crawls stall loss curves rapidly.",
      "Forgetting to set a low learning rate in DPO collapses the model into degenerate repetitive praise within 1 epoch."
    ],
    qa: [
      { q: "Why is LoRA merged with zero latency overhead at serving time?", a: "Because W_merged = W₀ + (α/r)·B·A has the exact same matrix shape as W₀, so no extra runtime ops remain." },
      { q: "Why does Meta train Llama-3.1-8B on 15T tokens when Chinchilla suggests ~160B?", a: "To optimize total serving cost over billions of inference queries, not just single-run training loss." }
    ]
  },
  systems: {
    walkthrough: [
      "Profile whether your job is memory-bound (decode, small batch) or compute-bound (prefill, large training batch).",
      "Enable FlashAttention + bf16/fp8 + KV prefix caching before touching complex custom CUDA.",
      "Choose parallelism: DDP (model fits 1 GPU) -> FSDP/ZeRO-3 (training exceeds 1 GPU) -> TP inside NVLink nodes for ultra-low-latency serving."
    ],
    gotchas: [
      "Running Tensor Parallelism across slow Ethernet/cross-node links kills throughput — keep TP strictly inside fast NVLink nodes.",
      "Static batching waits for the longest prompt in a batch to finish; always serve with continuous iteration-level batching (vLLM / SGLang)."
    ],
    qa: [
      { q: "Why does FlashAttention stay mathematically exact?", a: "Online softmax rescales running numerator and denominator incrementally whenever a tile produces a new row maximum." },
      { q: "What breaks speculative decoding speedups?", a: "Low acceptance rate (draft model too weak or high sampling temperature) — wasted verification steps cancel parallel gains." }
    ]
  },
  "vision-vlm": {
    walkthrough: [
      "Resize/tile image into patches of size P×P (e.g. 14×14) via strided Conv2d projection.",
      "Add 2D positional embeddings and run through ViT encoder layers (bidirectional attention).",
      "Project visual tokens into the LLM embedding dimension via a lightweight MLP/merger (often 2×2 token merge).",
      "Interleave visual tokens directly with text tokens inside the LLM decoder."
    ],
    gotchas: [
      "Downscaling high-res screenshots to 224×224 destroys small UI text and chart labels — use dynamic high-res tiling (Qwen-VL / LLaVA-NeXT style).",
      "Freezing the vision encoder too aggressively degrades OCR and fine spatial reasoning."
    ],
    qa: [
      { q: "Why does SigLIP scale to giant batches better than original CLIP?", a: "Pairwise sigmoid loss evaluates each image-text pair independently instead of computing a global cross-batch softmax normalizer." },
      { q: "Why merge 2×2 adjacent visual patches before the LLM?", a: "It cuts visual token count 4×, shrinking both prefill FLOPs and KV-cache memory drastically." }
    ]
  },
  diffusion: {
    walkthrough: [
      "Encode image x₀ into compact VAE latent z₀ (8× smaller spatially).",
      "Sample timestep t and noise ε, form noisy latent zₜ = (1−t)·z₀ + t·ε (Flow Matching).",
      "Train a Diffusion Transformer (DiT) conditioned on t + text embeddings via adaLN-Zero to predict velocity v = ε − z₀.",
      "At inference: start at pure noise z₁ and integrate backward with an ODE solver + CFG guidance, then VAE-decode to pixels."
    ],
    gotchas: [
      "High CFG scale (>7–10) boosts prompt matching but over-saturates colors and burns out fine textures.",
      "Standard text tokenizers inside weak prompt encoders struggle with exact spelling inside generated images — modern stacks pair T5/LLM encoders."
    ],
    qa: [
      { q: "Why does Flow Matching require far fewer sampling steps than classic DDPM?", a: "Straight linear interpolation paths have low curvature, letting fast ODE solvers take big steps accurately." },
      { q: "What problem does the VAE solve in Stable Diffusion / FLUX?", a: "Moving diffusion into compressed latent space cuts attention sequence length and compute by roughly 64×." }
    ]
  }
};
