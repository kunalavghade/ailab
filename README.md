# AI Lab

Interactive research studio for modern AI: **LLMs / GPT**, **Vision Transformers & VLMs**, **Diffusion & Flow Matching**, **Scaling & Post-Training**, and **Frontier Inference Systems**.

## Features

- **Narrated Animated Walkthroughs** — every module and the Architecture Studio includes a built-in video-style explainer player with synced animated canvas visuals, Web Speech narration, captions, timeline scrubber, speed control, and voice picker.
- **Architecture 3D Studio (`00`)** — clickable end-to-end LLM forward-pass pipeline with auto-play, interactive drag-to-rotate **3D Multi-Head Attention Tensor Stack** (`[H, T, T]` with causal slicing), and interactive **3D RoPE Vector Rotation Helix**.
- **Real Model Specs (`M`)** — live VRAM, KV-cache, and H100 estimates using verified published specs for Llama 3.1 (8B / 70B / 405B), Qwen3-8B, DeepSeek-V3 (671B MoE + MLA), CLIP ViT-L/14, and FLUX.1 12B DiT.
- **8 Interactive Modules** — Attention Heatmap, Decoder/RoPE/Parameter Calculator, Live BPE Trainer, Live Sampler + KV Cache, Chinchilla + LoRA Calculator, GPU Roofline Estimator, ViT Patch-Token Grid, Diffusion & Flow Matching Noise Visualizer.
- **Paper Shelf (`P`)** — 12 foundational modern AI papers with persistent read status.

## Run locally

Open `index.html` directly in a browser, or run:

```bash
python3 -m http.server 8000
```
