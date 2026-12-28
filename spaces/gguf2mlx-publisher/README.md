---
title: gguf2mlx Publisher
emoji: 🔄
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
license: apache-2.0
hf_oauth: true
hf_oauth_scopes:
  - read-repos
  - write-repos
short_description: Convert Hugging Face GGUF models to MLX with preserve mode
---

# gguf2mlx Publisher Space

Convert a hosted GGUF model on Hugging Face into an MLX-LM safetensors
repository directly from your browser using **Hugging Face OAuth**.

- **Defaults to `--quant-source preserve`**: re-expresses GGUF affine blocks
  (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) on MLX's
  32-value grid using NumPy only — no Apple Silicon runner required and no
  second quantization pass.
- **Upfront preflight gating**: validates repo IDs, split-GGUF shard
  completeness, non-affine quantization tags (`IQ*`, `Q2_K`, `Q3_K`), and total
  file size before downloading any weights.
- **Safe by default**: new destination repositories are created **private**,
  and **Dry Run** lets you inspect provenance and files before publishing.

## Deploying this Space

```bash
huggingface-cli upload <your-user>/gguf2mlx-publisher spaces/gguf2mlx-publisher --repo-type space
```

Optional Space environment variables:
- `GGUF2MLX_SPACE_MAX_BYTES`: override the default `4.5 GiB` source GGUF size
  cap (useful if you upgrade the Space hardware beyond `cpu-basic`).
