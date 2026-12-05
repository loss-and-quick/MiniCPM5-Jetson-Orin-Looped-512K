# Models Directory

All model weights, GGUF/LCO checkpoints, compiled engines, and adapter binaries under `models/` are **gitignored** (see [`.gitignore`](../.gitignore)).

Per hard project constraints, **all model weights live exclusively on the Jetson Orin Nano Super NVMe SSD** under `/home/nvidia/llm-workspace/models/` (never downloaded to the Windows PC).

## Official OpenBMB Checkpoints (Jetson NVMe Layout)

```text
/home/nvidia/llm-workspace/models/minicpm5-15b-a2.5b/
├── meta/
│   ├── config.json
│   ├── generation_config.json
│   ├── chat_template.jinja
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── lco/
│   └── MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf   # 9.187 GB — Official Q4_K_M LCO repacked + built-in expert predictor (openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF)
├── gguf/
│   ├── MiniCPM5-15B-A2.5B-Q4_K_M.gguf       # 9.116 GB — Official standard Q4_K_M GGUF (openbmb/MiniCPM5-15B-A2.5B-GGUF)
│   └── MiniCPM5-15B-A2.5B-Q8_0.gguf         # 15.972 GB — Official standard Q8_0 GGUF (openbmb/MiniCPM5-15B-A2.5B-GGUF)
├── dspark/
│   └── MiniCPM5-15B-A2.5B-DSpark.gguf       # 0.862 GB — Official DSpark speculative draft model (openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF)
├── deltas/                                  # Phase 5: Reversible weight-space programming delta patches (pristine base weights NEVER mutated)
└── looped_adapters/                         # Phase 4: Trained Gated Workspace Looped Adapters for MiniCPM5-15B-A2.5B
```

## Precision Policy
- **Preferred:** 8-bit (`Q8_0` / `INT8`) wherever viable.
- **Hard Quality Floor:** 4-bit (`Q4_K_M` / `Q4_K_M-LCO` / `INT4`). Sub-4-bit (`IQ3`/`IQ2`/`IQ1`) is never shipped as the final solution.
