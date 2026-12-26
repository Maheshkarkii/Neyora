# Custom Transformer Research

This directory is strictly isolated from the production backend (`backend/`) and production AI4Bharat IndicTrans2 integration.

Use this workspace for:
- Experimental custom Transformer architectures
- Tokenization and preprocessing prototypes
- Training/evaluation notebooks and scripts
- Ablation notes and benchmarks

Do not import modules from `research/` into `backend/`. Model checkpoints and raw datasets should remain git-ignored (`checkpoints/`, `data/`).
