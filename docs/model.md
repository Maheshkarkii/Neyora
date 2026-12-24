# IndicTrans2 Model Setup

Neyora uses two separate **AI4Bharat IndicTrans2 distilled (200M)** checkpoints for bidirectional English ↔ Nepali translation. One checkpoint does **not** cover both directions.

## Selected Models

| Direction | Source → Target | Hugging Face Repository | Local Directory | License | Access | Size (safetensors only) |
| --- | --- | --- | --- | --- | --- | --- |
| English → Nepali | `eng_Latn` → `npi_Deva` | [`ai4bharat/indictrans2-en-indic-dist-200M`](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M) | `backend/models/indictrans2/en-indic/` | MIT | Gated (`auto`) | ~1.03 GB (`1,055.3 MB`) |
| Nepali → English | `npi_Deva` → `eng_Latn` | [`ai4bharat/indictrans2-indic-en-dist-200M`](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M) | `backend/models/indictrans2/indic-en/` | MIT | Gated (`auto`) | ~0.86 GB (`878.8 MB`) |

- **Official documentation / code:** [AI4Bharat/IndicTrans2](https://github.com/AI4Bharat/IndicTrans2)
- **Preprocessing toolkit (for future inference stage):** [IndicTransToolkit](https://github.com/VarunGumma/IndicTransToolkit)
- **Why distilled 200M checkpoints:** Smaller download (~1.89 GB combined vs. much larger 1B base models), lower RAM usage, and faster local inference while maintaining strong translation quality across English and Nepali.
- **Weight format note:** Each repository hosts both `model.safetensors` and `pytorch_model.bin`. Downloading only `model.safetensors` (default in `scripts/download_indictrans2.py`) saves ~1.87 GB of redundant disk space (`~1.89 GB` total instead of `~3.76 GB`).

## Language Codes (FLORES-200)

| Language | Script | Code |
| --- | --- | --- |
| English | Latin | `eng_Latn` |
| Nepali | Devanagari | `npi_Deva` |

## Prerequisites Before Downloading

Both repositories are **MIT-licensed** and publicly listed, but Hugging Face marks them as **gated (`auto`)**:

1. Create or sign in to a free Hugging Face account.
2. Visit both model pages and accept the access terms:
   - `https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M`
   - `https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M`
3. Create a **Read** access token in Hugging Face settings (`Settings → Access Tokens`). Never commit or hardcode tokens in the repo.
4. Authenticate locally (either option works):

```powershell
# Option A: Environment variable for the current terminal session
$env:HF_TOKEN = "<your_read_token>"

# Option B: Install Hugging Face CLI and login once
pip install huggingface_hub
huggingface-cli login
```

## Download Instructions

### Option 1: Using the Neyora setup script (recommended)

```powershell
cd "C:\Users\Mahesh Karki\Downloads\neyora"
pip install huggingface_hub
python scripts/download_indictrans2.py
```

Optional flags:
- Download one direction only: `python scripts/download_indictrans2.py --direction en-indic` or `--direction indic-en`
- Also fetch redundant `pytorch_model.bin`: `python scripts/download_indictrans2.py --include-pytorch-bin`
- Verify local files without downloading: `python scripts/download_indictrans2.py --verify`

### Option 2: Direct `huggingface-cli` commands

```powershell
huggingface-cli download ai4bharat/indictrans2-en-indic-dist-200M `
  --local-dir backend/models/indictrans2/en-indic `
  --exclude "pytorch_model.bin"

huggingface-cli download ai4bharat/indictrans2-indic-en-dist-200M `
  --local-dir backend/models/indictrans2/indic-en `
  --exclude "pytorch_model.bin"
```

*(In `huggingface_hub` v1+, `hf download` may also be used as the replacement for `huggingface-cli download`.)*

## Directory Layout & Git Exclusion

```text
backend/
  models/
    indictrans2/
      en-indic/   # English -> Nepali checkpoint (ignored by Git except .gitkeep)
      indic-en/   # Nepali -> English checkpoint (ignored by Git except .gitkeep)
```

Note: `backend/models/` holds local ML model artifacts and is separate from `backend/app/models/`, which holds FastAPI/Pydantic schemas. Both root `.gitignore` and `backend/.gitignore` exclude everything inside `backend/models/indictrans2/*/*` except `.gitkeep`.

## Hardware, Memory & Compatibility Considerations

Observed local machine profile (Stage 3 check):
- **RAM:** 15.7 GB (sufficient for CPU inference of both distilled 200M checkpoints; keep only what is needed in memory).
- **Free disk (`C:`):** ~89.8 GB (well above the ~1.89 GB safetensors download).
- **GPU:** No NVIDIA GPU detected (`nvidia-smi` not found) → CPU inference by default.

Important considerations for Stage 4 (inference implementation):
- **CPU precision:** Use `torch.float32` on CPU. Model card snippets often show `torch_dtype=torch.float16` and `attn_implementation="flash_attention_2"`, which target CUDA GPUs and should be omitted on CPU-only machines.
- **Expected memory:** Roughly ~1–2 GB RAM per loaded 200M model in FP32 plus runtime overhead; lazy-loading or loading both models comfortably fits in 15.7 GB RAM.
- **Inference latency:** CPU inference will be slower than GPU (often seconds per sentence depending on sequence length and `num_beams`).
- **Python 3.13 on Windows:** This machine runs Python `3.13.13`. Before installing Stage 4 inference libraries (`torch`, `transformers`, `IndicTransToolkit`, `sentencepiece`, `sacremoses`, `indic-nlp-library`), verify prebuilt Windows wheel availability—if any dependency fails to build on Python 3.13, use a Python `3.11` or `3.12` virtual environment for the backend.
- **Remote code execution:** Loading IndicTrans2 checkpoints in `transformers` requires `trust_remote_code=True` because each repository ships custom modeling and tokenization scripts (`configuration_indictrans.py`, `modeling_indictrans.py`, `tokenization_indictrans.py`).

## Verifying Downloaded Model Files

Run:

```powershell
python scripts/download_indictrans2.py --verify
```

Expected required files per directory:

**`backend/models/indictrans2/en-indic/`**
- `config.json`
- `generation_config.json`
- `configuration_indictrans.py`
- `modeling_indictrans.py`
- `tokenization_indictrans.py`
- `tokenizer_config.json`
- `special_tokens_map.json`
- `dict.SRC.json`
- `dict.TGT.json`
- `model.SRC`
- `model.TGT`
- `model.safetensors` (~1,047.5 MB)

**`backend/models/indictrans2/indic-en/`**
- `config.json`
- `generation_config.json`
- `configuration_indictrans.py`
- `modeling_indictrans.py`
- `tokenization_indictrans.py`
- `tokenizer_config.json`
- `dict.SRC.json`
- `dict.TGT.json`
- `model.SRC`
- `model.TGT`
- `model.safetensors` (~871.0 MB)
