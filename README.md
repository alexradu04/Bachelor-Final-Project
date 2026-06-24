# BEP Release Bundle

This folder contains the minimal reproducible code for the final semantic analysis and extension figures.

## Contents

- `data.csv`: the input dataset used by the analysis scripts
- `analysis/run_semantic_analysis.py`: main thesis analysis pipeline
- `analysis/run_extension_figures.py`: extension tables and figures built from the semantic outputs
- `requirements.txt`: pinned Python dependencies

## Run

1. Create and activate a Python environment.
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the main analysis:

```powershell
python analysis/run_semantic_analysis.py
```

4. Generate the extension figures and tables:

```powershell
python analysis/run_extension_figures.py
```

Outputs are written under `outputs/semantic/`.

The first run may download Hugging Face models and cache them in `.cache/huggingface/`.
