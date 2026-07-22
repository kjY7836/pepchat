# PepInstruction (data release)

Instruction-style data for peptide and protein sequence tasks, released to support our paper. This repository includes JSON splits and evaluation scripts used in the experiments.

## Data layout

| Location | Contents |
|----------|----------|
| `code/dataset/` | `train.json`, `val.json`, `test.json` — main splits |
| `code/zero-shot/` | Zero-shot task JSON and `peptides_filtered.csv` |
| `code/design/` | `test_design.json` |
| `code/optimization/` | `optimize_test_reduced.json`, `test_optimize.json` |
| `code/function-prediction/` | `test_function-prediction.json` |
| `code/property-prediction/` | `test_property-prediction.json` |

Each file is a **JSON array** of objects. Typical fields:

- **`instruction`** — task description  
- **`input`** — sequence or context (may be empty)  
- **`output`** — target response  
- **`task`** — task label where applicable (e.g. `function-prediction`)

Load with any JSON parser or `datasets.load_dataset("json", data_files=...)`.

## Optional: code and evaluation

- **`code/requirements.txt`** — pinned environment from our runs; install what you need for your setup (PyTorch, `transformers`, `peft`, etc.).  
- **`code/llama2_newsplit_train.py`** — LoRA fine-tuning on Llama-2; expects `enhanced_train.json` and `val.json` unless you edit paths.  
- **`code/*/test.py`** — per-task evaluation; set model paths and API keys at the top of each script before running.

## Citation

If you use this data, please cite our paper (bibtex to be added when available).

## License

Terms of reuse are set by the authors; include a `LICENSE` in the public release when available.
