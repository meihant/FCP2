# FCP2

**Text → Entity extraction → Triple extraction → Evaluation**

[Open the notebook](FCP2.ipynb) to extract entities and factual triples from one passage, then evaluate faithfulness and recall with DeepSeek-V4-Pro + Ragas.

## Setup

Requires Git, an initialized [conda / Miniforge](https://github.com/conda-forge/miniforge#install) installation under your work storage, and three running model services (see below).

```bash
export FCP2_WORK_DIR=/path/to/work  # Change this to your work storage.
export CONDA_PKGS_DIRS="$FCP2_WORK_DIR/cache/conda"
export PIP_CACHE_DIR="$FCP2_WORK_DIR/cache/pip"
export HF_HOME="$FCP2_WORK_DIR/cache/huggingface"
export XDG_CACHE_HOME="$FCP2_WORK_DIR/cache/xdg"
export TMPDIR="$FCP2_WORK_DIR/cache/tmp"
mkdir -p "$TMPDIR" "$FCP2_WORK_DIR/envs"
cd "$FCP2_WORK_DIR"
git clone https://github.com/meihant/FCP2.git
cd FCP2
conda create -p "$FCP2_WORK_DIR/envs/fcp2" -c conda-forge python=3.11 pip jupyterlab -y
conda activate "$FCP2_WORK_DIR/envs/fcp2"
python -m pip install "ragas==0.3.9" "langchain-openai==0.3.35" "langchain-core==0.3.79" "openai>=1.109.1,<3"
jupyter lab FCP2.ipynb
```

## Use

1. Configure the three services below through environment variables **before starting Jupyter**, or edit their configuration in the first cell. Model IDs must match the served IDs; triple extraction requires vLLM-compatible `structured_outputs.grammar` support.
2. Replace `SOURCE` with your text, or use the included NASD example.
3. Select the Python kernel from the `fcp2` environment and run all cells.

| Stage | Default model | URL environment variable (default) |
| --- | --- | --- |
| Entity extraction | Qwen/Qwen3.5-4B | `FCP2_ENTITY_BASE_URL` (`http://127.0.0.1:8001/v1`) |
| Triple extraction | Qwen/Qwen3.5-9B | `FCP2_TRIPLE_BASE_URL` (`http://127.0.0.1:8002/v1`) |
| Evaluation | deepseek_v4_pro | `FCP2_JUDGE_BASE_URL` (`http://127.0.0.1:8003/v1`) |

Use the corresponding `FCP2_ENTITY_API_KEY`, `FCP2_TRIPLE_API_KEY`, and `FCP2_JUDGE_API_KEY` for authentication; use the `_MODEL` suffix to override model IDs.

All prompts and code are in the notebook. Setup installs the client only; it does not download or start models. Keep model files, environments and large caches in work storage. Recall is Ragas factual-correctness recall, not QA accuracy.
