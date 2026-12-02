# FCP2

**Start models → Entity extraction → Triple extraction → Evaluation**

[Open the notebook](FCP2.ipynb) to extract entities and factual triples from one passage, then evaluate factual precision and context recall with DeepSeek-V4-Pro + Ragas.

## Setup

Requires Linux, allocated NVIDIA GPUs, and [conda / Miniforge](https://github.com/conda-forge/miniforge#install) initialized under work storage. The notebook starts the models; you do not need to start services manually.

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
conda create -p "$FCP2_WORK_DIR/envs/fcp2-vllm" -c conda-forge python=3.12 pip -y
conda run -p "$FCP2_WORK_DIR/envs/fcp2-vllm" python -m pip install "vllm==0.22.0"
conda create -p "$FCP2_WORK_DIR/envs/fcp2" -c conda-forge python=3.11 pip jupyterlab -y
conda activate "$FCP2_WORK_DIR/envs/fcp2"
python -m pip install "ragas==0.3.9" "langchain-openai==0.3.35" "langchain-core==0.3.79" "openai>=1.109.1,<3"
jupyter lab FCP2.ipynb
```

## Use

1. Open **Start models** and set existing model paths, GPU IDs and DeepSeek parallel sizes.
2. Replace `SOURCE` with your text, or use the included NASD example.
3. Use the Python kernel from the `fcp2` environment and run all cells. Each model starts and passes a readiness check before use; the previous model is stopped to free GPU memory.

All three models run locally. Qwen3.5-4B and Qwen3.5-9B use one sufficiently large GPU at a time. DeepSeek-V4-Pro needs a large GPU allocation; see its [deployment recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Pro).

Single-node default: TP8 / PP1. For an existing Slurm allocation of 4 nodes × 4 GPUs, run Jupyter on the first GPU node and use TP8 / PP2 with `JUDGE_NODES = 4`. Set the inter-node `NETWORK_INTERFACE` (e.g. `hsn0`) and your site's NCCL environment. Nodes must share the work directory and conda environments. The notebook launches workers with `srun`; it does not request a GPU allocation.

Downloads, caches and logs stay under `FCP2_WORK_DIR`. Use local model paths to reuse existing weights. Logs: `logs/fcp2/`; call `stop_models()` if you stop the notebook early.

Evaluation matches the latest 6,000-passage protocol: Ragas 0.3.9 `FactualCorrectness(mode="precision", atomicity="high", coverage="high")` and `LLMContextRecall`. Precision checks extracted claims against the source; recall checks source statements against the extracted triples. Native prompts are retained, with the JSON parsing repair. These are extraction metrics, not QA accuracy.
