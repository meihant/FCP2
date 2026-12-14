# FCP2

Compare extraction precision and recall between the 4B-to-9B baseline and Microsoft GraphRAG.

## Installation

```bash
git clone https://github.com/meihant/FCP2.git
cd FCP2
export FCP2_WORK_DIR=/path/to/work
export HF_HOME="$FCP2_WORK_DIR/cache/huggingface" CONDA_PKGS_DIRS="$FCP2_WORK_DIR/cache/conda"
conda create -p "$FCP2_WORK_DIR/envs/fcp2" python=3.11 pip -y
conda activate "$FCP2_WORK_DIR/envs/fcp2"
pip install graphrag==2.7.0 ragas==0.3.9 langchain-openai==0.3.35 langchain-core==0.3.79 'openai>=1.109.1,<3'
```

## Run

Start the model APIs first: Qwen3.5-4B, Qwen3.5-9B and DeepSeek-V4-Pro use localhost ports 8001, 8002 and 8003 by default.
`DATA` contains `sources.json`, `chunks.json` and their SHA256 hashes in `manifest.json`.

```bash
python baseline/inference.py --data-dir DATA --output-dir OUTPUT
python graphrag/inference.py --data-dir DATA --output-dir OUTPUT
python pipeline.py compare --data-dir DATA --output-dir OUTPUT --comparison-dir COMPARISON
```

GraphRAG allows up to 16K output tokens per call. Only jointly successful samples are compared. Results: `COMPARISON/summary.json`. See `--help` for options.
