# FCP2

Compare the 4B-to-9B baseline, Microsoft GraphRAG and FactTrace (Qwen3.5-9B) with RAGAS.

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

Start Qwen3.5-9B on port 8002 and DeepSeek-V4-Pro on 8003. The baseline also uses Qwen3.5-4B on 8001.
`DATA` contains `sources.json`, `chunks.json` and their SHA256 hashes in `manifest.json`.

```bash
python baseline/inference.py --data-dir DATA --output-dir OUTPUT
python graphrag/inference.py --data-dir DATA --output-dir OUTPUT
python facttrace/inference.py --data-dir DATA --output-dir OUTPUT
python pipeline.py compare --data-dir DATA --output-dir OUTPUT --comparison-dir COMPARISON
```

FactTrace lists entities and predicates independently, builds triples, then revises them. GraphRAG and FactTrace allow 16K output tokens per call.

`COMPARISON/summary.json` reports paired scores. With FactTrace results, `four_way` compares the baseline, GraphRAG relations plus entity descriptions, draft triples and revised triples on shared successful documents.

## RAGAS validation

DeepSeek-V4-Pro judged extraction on 160 FineWeb documents. Scores are means over the 112 documents with valid results for all four methods. GraphRAG scores come from the original run.

| Method | Factual Precision ↑ | Context Recall ↑ | Valid / 160 |
|---|---:|---:|---:|
| Baseline (4B → 9B) | 92.37% | 64.24% | 148 / 160 |
| GraphRAG (Relations + Entity Descriptions) | 84.48% | 56.98% | 124 / 160 |
| FactTrace v1 · Stage 3 (draft) | 95.43% | 67.81% | 144 / 160 |
| FactTrace v1 · Stage 4 (reflection) | 95.08% | 76.66% | 142 / 160 |
