# FCP2

[GraphRAG notebook](FCP2_GraphRAG.ipynb): replace the R1+ entity/triple extraction
stages with Microsoft's official `GraphExtractor`. It exports the undirected graph
and `(source, relationship description, target)` triples, then evaluates relation-only
and full-graph recall separately with the same FCP2 RAGAS code.

In the FCP2 Python 3.11 environment, also install `python -m pip install "graphrag==2.7.0"`.
The notebook uses the existing 9B model directly; the 4B entity stage is skipped.
Set `MAX_GLEANINGS` to 0–2 and edit `ENTITY_TYPES` and `SOURCE`. Set
`START_LOCAL_MODELS=False` to use existing services. Optionally load an original
FCP2 saved result through `BASELINE_RESULT` for a same-source, same-judge comparison.
Outputs include JSON with raw calls and scores, plus GraphML. A one-passage result
is a smoke check, not evidence of corpus-level recall improvement.

The integration imports [GraphExtractor 2.7.0](https://github.com/microsoft/graphrag/blob/fdb7e3835badc483f50605db476d8636aeea7156/graphrag/index/operations/extract_graph/graph_extractor.py)
and its default prompt; it does not reimplement extraction or parsing. The transport
normalizes completion/record boundaries to avoid losing the first record of a gleaning
turn in this pinned version. Upstream placeholder nodes and aggregate edge weights
are retained and audited. Weights are not confidence probabilities. GraphRAG's
natural-language edge descriptions are not FCP2's directed predicate labels.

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

GraphRAG extraction defaults to `max_tokens=16384` for initial and gleaning calls.
Truncated responses are retained as failures and excluded from paired evaluation.

The batch entrypoint `inference-graphrag.py STAGE --output-dir DIR` uses frozen
`sources.json`, `chunks.json`, and their hash manifest. Run stages `entity`,
`extract`, then `judge` with the respective model endpoint at localhost:18080.
Both methods merge chunk outputs before scoring full documents. `--smoke` runs
two documents; `--judge-concurrency` defaults to the tested client ceiling 1024
(server setting 256 sequences). The batch driver applies the JSON parser repair
once across concurrent tasks. GraphRAG failures retain raw calls for diagnosis.

GraphRAG's Qwen3.5-9B transport uses the model's official **non-thinking, general
tasks** sampling profile: temperature 0.7, top_p 0.8, top_k 20, min_p 0.0,
presence_penalty 1.5, repetition_penalty 1.0. Initial and gleaning requests use
the same profile, recorded in every raw call and graph provenance. This replaces
the adapter's former hard-coded greedy decoding; it does not change Microsoft's
GraphExtractor prompts/parser or the baseline notebook and judge settings.
Source: https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md
`max_tokens=16384` caps each response; the server also bounds total context. Old extraction
caches without this decode profile are rejected. A run manifest can specify
`extraction_smoke_ids` to check historical failures before the full batch.

Latest batch policy: GraphRAG initial and gleaning outputs are capped at 16,384
tokens. Length failures are retained and excluded without retry; they do not block
the remaining documents. Baseline settings remain unchanged. `paired_evaluation.py`
selects successful, nonempty extractions and reports precision and recall for
each baseline/GraphRAG pair on exactly the same documents with both scores valid.
The report includes excluded IDs/reasons and coverage; these conditional results
are not estimates over all 200 documents.

## Separate pipeline entrypoints

- `graphrag/inference.py`: source chunks → official GraphExtractor with Qwen3.5-9B → graph/relationship descriptions → native RAGAS.
- `baseline/inference.py`: source chunks → original notebook 4B entities → original notebook 9B triples → native RAGAS.

Both use `pipeline_inference.py`, reuse existing extraction/evaluation modules,
and write separate `OUTPUT/graphrag/ID/` and `OUTPUT/baseline/ID/` records.
These entrypoints call **already running** OpenAI-compatible model services; they
do not allocate GPUs or start servers. Use `--stage entity`, `--stage extract`,
and `--stage judge` separately when serving the models one at a time, or `all`
when all needed endpoints are available. GraphRAG has no entity stage.

```bash
python graphrag/inference.py --data-dir DATA --output-dir OUTPUT --stage extract
python baseline/inference.py --data-dir DATA --output-dir OUTPUT --stage entity
python baseline/inference.py --data-dir DATA --output-dir OUTPUT --stage extract
python graphrag/inference.py --data-dir DATA --output-dir OUTPUT --stage judge
python baseline/inference.py --data-dir DATA --output-dir OUTPUT --stage judge
python compare-pipelines.py --data-dir DATA --output-dir OUTPUT --comparison-dir COMPARISON
```

`DATA` contains the same prepared `sources.json`, `chunks.json`, and SHA256
manifest used by the batch comparison; chunking remains 1200 tokens / 100 overlap.
Set `--entity-url`, `--extract-url`, `--judge-url` and their corresponding
`--*-model` options to match the services. Defaults are localhost ports
8001/8002/8003. Set `FCP2_API_KEY` for authenticated services.
GraphRAG retains official Qwen sampling and its 16,384-token per-call ceiling.
Use fresh output directories for new extraction runs. Failures retain records;
`compare-pipelines.py` reuses `paired_evaluation.py` to compare only jointly
successful documents and report exclusions, paired means and differences.
The existing `inference-graphrag.py` combined comparison entrypoint remains available.
