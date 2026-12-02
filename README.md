# FCP2

An inspectable, one-passage walkthrough of **raw text → entity/concept checklist → factual triples → Ragas evaluation**.

**[Open the Jupyter Notebook](notebooks/FCP2_entity_triples_ragas.ipynb)**

| Stage | Model | Input | Output |
|---|---|---|---|
| 1: R1 checklist | Qwen3.5-4B | Raw passage | Semicolon-separated source entities and concepts |
| 2: relationship extraction | Qwen3.5-9B | Raw passage and R1 checklist | `[Start]subject[Mid-SR]relation[Mid-RO]object[End]` |
| 3: evaluation | DeepSeek-V4-Pro | Source and extracted facts | Ragas faithfulness, factual-correctness recall and judgment traces |

Here **R1 is the name of the entity/concept extraction stage**, not the DeepSeek-R1 model. The second stage uses the historical 9B prompt with three demonstrations, not the later experimental sentence-coverage prompt. Stage 2 always sees the original source, so a missing checklist item does not prevent recovery from the text.

## Quick start

Use Python 3.11 or 3.12. The notebook is a client; it does not download or host the three models.

```bash
git clone https://github.com/meihant/FCP2.git
cd FCP2
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your three running model endpoints and their served model names.
jupyter lab notebooks/FCP2_entity_triples_ragas.ipynb
```

Run cells from top to bottom. The example is the NASD footer discussed in the extraction audit. Replace `SOURCE` with your own passage to run another example. No question, gold answer, historical FCP triples or expanded NASD name is provided to either extraction model.

The notebook shows the complete prompts, raw 4B output, parsed entity list, exact source-span checks, raw 9B output, parsed triples, duplicate/format diagnostics and final judge scores. Full local records are saved in a new `outputs/` directory per execution. That directory and `.env` are excluded from Git.

## Model endpoints

Provide OpenAI-compatible endpoints. Extraction uses vLLM extensions: `chat_template_kwargs`, `repetition_penalty` and `structured_outputs.grammar`. An endpoint that supports only generic chat completions is insufficient. A rejected grammar request raises an error; the notebook does not silently disable the constraint or retry extraction.

The expected extraction server capacities are at least 8,192 context tokens for 4B and 16,384 for 9B. Output budgets are 768 and 4,096 respectively. Server-side input truncation must be disabled; oversized passages should be rejected. The demo uses a short passage.

An example deployment on **separate GPU resources** is:

```bash
vllm serve Qwen/Qwen3.5-4B --served-model-name Qwen/Qwen3.5-4B \
  --port 8001 --max-model-len 8192 --generation-config vllm
vllm serve Qwen/Qwen3.5-9B --served-model-name Qwen/Qwen3.5-9B \
  --port 8002 --max-model-len 16384 --generation-config vllm
```

Use a vLLM build that supports Qwen3.5 and grammar-constrained decoding. These are separate long-running server commands, not commands to run consecutively in one foreground terminal. If GPU memory is limited, finish the entity cell, stop the 4B server, start the 9B server and continue; set the two URLs accordingly. The entity list remains in the notebook kernel.

DeepSeek-V4-Pro must already be deployed on appropriately provisioned hardware, or provided through a compatible service. Set `FCP2_JUDGE_MODEL` to the **actual served model ID** (the historical local alias is `deepseek_v4_pro`). The default thinking control targets the local vLLM deployment. For a service with a different API, override `FCP2_JUDGE_EXTRA_BODY` with the JSON body it documents. An endpoint alias is not proof of model identity; verify your server deployment.

## Evaluation meaning

The notebook pins **Ragas 0.3.9** and uses its native prompts and metrics:

- **Faithfulness:** extracted claims supported by the original passage / extracted claims judged.
- **FactualCorrectness, mode=`recall`, atomicity=`high`, coverage=`high`:** the historical native recall proxy. In this version the calculation uses supported response claims divided by supported response claims plus unsupported reference claims. Different decomposition granularities can affect the score. It is **not** simply the proportion of source claims retained, and it is not downstream QA accuracy.

The parsed triples are rendered as `subject relation object.` lines before evaluation; the original passage is both `reference` and `retrieved_contexts`. The notebook does not substitute `LLMContextRecall` for the historical recall metric. It saves judge prompts and responses so that decomposition or judgment errors can be inspected.

Exact duplicate triples are removed only for evaluation. Original strings, duplicate counts, malformed content and `finish_reason` remain visible. Empty extraction yields an undefined result rather than an invented zero or perfect score. Truncated generations are retained and flagged. Entity spans absent from the source are flagged and retained, matching the historical parser; that check is not itself a guarantee of correct extraction.

Both extraction stages use greedy sampling, seed 42 and no generation retries. Stage 1 retains repetition penalty 1.1 and frequency penalty 0.1; stage 2 retains 1.0 and 0.0. Format constraints guarantee neither semantic correctness nor freedom from repetition. Native Ragas may make JSON-format repair requests; these are included in saved traces. Its wrapper selects its native single-completion temperature (0.01).

This repository contains an **executable walkthrough, not a fabricated executed result**. Notebook outputs are empty at publication. Offline tests exercise request construction, parsing and the native Ragas workflow with explicitly synthetic mock responses; they do not establish model quality. Real inference requires the configured services. A one-example score is a diagnostic, not a benchmark. DeepSeek judge scores must not be equated with earlier GPT-4o-mini scores.

## Files and provenance

- `notebooks/FCP2_entity_triples_ragas.ipynb`: step-by-step example.
- `prompts/entities_r1.txt`: unchanged historical 4B entity prompt.
- `prompts/triples_9b.txt`: unchanged historical 9B triple prompt and three examples.
- `prompts/triples.ebnf`: unchanged historical triple grammar.
- `examples/nasd.json`: exact example text and its source record locator.
- `provenance.json`: prompt hashes and historical model revisions; these document the intended models, not a live endpoint attestation.
- `fcp2_pipeline.py`: request, parsing and evaluation helpers used by the notebook.

```bash
python -m unittest discover -s tests -v
```

References: [Ragas 0.3.9 factual correctness](https://docs.ragas.io/en/v0.3.9/concepts/metrics/available_metrics/factual_correctness/), [Ragas evaluation example](https://docs.ragas.io/en/v0.3.9/getstarted/rag_eval/), [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/).
