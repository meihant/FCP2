# FCP2

**Text → Entity extraction → Triple extraction → Evaluation**

[Open the notebook](FCP2.ipynb) to extract entities and factual triples from one passage, then evaluate faithfulness and recall with DeepSeek-V4-Pro + Ragas.

## Setup

```bash
conda create -n fcp2 -c conda-forge python=3.11 pip jupyterlab -y
conda activate fcp2
python -m pip install "ragas==0.3.9" "langchain-openai==0.3.35" "langchain-core==0.3.79" "openai>=1.109.1,<3"
jupyter lab FCP2.ipynb
```

## Use

1. Set the model service URLs and model IDs in the first cell. The extraction endpoints need vLLM-compatible grammar support.
2. Replace `SOURCE` with your text, or use the included NASD example.
3. Run all cells to see entities, triples and evaluation scores.

The notebook is self-contained: prompts and code are included. It connects to running model services; it does not host the models. Set API keys through environment variables. Recall is Ragas factual-correctness recall, not QA accuracy.
