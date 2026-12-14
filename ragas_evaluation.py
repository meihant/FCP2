"""FCP2 native RAGAS 0.3.9 metrics and auditable judge calls."""
import os, json, math
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
import importlib.metadata
from unittest.mock import patch
from contextlib import nullcontext
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import FactualCorrectness, LLMContextRecall
from ragas.run_config import RunConfig

assert importlib.metadata.version("ragas") == "0.3.9", "Install the versions in README.md."

# Same JSON-boundary repair used for the latest 6,000-passage context-recall audit.
# Braces inside quoted statements must not truncate the judge's JSON.
def extract_json(text):
    marker = text.find("```json")
    if marker >= 0:
        text = text[marker:]
    positions = [n for n in (text.find("{"), text.find("[")) if n >= 0]
    if not positions:
        raise ValueError("Missing JSON boundary")
    start = min(positions)
    _, end = json.JSONDecoder().raw_decode(text[start:])
    return text[start:start + end]

class JudgeTrace(BaseCallbackHandler):
    run_inline = True

    def __init__(self):
        self.calls = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.calls[str(run_id)] = {"messages": [[{"role": m.type, "content": m.content} for m in group] for group in messages]}

    def on_llm_end(self, response, *, run_id, **kwargs):
        self.calls.setdefault(str(run_id), {}).update(
            generations=[[{"text": g.text, "generation_info": g.generation_info} for g in group] for group in response.generations],
            usage=response.llm_output,
        )


async def evaluate(config, source, response, *, manage_json_patch=True):
    """Score extracted content against the original source with native FCP2 metrics."""
    trace = JudgeTrace()
    judge = ChatOpenAI(
        **config, temperature=0.01, max_tokens=8192, timeout=1800, max_retries=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    judge_llm = LangchainLLMWrapper(judge, run_config=RunConfig(timeout=1800, max_retries=1))
    metrics = {
        "factual_precision": FactualCorrectness(llm=judge_llm, mode="precision", atomicity="high", coverage="high"),
        "context_recall": LLMContextRecall(llm=judge_llm),
    }
    # Precision: extracted claims supported by the original passage.
    # Recall: original passage statements supported by the extracted triples.
    sample = SingleTurnSample(
        user_input="Extract all factual information as subject-relation-object triples.",
        response=response, reference=source, retrieved_contexts=[response],
    )
    scores, errors = {}, {}
    if not response.strip():
        errors["extraction"] = "No extracted content; scores are undefined."
    else:
        for name, metric in metrics.items():
            before = set(trace.calls)
            try:
                with (patch("ragas.prompt.pydantic_prompt.extract_json", extract_json) if manage_json_patch else nullcontext()):
                    score = float(await metric.single_turn_ascore(sample, callbacks=[trace], timeout=7200))
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Undefined score")
                scores[name] = score
            except Exception as error:
                errors[name] = type(error).__name__
            for call_id in set(trace.calls) - before:
                trace.calls[call_id]["metric"] = name

    return {"judge": config["model"], "scores": scores, "errors": errors,
            "calls": list(trace.calls.values())}
