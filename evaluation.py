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


"""Compare native precision and recall on identical successful document pairs."""
import json
import math
import random
import statistics
from pathlib import Path

METHODS = ['fcp2_original', 'graphrag_relations', 'graphrag_full_graph']
METRICS = ['factual_precision', 'context_recall']


def select_documents(root, rows):
    selected, excluded = [], []
    for row in rows:
        path = root / 'records' / row['id'] / 'extract.json'
        value = json.loads(path.read_text()) if path.exists() else {}
        reason = None
        if not value.get('complete'):
            reason = value.get('error', 'missing extraction')
        elif value.get('source_sha256') != row['source_sha256']:
            raise ValueError('Source identity mismatch')
        else:
            data = value['result']
            if any(a.get('finish_reason') != 'stop' or a.get('unparsed_content') or a.get('empty_fields') for a in data['baseline']['attempts']):
                reason = 'baseline incomplete or unparsed chunk output'
            elif not data['baseline']['response'].strip():
                reason = 'empty baseline'
            elif not data['graph']['relations_response'].strip():
                reason = 'empty GraphRAG relations'
        if reason:
            excluded.append({'id': row['id'], 'reason': reason})
        else:
            selected.append(row)
    return selected, excluded


def valid(value):
    return not value.get('errors') and all(
        isinstance(value.get('scores', {}).get(k), (int, float))
        and math.isfinite(value['scores'][k]) and 0 <= value['scores'][k] <= 1
        for k in METRICS)


def four_way(root, selected):
    """Use exactly the same documents for both metrics and all four methods."""
    methods = ('fcp2_original', 'graphrag_full_graph', 'stage3', 'stage4')
    scores = {method: {} for method in methods}
    for row in selected:
        for method in methods:
            path = root / 'records' / row['id'] / (method + '.json')
            if path.exists():
                value = json.loads(path.read_text())
                if valid(value):
                    scores[method][row['id']] = value['scores']
    ids = sorted(set.intersection(*(set(rows) for rows in scores.values())))
    metrics = {method: {key: statistics.mean(rows[i][key] for i in ids) if ids else None
                        for key in METRICS} for method, rows in scores.items()}
    return {'common_documents': len(ids), 'ids': ids, 'metrics': metrics}


def summarize(root):
    root = Path(root)
    rows = json.loads((root / 'sources.json').read_text())
    selected, excluded = select_documents(root, rows)
    values = {method: {} for method in METHODS}
    for row in selected:
        for method in METHODS:
            path = root / 'records' / row['id'] / (method + '.json')
            values[method][row['id']] = json.loads(path.read_text()) if path.exists() else {'errors': {'missing': True}}
    result = {'target_documents': len(rows), 'joint_extraction_documents': len(selected),
              'extraction_exclusions': excluded, 'comparisons': {},
              'scope': 'Conditional paired-success comparison, not an all-document score; each pair uses identical IDs for both metrics.'}
    for method in METHODS[1:]:
        ids = [row['id'] for row in selected if valid(values['fcp2_original'][row['id']]) and valid(values[method][row['id']])]
        pair = {'paired_documents': len(ids), 'ids': ids, 'metrics': {},
                'score_exclusions': [{'id': row['id'], 'baseline_errors': values['fcp2_original'][row['id']].get('errors'), 'graph_errors': values[method][row['id']].get('errors')} for row in selected if row['id'] not in ids]}
        for metric in METRICS:
            baseline = [values['fcp2_original'][i]['scores'][metric] for i in ids]
            graph = [values[method][i]['scores'][metric] for i in ids]
            diffs = [g-b for b,g in zip(baseline,graph)]
            rng = random.Random(42)
            draws = sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(10000)) if diffs else []
            pair['metrics'][metric] = {'baseline_mean': statistics.mean(baseline) if ids else None,
                                      'graphrag_mean': statistics.mean(graph) if ids else None,
                                      'delta_pp': 100*statistics.mean(diffs) if ids else None,
                                      'bootstrap_95ci_pp': [100*draws[249],100*draws[9749]] if ids else None}
        result['comparisons'][method] = pair
    if any((root/'records'/row['id']/'stage3.json').exists() for row in selected):
        result['four_way'] = four_way(root, selected)
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
