"""Source-only 4B R1 -> old 9B triples -> DeepSeek-V4-Pro / Ragas.

Raw model outputs are retained. Extraction requests have no retries or repair calls.
"""
import hashlib
import importlib.metadata
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault('RAGAS_DO_NOT_TRACK', 'true')
os.environ.setdefault('LANGCHAIN_TRACING_V2', 'false')
os.environ.setdefault('LANGSMITH_TRACING', 'false')

ROOT = Path(__file__).resolve().parent
TRIPLE = re.compile(r'\[Start\]([^\[\]]*?)\[Mid-SR\]([^\[\]]*?)\[Mid-RO\]([^\[\]]*?)\[End\]', re.S)


@dataclass
class Endpoint:
    base_url: str
    model: str
    api_key: str = field(repr=False)

    @classmethod
    def from_env(cls, stage):
        prefix = 'FCP2_' + stage.upper() + '_'
        values = {name: os.environ.get(prefix + name, '').strip()
                  for name in ['BASE_URL', 'MODEL', 'API_KEY']}
        missing = [prefix + k for k, v in values.items() if not v]
        if missing:
            raise ValueError('Set these variables in .env: ' + ', '.join(missing))
        return cls(values['BASE_URL'], values['MODEL'], values['API_KEY'])


def prompt(name):
    return (ROOT / 'prompts' / name).read_text(encoding='utf-8')


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def parse_entities(source, raw, finish_reason):
    """Historical parsing: deduplicate; flag unmatched spans instead of silently dropping them."""
    items = [x.strip() for x in raw.split(';') if x.strip()]
    dropped = []
    if finish_reason == 'length' and items and not raw.rstrip().endswith(';'):
        dropped.append(items.pop())
    entities = []
    seen = set()
    for item in items:
        if item.casefold() not in seen:
            entities.append(item)
            seen.add(item.casefold())
    return dict(entities=entities, duplicates=len(items)-len(entities),
                unmatched_items=[s for s in entities if not re.search(r'(?<!\w)' + re.escape(s) + r'(?!\w)', source, re.I)],
                non_verbatim_items=[s for s in entities if s not in source],
                dropped_partial_items=dropped, exhausted=finish_reason == 'length')


def parse_triples(raw, finish_reason):
    """Salvage complete nonempty blocks, retain raw output, remove only exact duplicates."""
    blocks = [tuple(x.strip() for x in m.groups()) for m in TRIPLE.finditer(raw)]
    complete = [t for t in blocks if all(t)]
    triples = list(dict.fromkeys(complete))
    errors = []
    if len(complete) != len(blocks):
        errors.append('empty_field')
    remainder = TRIPLE.sub('', raw).strip()
    if remainder:
        errors.append('unparsed_content')
    if finish_reason == 'length':
        errors.append('output_exhausted')
    if not triples:
        errors.append('empty_output')
    return dict(triples=[list(t) for t in triples], errors=errors,
                duplicates=len(complete)-len(triples), complete_blocks=len(complete),
                unparsed_content=remainder,
                response='\n'.join(f'{s} {r.replace("_", " ")} {o}.' for s, r, o in triples))


def extract(source, endpoint, stage, entities=None):
    """One OpenAI-compatible vLLM chat request, with the historical sampling parameters."""
    from openai import OpenAI
    if stage not in ['entities', 'triples']:
        raise ValueError('stage must be entities or triples')
    if not source.strip():
        raise ValueError('The source passage is empty')
    first = stage == 'entities'
    if not first and (not isinstance(entities, list) or not all(isinstance(x, str) for x in entities)):
        raise ValueError('Stage 2 requires the stage-1 entity list (an empty list is allowed)')
    system = prompt('entities_r1.txt' if first else 'triples_9b.txt')
    user = source if first else json.dumps(dict(SOURCE_PASSAGE=source, ENTITY_CONCEPT_LIST=entities), ensure_ascii=False)
    extra = dict(chat_template_kwargs={'enable_thinking': False}, repetition_penalty=1.1 if first else 1.0)
    if not first:
        extra['structured_outputs'] = {'grammar': prompt('triples.ebnf')}
    messages = [dict(role='system', content=system), dict(role='user', content=user)]
    started = time.monotonic()
    with OpenAI(base_url=endpoint.base_url, api_key=endpoint.api_key, timeout=600, max_retries=0) as client:
        result = client.chat.completions.create(model=endpoint.model, messages=messages,
            temperature=0, seed=42, max_tokens=768 if first else 4096,
            frequency_penalty=0.1 if first else 0.0, extra_body=extra)
    choice = result.choices[0]
    # Some servers return None instead of an empty string for empty output.
    raw = choice.message.content or ''
    parsed = parse_entities(source, raw, choice.finish_reason) if first else parse_triples(raw, choice.finish_reason)
    return dict(stage=stage, model=endpoint.model, returned_model=result.model,
                raw=raw, finish_reason=choice.finish_reason, parsed=parsed,
                usage=result.usage.model_dump(mode='json') if result.usage else None,
                elapsed_seconds=time.monotonic()-started, source_sha256=digest(source),
                prompt_sha256=digest(system), request_messages=messages,
                sampling=dict(temperature=0, seed=42, max_tokens=768 if first else 4096,
                    repetition_penalty=extra['repetition_penalty'], frequency_penalty=0.1 if first else 0.0,
                    thinking=False, grammar=not first, automatic_retries=0))


async def evaluate(source, extraction, endpoint):
    """Unmodified Ragas 0.3.9 metrics, DeepSeek judge, full per-metric traces."""
    import httpx
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_openai import ChatOpenAI
    from ragas import SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, FactualCorrectness
    from ragas.run_config import RunConfig
    version = importlib.metadata.version('ragas')
    if version != '0.3.9':
        raise RuntimeError(f'Expected ragas==0.3.9; found {version}. Install requirements.txt.')
    response = extraction['parsed']['response']
    if not response.strip():
        return dict(status='undefined', scores={}, errors={'empty_extraction': 'No complete triples; no score is fabricated.'}, calls=[])

    class Trace(BaseCallbackHandler):
        run_inline = True

        def __init__(self):
            self.calls = {}

        def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
            self.calls[str(run_id)] = dict(messages=[[dict(role=m.type, content=m.content) for m in group] for group in messages])

        def on_llm_end(self, result, *, run_id, **kwargs):
            self.calls.setdefault(str(run_id), {}).update(
                generations=[[dict(text=g.text, generation_info=g.generation_info) for g in group] for group in result.generations],
                llm_output=result.llm_output)

        def on_llm_error(self, error, *, run_id, **kwargs):
            self.calls.setdefault(str(run_id), {})['error_type'] = type(error).__name__

    extra = json.loads(os.environ.get('FCP2_JUDGE_EXTRA_BODY', '{"chat_template_kwargs":{"enable_thinking":false}}'))
    trace = Trace()
    http_client = httpx.Client(trust_env=False)
    async_client = httpx.AsyncClient(trust_env=False)
    client = ChatOpenAI(model=endpoint.model, base_url=endpoint.base_url, api_key=endpoint.api_key,
        http_client=http_client, http_async_client=async_client, temperature=0, max_tokens=8192,
        extra_body=extra, timeout=1800, max_retries=0)
    llm = LangchainLLMWrapper(client, run_config=RunConfig(timeout=1800, max_retries=1))
    metrics = dict(faithfulness=Faithfulness(llm=llm),
        factual_correctness_recall=FactualCorrectness(llm=llm, mode='recall', atomicity='high', coverage='high'))
    sample = SingleTurnSample(user_input='Extract all factual information as subject-relation-object triples.',
                              response=response, reference=source, retrieved_contexts=[source])
    record = dict(status='running', judge_model=endpoint.model, ragas_version=version,
        source_sha256=digest(source), response_sha256=digest(response), scores={}, errors={}, calls=[],
        note='Native metrics; Ragas may request JSON-format repair internally. Extraction itself never retries.')
    try:
        for name, metric in metrics.items():
            before = set(trace.calls)
            try:
                value = float(await metric.single_turn_ascore(sample, callbacks=[trace], timeout=7200))
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError('Undefined or invalid metric value')
                record['scores'][name] = value
            except Exception as error:
                # Do not persist exception messages: server errors can echo credentials or URLs.
                record['errors'][name] = dict(type=type(error).__name__)
            for k in set(trace.calls)-before:
                trace.calls[k]['metric'] = name
        record['calls'] = list(trace.calls.values())
        record['status'] = 'complete' if not record['errors'] else 'failed'
    finally:
        http_client.close()
        await async_client.aclose()
    return record
