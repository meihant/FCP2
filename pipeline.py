"""Method-specific entrypoints sharing FCP2 extraction and native RAGAS code."""
import argparse
import asyncio
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent

from functools import lru_cache
@lru_cache(maxsize=3)
def backend(method):
    import importlib.util
    spec = importlib.util.spec_from_file_location('fcp2_'+method, ROOT/method/'inference.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
TYPES = ['organization', 'person', 'geo', 'event', 'product', 'concept', 'date', 'quantity']


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def load_rows(data):
    rows = json.loads((data/'sources.json').read_text())
    chunks = json.loads((data/'chunks.json').read_text())
    manifest = json.loads((data/'manifest.json').read_text())
    for name in ('sources', 'chunks'):
        if hashlib.sha256((data/(name+'.json')).read_bytes()).hexdigest() != manifest[name+'_sha256']:
            raise ValueError(name+' hash mismatch')
    for row in rows:
        if hashlib.sha256(row['text'].encode()).hexdigest() != row['source_sha256']:
            raise ValueError('Document hash mismatch')
        row['chunks'] = chunks[row['id']]
    return rows


def baseline_stage(stage, row, configs, directory):
    implementation = backend('baseline')
    attempts = []
    if stage == 'extract':
        entities = json.loads((directory/'entity.json').read_text())
        if not entities['complete'] or entities['source_sha256'] != row['source_sha256']:
            raise ValueError('Entity stage incomplete or source mismatch')
        if len(entities['result']) != len(row['chunks']):
            raise ValueError('Entity chunk count mismatch')
    for index, chunk in enumerate(row['chunks']):
        if stage == 'entity':
            attempts.append(implementation.extract_entities(configs['entity'], chunk))
        else:
            attempts.append(implementation.extract_triples(configs['extract'], chunk, entities['result'][index]['entities']))
    if any(a['finish_reason'] != 'stop' for a in attempts):
        error = RuntimeError('Incomplete baseline response')
        error.attempts = attempts
        raise error
    if stage == 'entity':
        return attempts
    if any(a['unparsed_content'] or a['empty_fields'] for a in attempts):
        raise ValueError('Unparsed baseline triple output')
    triples = list(dict.fromkeys(tuple(t) for a in attempts for t in a['triples']))
    return {'attempts': attempts, 'triples': triples,
            'response': '\n'.join(f"{s} {r.replace('_', ' ')} {o}." for s,r,o in triples)}


async def run(args, method):
    rows = load_rows(args.data_dir)
    configs = {stage: {'base_url': getattr(args, stage+'_url'), 'model': getattr(args, stage+'_model'),
                       'api_key': os.getenv('FCP2_API_KEY', 'local-only')}
               for stage in ('entity', 'extract', 'judge')}
    output = args.output_dir/method
    # A fresh run directory prevents mixing model/decode versions in cached results.
    if args.stage in ('all', 'entity', 'extract'):
        target_stage = 'entity' if args.stage == 'entity' else 'extract'
        if list(output.glob('*/'+target_stage+'.json')):
            raise ValueError('Use a fresh output directory for extraction')
    stages = (['entity', 'extract', 'judge'] if method == 'baseline' else ['extract', 'judge']) if args.stage == 'all' else [args.stage]
    if method != 'baseline' and 'entity' in stages:
        raise ValueError('Only the baseline uses a separate entity command')
    for stage in stages:
        if stage != 'judge':
            for row in rows:
                directory = output/row['id']
                try:
                    if method == 'baseline':
                        value = baseline_stage(stage, row, configs, directory)
                    elif method == 'facttrace':
                        value = backend(method).extract(configs['extract'], row['chunks'])
                    else:
                        extract_graph = backend('graphrag').extract_graph
                        value = await extract_graph(configs['extract'], row['text'], TYPES,
                                                    max_tokens=16384, chunks=row['chunks'])
                    record = {'complete': True, 'source_sha256': row['source_sha256'], 'result': value}
                except Exception as error:
                    record = {'complete': False, 'source_sha256': row['source_sha256'], 'error': repr(error),
                              'calls': getattr(error, 'graph_calls', []), 'attempts': getattr(error, 'attempts', [])}
                save(directory/(stage+'.json'), record)
                print(stage, row['id'], record['complete'], flush=True)
            continue
        import httpx
        from unittest.mock import patch
        from evaluation import evaluate, extract_json
        semaphore = asyncio.Semaphore(args.judge_concurrency)
        async with httpx.AsyncClient(limits=httpx.Limits(max_connections=args.judge_concurrency), timeout=1800) as client:
            async def score(row):
                directory = output/row['id']
                path = directory/'extract.json'
                record = json.loads(path.read_text()) if path.exists() else {}
                if not record.get('complete'):
                    save(directory/'judge.json', {'complete': False, 'source_sha256': row['source_sha256'],
                                                  'excluded': 'extraction failed or missing'})
                    return
                if record['source_sha256'] != row['source_sha256']:
                    raise ValueError('Source mismatch')
                data = record['result']
                if method == 'facttrace':
                    variants = {name: data[name].get('response') for name in ('stage3', 'stage4')}
                elif method == 'baseline':
                    variants = {'baseline': data['response']}
                else:
                    variants = {'graphrag_relations': data['relations_response'],
                                'graphrag_full_graph': data['graph_response']}
                results = {}
                for name, content in variants.items():
                    if method == 'facttrace' and content is None:
                        results[name] = {'scores': {}, 'errors': {'extraction': data[name]['error']}}
                        continue
                    async with semaphore:
                        results[name] = await evaluate({**configs['judge'], 'http_async_client': client},
                                                       row['text'], content, manage_json_patch=False)
                save(directory/'judge.json', {'source_sha256': row['source_sha256'],
                     'complete': all(not v['errors'] for v in results.values()), 'result': results})
            with patch('ragas.prompt.pydantic_prompt.extract_json', extract_json):
                await asyncio.gather(*(score(row) for row in rows))


def main(method):
    parser = argparse.ArgumentParser(description=f'{method} extraction and native RAGAS evaluation')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=['all','entity','extract','judge'], default='all')
    parser.add_argument('--judge-concurrency', type=int, default=1024)
    for stage, port, model in [('entity',8001,'Qwen/Qwen3.5-4B'), ('extract',8002,'Qwen/Qwen3.5-9B'), ('judge',8003,'deepseek_v4_pro')]:
        parser.add_argument('--'+stage+'-url', default=f'http://127.0.0.1:{port}/v1')
        parser.add_argument('--'+stage+'-model', default=model)
    args = parser.parse_args()
    if args.judge_concurrency < 1: parser.error('Concurrency must be positive')
    asyncio.run(run(args, method))


import shutil
def compare_main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='Parent of baseline/ and graphrag/')
    parser.add_argument('--comparison-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.comparison_dir.exists():
        raise ValueError('Use a fresh comparison directory')
    rows = load_rows(args.data_dir)
    args.comparison_dir.mkdir(parents=True)
    shutil.copy2(args.data_dir/'sources.json', args.comparison_dir/'sources.json')
    for row in rows:
        directory = args.comparison_dir/'records'/row['id']
        extracted = {}
        for method in ['baseline', 'graphrag']:
            path = args.output_dir/method/row['id']/'extract.json'
            value = json.loads(path.read_text()) if path.exists() else {}
            if value and value.get('source_sha256') != row['source_sha256']:
                raise ValueError('Extraction source identity mismatch')
            extracted[method] = value
        if not all(v.get('complete') for v in extracted.values()):
            save(directory/'extract.json', {'complete': False, 'error': {m:v.get('error','missing') for m,v in extracted.items() if not v.get('complete')}})
            continue
        save(directory/'extract.json', {'complete': True, 'source_sha256': row['source_sha256'],
             'result': {'baseline': extracted['baseline']['result'], 'graph': extracted['graphrag']['result']}})
        for method in ['baseline', 'graphrag', 'facttrace']:
            path = args.output_dir/method/row['id']/'judge.json'
            if method == 'facttrace' and not (args.output_dir / method).exists():
                path = args.output_dir / 'fourstage' / row['id'] / 'judge.json'
            if not path.exists(): continue
            if method == 'facttrace':
                extraction = path.with_name('extract.json')
                if not extraction.exists():
                    continue
                record = json.loads(extraction.read_text())
                if not record.get('complete'):
                    continue
                if record.get('source_sha256') != row['source_sha256']:
                    raise ValueError('Extraction source identity mismatch')
            value = json.loads(path.read_text())
            if value.get('source_sha256') != row['source_sha256']:
                raise ValueError('Judge source identity mismatch')
            for name, score in value.get('result', {}).items():
                save(directory/(('fcp2_original' if name=='baseline' else name)+'.json'), score)
    summarize(args.comparison_dir)
    print(args.comparison_dir/'summary.json')



if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2 or sys.argv[1] != 'compare':
        raise SystemExit('Usage: python pipeline.py compare --data-dir DATA --output-dir OUTPUT --comparison-dir COMPARISON')
    del sys.argv[1]
    from evaluation import summarize
    compare_main()
