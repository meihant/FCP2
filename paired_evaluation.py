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
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
