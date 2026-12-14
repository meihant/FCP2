"""Compare separate pipeline outputs using the existing paired metric summarizer."""
import argparse
import json
from pathlib import Path
import shutil
from paired_evaluation import summarize
from pipeline_inference import load_rows, save


def main():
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
        for method in ['baseline', 'graphrag']:
            path = args.output_dir/method/row['id']/'judge.json'
            if not path.exists(): continue
            value = json.loads(path.read_text())
            if value.get('source_sha256') != row['source_sha256']:
                raise ValueError('Judge source identity mismatch')
            for name, score in value.get('result', {}).items():
                save(directory/(('fcp2_original' if name=='baseline' else name)+'.json'), score)
    summarize(args.comparison_dir)
    print(args.comparison_dir/'summary.json')

if __name__ == '__main__': main()
