"""Resume-safe paired full-document evaluation, using frozen FCP2 code."""
import asyncio,concurrent.futures,hashlib,json,os,re,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT;sys.path.insert(0,str(REPO))
import argparse
parser=argparse.ArgumentParser(description='Paired chunk extraction and document-level native RAGAS evaluation')
parser.add_argument('stage', choices=['entity','extract','judge'])
parser.add_argument('--output-dir', default=os.getenv('FCP2_EVAL_OUT'), required=not bool(os.getenv('FCP2_EVAL_OUT')))
parser.add_argument('--smoke', action='store_true')
parser.add_argument('--judge-concurrency', type=int, default=1024)
ARGS=None
OUT=Path(os.environ.get('FCP2_EVAL_OUT', '.'))
CONFIG={'base_url':'http://127.0.0.1:18080/v1','api_key':'local-only','model':'extractor'}
METHODS=['fcp2_original','graphrag_relations','graphrag_full_graph']
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)
def process(args):
    stage,row=args;directory=OUT/'records'/row['id'];directory.mkdir(parents=True,exist_ok=True)
    target=directory/(stage+'.json')
    if target.exists():
        previous=json.loads(target.read_text())
        if previous.get('source_sha256')!=row['source_sha256']:raise ValueError('Source changed')
        if stage=='extract' and previous.get('error') == "RuntimeError('Incomplete GraphRAG response: length')":
            return {'id':row['id'],'stage':stage,'cached':True,'excluded':'length'}
        if previous.get('complete'):
            if stage == 'extract':
                from graphrag_extraction import QWEN_NON_THINKING_DECODE
                if (previous['result']['graph']['provenance'].get('decoding') != QWEN_NON_THINKING_DECODE or previous['result']['graph']['provenance'].get('max_tokens') != 16384):
                    raise ValueError('Cached GraphRAG decoding differs; use a new output directory')
            return {'id':row['id'],'stage':stage,'cached':True}
    try:
        from openai import OpenAI
        nb=json.loads((REPO/'FCP2.ipynb').read_text())
        chunks=row['chunks']
        scope=dict(OpenAI=OpenAI,ENTITY=CONFIG,TRIPLE=CONFIG,SOURCE=row['text'],json=json,re=re,start_model=lambda _:None)
        def cell(i):exec(compile(''.join(nb['cells'][i]['source']),f'FCP2.ipynb:{i}','exec'),scope)
        if stage=='entity':
            result=[]
            for chunk in chunks:
                scope['SOURCE']=chunk
                cell(5);cell(6);result.append(scope['entity_result'])
        elif stage=='extract':
            from graphrag_extraction import extract_graph
            entity=json.loads((directory/'entity.json').read_text())
            if not entity.get('complete'):raise ValueError('Entity extraction failed')
            assert len(entity['result'])==len(chunks)
            attempts=[]
            exec(''.join(nb['cells'][6]['source']).split('entity_result = generate(')[0],scope)
            for chunk, extracted_entities in zip(chunks,entity['result']):
                scope['SOURCE']=chunk
                scope['entities']=extracted_entities['entities']
                cell(8);cell(9);attempts.append(scope['triple_result'])
            triples=list(dict.fromkeys(tuple(t) for a in attempts for t in a['triples']))
            baseline={'attempts':attempts,'triples':triples,
                      'response':'\n'.join(f"{s} {r.replace('_', ' ')} {o}." for s,r,o in triples)}
            save(directory/'baseline.json',baseline)
            graph=asyncio.run(extract_graph(CONFIG,row['text'],['organization','person','geo','event','product','concept','date','quantity'],1,chunks=chunks))
            result={'baseline':baseline,'graph':graph}
        else:
            from ragas_evaluation import evaluate
            data=json.loads((directory/'extract.json').read_text())
            if not data.get('complete'):raise ValueError('Extraction failed')
            data=data['result'];graph=data['graph']
            variants={'fcp2_original':data['baseline']['response'],
                      'graphrag_relations':graph['relations_response'],'graphrag_full_graph':graph['graph_response']}
            result={}
            for method,content in variants.items():
                metric_path=directory/(method+'.json')
                if metric_path.exists():
                    value=json.loads(metric_path.read_text())
                    if value.get('scores') and not value.get('errors'):
                        result[method]=value;continue
                value=asyncio.run(evaluate({**CONFIG,'model':'deepseek_v4_pro'},row['text'],content))
                save(metric_path,value);result[method]=value
        complete=stage!='judge' or all(not v['errors'] for v in result.values())
        save(target,{'source_sha256':row['source_sha256'],'complete':complete,'result':result})
        return {'id':row['id'],'stage':stage,'complete':complete}
    except Exception as error:
        save(target,{'source_sha256':row['source_sha256'],'complete':False,'error':repr(error),'traceback':traceback.format_exc(),'graph_calls':getattr(error,'graph_calls',[])})
        return {'id':row['id'],'stage':stage,'error':repr(error)}
def main():
    global ARGS, OUT
    ARGS=parser.parse_args();OUT=Path(ARGS.output_dir)
    if ARGS.judge_concurrency < 1:raise ValueError("Concurrency must be positive")
    rows=json.loads((OUT/'sources.json').read_text());assert len(rows)==200
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert hashlib.sha256((OUT/'sources.json').read_bytes()).hexdigest()==manifest['sources_sha256']
    chunks=json.loads((OUT/'chunks.json').read_text())
    assert hashlib.sha256((OUT/'chunks.json').read_bytes()).hexdigest()==manifest['chunks_sha256']
    for row in rows:row['chunks']=chunks[row['id']]
    stage=ARGS.stage
    smoke=ARGS.smoke
    if stage=='judge':
        from paired_evaluation import select_documents
        rows, exclusions = select_documents(OUT, rows)
        save(OUT/'eligible-documents.json', {'ids':[r['id'] for r in rows], 'excluded':exclusions})
        if not rows:raise RuntimeError('No jointly successful extractions to score')
    if smoke:
        selected=manifest.get('extraction_smoke_ids') if stage=='extract' else None
        if selected:
            selected=set(selected)
            if not selected <= {row['id'] for row in rows}:raise ValueError('Unknown smoke document')
            rows=[row for row in rows if row['id'] in selected]
        else:rows=rows[:2]
    os.environ['FCP2_EVAL_OUT']=str(OUT)
    if stage=='judge':
        asyncio.run(judge_batch(rows, ARGS.judge_concurrency))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
            for i,result in enumerate(pool.map(process,[(stage,row) for row in rows])):
                print('PROGRESS',i+1,json.dumps(result),flush=True)
    status=[]
    for row in rows:
        value=json.loads((OUT/'records'/row['id']/(stage+'.json')).read_text())
        status.append({'id':row['id'],'complete':value['complete'],'error':value.get('error')})
    save(OUT/(stage+('-smoke' if smoke else '')+'-status.json'),status)
    if stage=='entity' and any(not r['complete'] for r in status):
        raise RuntimeError('Incomplete extraction; judge dependency must not start')
    if stage=='extract' and any(not r['complete'] and r.get('error') != "RuntimeError('Incomplete GraphRAG response: length')" for r in status):
        raise RuntimeError('Unexpected extraction failure; inspect records')
    if smoke and stage!='extract' and any(not r['complete'] for r in status):
        raise RuntimeError('Actual-worker smoke failed; full stage was not launched')
    print('STAGE_FINISHED',stage,'complete',sum(r['complete'] for r in status),'total',len(rows),flush=True)


async def judge_batch(rows, concurrency):
    import httpx
    from unittest.mock import patch
    from ragas_evaluation import evaluate, extract_json
    class BoundedTransport(httpx.AsyncHTTPTransport):
        def __init__(self):
            super().__init__(limits=httpx.Limits(max_connections=concurrency,max_keepalive_connections=min(concurrency,256)),trust_env=False)
            self.gate=asyncio.Semaphore(concurrency)
            self.active=self.peak=0
        async def handle_async_request(self,request):
            async with self.gate:
                self.active+=1;self.peak=max(self.peak,self.active)
                try:
                    response=await super().handle_async_request(request)
                    await response.aread()
                    return response
                finally:self.active-=1
    transport=BoundedTransport()
    async with httpx.AsyncClient(transport=transport,timeout=1800) as http_client:
        config={**CONFIG,'model':'deepseek_v4_pro','http_async_client':http_client}
        async def one(row,method,content):
            directory=OUT/'records'/row['id'];path=directory/(method+'.json')
            if path.exists():
                cached=json.loads(path.read_text())
                if not cached.get('errors') and len(cached.get('scores',{}))==2:return cached
            try:value=await evaluate(config,row['text'],content,manage_json_patch=False)
            except Exception as error:value={'scores':{},'errors':{'evaluation':repr(error)},'calls':[]}
            save(path,value)
            return value
        async def document(row):
            directory=OUT/'records'/row['id']
            try:
                record=json.loads((directory/'extract.json').read_text())
                if not record['complete'] or record['source_sha256']!=row['source_sha256']:raise ValueError('Invalid extraction')
                data=record['result'];graph=data['graph']
                variants={'fcp2_original':data['baseline']['response'],'graphrag_relations':graph['relations_response'],'graphrag_full_graph':graph['graph_response']}
                values=await asyncio.gather(*(one(row,m,c) for m,c in variants.items()))
                result=dict(zip(variants,values))
                value={'source_sha256':row['source_sha256'],'complete':all(not v['errors'] and len(v['scores'])==2 for v in values),'result':result}
            except Exception as error:value={'source_sha256':row['source_sha256'],'complete':False,'error':repr(error)}
            save(directory/'judge.json',value)
            print('JUDGE_DOCUMENT',row['id'],value['complete'],flush=True)
        # One patch spans the entire async batch; per-task patch restoration would race.
        with patch('ragas.prompt.pydantic_prompt.extract_json',extract_json):
            await asyncio.gather(*(document(row) for row in rows))
    save(OUT/('judge-concurrency-smoke.json' if ARGS.smoke else 'judge-concurrency.json'),{'configured_client_limit':concurrency,'peak_http_inflight':transport.peak,'server_max_num_seqs':256,'documents':len(rows)})

if __name__=='__main__':main()
