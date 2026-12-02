"""Offline tests use synthetic HTTP responses, never model-quality evidence."""
import ast
import asyncio
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import httpx
import langchain_openai.chat_models.base as chat_base
import fcp2_pipeline as fcp

SOURCE = json.loads((fcp.ROOT/'examples/nasd.json').read_text())['text']
RAW = '[Start]information included in NASD[Mid-SR]appears_by_permission_of[Mid-RO]the author and/or copyright holder[End]'


class FakeService:
    """Return explicit fixtures through the real OpenAI/LangChain HTTP boundary."""
    def __init__(self):
        self.requests = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        model = body['model']
        if os.environ.get('FCP2_TEST_DEBUG'):
            print('MOCK REQUEST', model, flush=True)
        if model == 'mock4b':
            content = 'NASD; author; copyright holder; 04/2002'
        elif model == 'mock9b':
            content = RAW
        else:
            message = body['messages'][-1]['content']
            payload = json.JSONDecoder().raw_decode(message[message.rindex('input:')+6:].lstrip())[0]
            if 'statements' in payload:
                content = json.dumps({'statements': [dict(statement=s, reason='Synthetic fixture only', verdict=1) for s in payload['statements']]})
            elif 'response' in payload:
                content = json.dumps({'claims': [payload['response']]})
            else:
                content = json.dumps({'statements': [payload['answer']]})
        return httpx.Response(200, json=dict(id='mock-response', object='chat.completion', created=0, model=model,
            choices=[dict(index=0, finish_reason='stop', message=dict(role='assistant', content=content))],
            usage=dict(prompt_tokens=10, completion_tokens=10, total_tokens=20)), request=request)


class PipelineTests(unittest.TestCase):
    def test_exact_prompt_provenance(self):
        info=json.loads((fcp.ROOT/'provenance.json').read_text())
        for path, expected in info['prompts'].items():
            self.assertEqual(hashlib.sha256((fcp.ROOT/path).read_bytes()).hexdigest(), expected)

    def test_entity_partial_and_source_checks(self):
        p=fcp.parse_entities('NASD: 04/2002', 'NASD; nasd; Invented; 04/', 'length')
        self.assertEqual(p['entities'], ['NASD', 'Invented'])
        self.assertEqual(p['unmatched_items'], ['Invented'])
        self.assertEqual(p['duplicates'], 1)
        self.assertEqual(p['dropped_partial_items'], ['04/'])
        p=fcp.parse_entities('NASD', 'nasd', 'stop')
        self.assertEqual(p['non_verbatim_items'], ['nasd'])

    def test_complete_triple_salvage(self):
        p=fcp.parse_triples(RAW+'\n'+RAW+'\n[Start]unfinished', 'length')
        self.assertEqual(len(p['triples']),1)
        self.assertEqual(p['duplicates'],1)
        self.assertEqual(p['errors'],['unparsed_content','output_exhausted'])
        self.assertIn('and/or',p['response'])

    def test_empty_score_is_undefined(self):
        result=asyncio.run(fcp.evaluate(SOURCE,{'parsed':{'response':''}},fcp.Endpoint('http://example.invalid/v1','mockjudge','not-a-real-key')))
        self.assertEqual(result['status'],'undefined')
        self.assertEqual(result['scores'],{})

    def test_all_notebook_cells_with_mock_services(self):
        service=FakeService()
        sync_init, async_init=httpx.Client.__init__, httpx.AsyncClient.__init__
        def sync(self,*args,**kwargs):
            kwargs['transport']=httpx.MockTransport(service)
            sync_init(self,*args,**kwargs)
        def async_(self,*args,**kwargs):
            kwargs['transport']=httpx.MockTransport(service)
            async_init(self,*args,**kwargs)
        notebook=json.loads((fcp.ROOT/'notebooks/FCP2_entity_triples_ragas.ipynb').read_text())
        self.assertEqual(notebook['nbformat'],4)
        self.assertEqual(len({c['id'] for c in notebook['cells']}),len(notebook['cells']))
        env={}
        for stage, model in [('ENTITY','mock4b'),('TRIPLE','mock9b'),('JUDGE','mockjudge')]:
            env.update({f'FCP2_{stage}_BASE_URL':'http://mock.invalid/v1',f'FCP2_{stage}_MODEL':model,f'FCP2_{stage}_API_KEY':'not-a-real-key'})
        with tempfile.TemporaryDirectory(prefix='fcp2-test-') as tmp:
            root=Path(tmp)
            shutil.copy(fcp.ROOT/'fcp2_pipeline.py',root)
            shutil.copytree(fcp.ROOT/'examples',root/'examples')
            cwd=Path.cwd()
            try:
                os.chdir(root)
                async def execute():
                    namespace={}
                    for cell in notebook['cells']:
                        if cell['cell_type']!='code':continue
                        self.assertEqual(cell['outputs'],[])
                        compiled=compile(''.join(cell['source']),'<notebook-cell>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
                        value=eval(compiled,namespace)
                        if inspect.isawaitable(value):await value
                    return namespace
                async def inline_conversion(executor_or_config, func, *args, **kwargs):
                    # JSON-to-ChatResult conversion is pure CPU. Keep this mock test
                    # independent of the host executor; production retains LangChain's executor.
                    return func(*args, **kwargs)
                def inline_executor(loop, executor, func, *args):
                    # Mock callbacks have no blocking I/O. Do not create host threads.
                    future=loop.create_future()
                    try:future.set_result(func(*args))
                    except Exception as error:future.set_exception(error)
                    return future
                with patch.dict(os.environ,env),patch('httpx.Client.__init__',sync),patch('httpx.AsyncClient.__init__',async_),patch.object(chat_base,'run_in_executor',inline_conversion),patch.object(asyncio.BaseEventLoop,'run_in_executor',inline_executor):
                    namespace=asyncio.run(asyncio.wait_for(execute(),timeout=60))
                self.assertEqual(namespace['evaluation']['status'],'complete')
                self.assertEqual(namespace['evaluation']['scores'],{'faithfulness':1.0,'factual_correctness_recall':1.0})
                records=list((root/'outputs').glob('*/run.json'))
                self.assertEqual(len(records),1)
            finally:
                os.chdir(cwd)
        extraction=[r for r in service.requests if r['model'] in ['mock4b','mock9b']]
        self.assertEqual(len(extraction),2)
        self.assertEqual(extraction[0]['messages'][1]['content'],SOURCE)
        self.assertEqual(extraction[0]['repetition_penalty'],1.1)
        user=json.loads(extraction[1]['messages'][1]['content'])
        self.assertEqual(set(user),{'SOURCE_PASSAGE','ENTITY_CONCEPT_LIST'})
        self.assertEqual(extraction[1]['max_tokens'],4096)
        self.assertEqual(extraction[1]['structured_outputs']['grammar'],fcp.prompt('triples.ebnf'))
        self.assertTrue(any(r['model']=='mockjudge' for r in service.requests))


if __name__=='__main__':unittest.main()
