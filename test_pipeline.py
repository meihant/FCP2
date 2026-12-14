"""Offline integration checks against Microsoft's installed GraphExtractor."""
import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
from pipeline import backend
_graph = backend('graphrag')
OpenAIChatAdapter, export_graph, raise_extraction_error = _graph.OpenAIChatAdapter, _graph.export_graph, _graph.raise_extraction_error


class FakeClient:
    def __init__(self, outputs, finish_reason="stop"):
        self.outputs = iter(outputs)
        self.messages = []
        self.requests = []
        self.finish_reason = finish_reason
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs):
        self.messages.append(kwargs["messages"])
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=next(self.outputs)),
            finish_reason=self.finish_reason)], model="test", usage=None)


class IntegrationTests(unittest.TestCase):
    def run_graph(self, outputs, gleanings=1, finish_reason="stop"):
        client = FakeClient(outputs, finish_reason)
        adapter = OpenAIChatAdapter(client, "test")
        extractor = GraphExtractor(model_invoker=adapter, max_gleanings=gleanings,
                                   on_error=raise_extraction_error)
        result = asyncio.run(extractor(["Ada works at ACME. ACME is in Oslo."],
                                       {"entity_types": ["person", "organization", "geo"]}))
        return export_graph(result.output), client, adapter

    def test_official_gleaning_keeps_first_record_and_history(self):
        initial = '("entity"<|>Ada<|>person<|>Ada works at ACME.)<|COMPLETE|>'
        continuation = ('("entity"<|>ACME<|>organization<|>ACME is in Oslo.)##'
                        '("relationship"<|>Ada<|>ACME<|>Ada works at ACME.<|>8)<|COMPLETE|>')
        result, client, adapter = self.run_graph([initial, continuation])
        self.assertEqual({n["name"] for n in result["nodes"]}, {"ADA", "ACME"})
        self.assertEqual(result["triples"], [["ADA", "Ada works at ACME.", "ACME"]])
        self.assertEqual(client.messages[1][1]["content"], initial)
        self.assertEqual(len(adapter.calls), 2)
        self.assertEqual(result["edges"][0]["weight"], 8)

    def test_qwen_official_decode_reaches_initial_and_gleaning_requests(self):
        _, client, adapter = self.run_graph(["<|COMPLETE|>", "<|COMPLETE|>"])
        for request in client.requests:
            self.assertEqual(request["temperature"], 0.7)
            self.assertEqual(request["top_p"], 0.8)
            self.assertEqual(request["presence_penalty"], 1.5)
            self.assertEqual(request["max_tokens"], 16384)
            self.assertEqual(request["extra_body"], {
                "chat_template_kwargs": {"enable_thinking": False},
                "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0})
        self.assertEqual(adapter.calls[1]["decoding"]["temperature"], 0.7)

    def test_upstream_placeholders_are_visible(self):
        result, _, _ = self.run_graph([
            '("relationship"<|>Ada<|>ACME<|>Ada works at ACME.<|>8)<|COMPLETE|>'
        ], gleanings=0)
        self.assertEqual(result["placeholder_nodes"], ["ACME", "ADA"])
        self.assertFalse(result["directed"])

    def test_loopcheck_stops_official_loop(self):
        _, client, _ = self.run_graph(["<|COMPLETE|>", "<|COMPLETE|>", "N"], gleanings=2)
        self.assertEqual(len(client.messages), 3)

    def test_loopcheck_yes_permits_second_glean(self):
        result, client, _ = self.run_graph([
            "<|COMPLETE|>", "<|COMPLETE|>", "Y",
            '("entity"<|>Ada<|>person<|>Ada works at ACME.)<|COMPLETE|>',
        ], gleanings=2)
        self.assertEqual(len(client.messages), 4)
        self.assertEqual(result["nodes"][0]["name"], "ADA")

    def test_truncation_fails_instead_of_scoring_partial_graph(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.run_graph(["partial"], finish_reason="length")

    def test_node_claims_are_not_counted_as_relationship_claims(self):
        result, _, _ = self.run_graph([
            '("entity"<|>Ada<|>person<|>Ada works at ACME.)<|COMPLETE|>'
        ], gleanings=0)
        self.assertEqual(result["relations_response"], "")
        self.assertEqual(result["graph_response"], "Ada works at ACME.")

import copy,json,tempfile,unittest
from pathlib import Path
from evaluation import summarize,select_documents,METHODS

class PairedTests(unittest.TestCase):
    def test_same_ids_for_both_metrics_exclude_length_and_partial_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows=[{'id':str(i),'source_sha256':str(i)} for i in range(4)]
            (root/'sources.json').write_text(json.dumps(rows))
            template={'complete':True,'result':{'baseline':{'attempts':[{'finish_reason':'stop'}],'response':'a'},'graph':{'relations_response':'a'}}}
            for row in rows:
                p=root/'records'/row['id'];p.mkdir(parents=True)
                v=copy.deepcopy(template);v['source_sha256']=row['source_sha256']
                if row['id']=='2':v={'complete':False,'error':'length'}
                if row['id']=='3':v['result']['baseline']['attempts'][0]['finish_reason']='length'
                (p/'extract.json').write_text(json.dumps(v))
                for m in METHODS:
                    scores={'factual_precision':.5 if m==METHODS[0] else .75,'context_recall':.4 if m==METHODS[0] else .8}
                    if row['id']=='1' and m!=METHODS[0]:scores.pop('context_recall')
                    (p/(m+'.json')).write_text(json.dumps({'scores':scores,'errors':{}}))
            result=summarize(root)
            self.assertEqual(result['joint_extraction_documents'],2)
            self.assertEqual(len(result['extraction_exclusions']),2)
            for comparison in result['comparisons'].values():
                self.assertEqual(comparison['ids'],['0'])
                self.assertEqual(comparison['metrics']['factual_precision']['delta_pp'],25)
                self.assertEqual(comparison['metrics']['context_recall']['delta_pp'],40)
            path=root/'records/0/extract.json';v=json.loads(path.read_text());v['source_sha256']='wrong';path.write_text(json.dumps(v))
            with self.assertRaisesRegex(ValueError,'identity'):select_documents(root,rows)

if __name__=='__main__':unittest.main()
