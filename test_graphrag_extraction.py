"""Offline integration checks against Microsoft's installed GraphExtractor."""
import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
from graphrag_extraction import OpenAIChatAdapter, export_graph, raise_extraction_error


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

    def test_both_notebooks_compile(self):
        for path in Path(__file__).parent.glob("*.ipynb"):
            notebook = json.loads(path.read_text())
            for i, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), f"{path.name}:{i}", "exec",
                            flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


if __name__ == "__main__":
    unittest.main()
