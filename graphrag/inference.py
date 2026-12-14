"""Thin OpenAI transport and export adapter for Microsoft's GraphExtractor 2.7.0."""
import copy
import hashlib
import importlib.metadata
import inspect

from openai import AsyncOpenAI
from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
from graphrag.language_model.response.base import BaseModelOutput, BaseModelResponse
from graphrag.prompts.index.extract_graph import GRAPH_EXTRACTION_PROMPT, LOOP_PROMPT

GRAPHRAG_VERSION = "2.7.0"
UPSTREAM_COMMIT = "fdb7e3835badc483f50605db476d8636aeea7156"


# Qwen3.5-9B model card, pinned to the deployed weights revision.
QWEN_DECODE_SOURCE = "https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md"
QWEN_NON_THINKING_DECODE = {
    "temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5,
    "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0,
    "enable_thinking": False,
}


class OpenAIChatAdapter:
    """Implement the achat transport consumed by the official extraction loop."""

    def __init__(self, client, model, max_tokens=16384):
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.calls = []

    async def achat(self, prompt, history=None, **kwargs):
        """Forward full conversation history and retain unmodified model responses."""
        messages = copy.deepcopy(history or []) + [{"role": "user", "content": prompt}]
        reply = await self.client.chat.completions.create(
            model=self.model, messages=messages, seed=42,
            temperature=QWEN_NON_THINKING_DECODE["temperature"],
            top_p=QWEN_NON_THINKING_DECODE["top_p"],
            presence_penalty=QWEN_NON_THINKING_DECODE["presence_penalty"],
            max_tokens=self.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False},
                        "top_k": QWEN_NON_THINKING_DECODE["top_k"],
                        "min_p": QWEN_NON_THINKING_DECODE["min_p"],
                        "repetition_penalty": QWEN_NON_THINKING_DECODE["repetition_penalty"]},
        )
        choice = reply.choices[0]
        raw = choice.message.content or ""
        self.calls.append({"name": kwargs.get("name", "initial"), "messages": messages,
                           "raw": raw, "finish_reason": choice.finish_reason,
                           "model": reply.model, "decoding": dict(QWEN_NON_THINKING_DECODE),
                           "seed": 42, "max_tokens": self.max_tokens,
                           "usage": reply.usage.model_dump() if reply.usage else None})
        if choice.finish_reason != "stop":
            raise RuntimeError(f"Incomplete GraphRAG response: {choice.finish_reason}")
        # 2.7.0 concatenates gleaning responses without a separator and its parser
        # does not strip the completion marker. Normalize only these boundaries;
        # all record parsing, merging and graph construction remain upstream.
        content = raw
        if prompt != LOOP_PROMPT:
            content = raw.replace("<|COMPLETE|>", "##").strip()
            if content and not content.endswith("##"):
                content += "##"
        return BaseModelResponse(
            output=BaseModelOutput(content=content),
            history=messages + [{"role": "assistant", "content": raw}],
        )


def raise_extraction_error(error, stack, details):
    """Prevent upstream's default error callback from silently scoring an empty graph."""
    raise error


def export_graph(graph):
    """Export the undirected graph without inventing directed predicate labels."""
    nodes = [{"name": name, **dict(data)} for name, data in sorted(graph.nodes(data=True))]
    edges = [{"source": source, "target": target, **dict(data)}
             for source, target, data in graph.edges(data=True)]
    edges.sort(key=lambda edge: (edge["source"], edge["target"]))
    triples = []
    for edge in edges:
        # Upstream merges several descriptions of an edge with newlines.
        for description in sorted(set(edge.get("description", "").splitlines())):
            if description.strip():
                triples.append([edge["source"], description, edge["target"]])
    edge_claims = list(dict.fromkeys(description for _, description, _ in triples))
    node_claims = sorted({line for node in nodes
                          for line in node.get("description", "").splitlines() if line.strip()})
    return {"directed": False, "nodes": nodes, "edges": edges, "triples": triples,
            "placeholder_nodes": [n["name"] for n in nodes if not n.get("type")],
            "relations_response": "\n".join(edge_claims),
            "graph_response": "\n".join(dict.fromkeys(edge_claims + node_claims))}


async def extract_graph(config, source, entity_types, max_gleanings=1, max_tokens=16384, chunks=None):
    """Run the official prompt, gleaning loop, parser and graph builder on one passage."""
    if importlib.metadata.version("graphrag") != GRAPHRAG_VERSION:
        raise RuntimeError("This adapter requires graphrag==2.7.0")
    if not source.strip() or not entity_types:
        raise ValueError("A nonempty source and entity type whitelist are required")
    if not isinstance(max_gleanings, int) or not 0 <= max_gleanings <= 2:
        raise ValueError("Use max_gleanings between 0 and 2")
    async with AsyncOpenAI(base_url=config["base_url"], api_key=config["api_key"],
                           timeout=3600, max_retries=0) as client:
        adapter = OpenAIChatAdapter(client, config["model"], max_tokens)
        extractor = GraphExtractor(model_invoker=adapter, max_gleanings=max_gleanings,
                                   on_error=raise_extraction_error)
        try:
            result = await extractor(chunks if chunks is not None else [source], {"entity_types": entity_types})
        except Exception as error:
            error.graph_calls = adapter.calls
            raise
    exported = export_graph(result.output)
    allowed = {name.upper() for name in entity_types}
    exported.update(
        source=source, calls=adapter.calls, source_docs=result.source_docs,
        invalid_entity_types=[n for n in exported["nodes"] if n.get("type") and n["type"] not in allowed],
        provenance={"graphrag_version": GRAPHRAG_VERSION, "upstream_commit": UPSTREAM_COMMIT,
                    "extractor_sha256": hashlib.sha256(inspect.getsource(GraphExtractor).encode()).hexdigest(),
                    "prompt_sha256": hashlib.sha256(GRAPH_EXTRACTION_PROMPT.encode()).hexdigest(),
                    "model": config["model"], "entity_types": entity_types,
                    "max_gleanings": max_gleanings, "max_tokens": max_tokens,
                    "decoding": dict(QWEN_NON_THINKING_DECODE), "seed": 42,
                    "decoding_source": QWEN_DECODE_SOURCE,
                    "boundary_normalization": "completion markers and response joins only"},
    )
    return exported

if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline import main
    main('graphrag')
