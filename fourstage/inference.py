"""Extract inventories independently, build triples, then revise them with Qwen3.5-9B."""
import json
import re
from pathlib import Path

from openai import OpenAI

# BEGIN SELECTED SETTINGS
ENTITY_SCHEMA = {'type': 'object',
 'properties': {'entities': {'type': 'array', 'items': {'type': 'string'}}},
 'required': ['entities'],
 'additionalProperties': False}
PREDICATE_SCHEMA = {'type': 'object',
 'properties': {'relations': {'type': 'array',
                              'items': {'type': 'object',
                                        'properties': {'relation': {'type': 'string'},
                                                       'trigger': {'type': 'string'}},
                                        'required': ['relation', 'trigger'],
                                        'additionalProperties': False}}},
 'required': ['relations'],
 'additionalProperties': False}
TRIPLE_SCHEMA = {'type': 'object',
 'properties': {'triples': {'type': 'array',
                            'items': {'type': 'array',
                                      'items': {'type': 'string'},
                                      'minItems': 3,
                                      'maxItems': 3}}},
 'required': ['triples'],
 'additionalProperties': False}

SETTINGS = {
    "entity": {
        "prompt": 'List all explicitly mentioned entities, items and concepts as complete noun phrases using source wording. Exclude standalone verbs and sentences. Return deduplicated JSON {"entities": [...]}.',
        "decode": {'temperature': 0.2, 'top_p': 0.8, 'presence_penalty': 0.0, 'top_k': 20, 'min_p': 0.0, 'repetition_penalty': 1.05},
        "schema": ENTITY_SCHEMA,
    },
    "predicate": {
        "prompt": 'List distinct predicates for actions and attributes in SOURCE. Use short snake_case labels (1–4 words) without subject or object. Keep direction, negation and modality. Copy a short exact trigger for each. Example format: {"relations":[{"relation":"does_not_own","trigger":"does not own"}]}.',
        "decode": {'temperature': 0.7, 'top_p': 0.8, 'presence_penalty': 1.5, 'top_k': 20, 'min_p': 0.0, 'repetition_penalty': 1.0},
        "schema": PREDICATE_SCHEMA,
    },
    "triple": {
        "prompt": 'Extract each stated fact from SOURCE as ["subject","verb phrase","object"]. Stay close to the original wording. Each triple must read as a complete, supported sentence. Preserve names, attribution, negation, uncertainty, conditions and exact figures. Add, remove or correct ENTITIES and RELATIONS as needed. Return {"triples":[...]} without duplicates.',
        "decode": {'temperature': 0.2, 'top_p': 0.8, 'presence_penalty': 0.0, 'top_k': 20, 'min_p': 0.0, 'repetition_penalty': 1.05},
        "schema": TRIPLE_SCHEMA,
    },
    "reflection": {
        "prompt": 'Audit SOURCE sentence by sentence against TRIPLES. Add uncovered facts; remove unsupported or duplicate assertions; fix pairing, referents, predicates and qualifiers. Use only SOURCE. Do not make changes without a reason. Return the complete revised JSON {"triples": [["subject", "snake_case_relation", "object"]]}.',
        "decode": {'temperature': 0.2, 'top_p': 0.8, 'presence_penalty': 0.0, 'top_k': 20, 'min_p': 0.0, 'repetition_penalty': 1.05},
        "schema": TRIPLE_SCHEMA,
    },
}
# END SELECTED SETTINGS


def grounded(mention, source):
    """Allow changes to whitespace and quotation style in copied source spans."""
    quotes = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})

    def normalize(text):
        return " ".join(text.translate(quotes).split())

    return bool(mention.strip()) and normalize(mention) in normalize(source)


def polarity_ok(item, source):
    """Skip positive hints when all occurrences of the evidence are negated."""
    if re.search(r"(?:^|_)(?:not|no|never|without|cannot|avoid\w*|lack\w*)(?:_|$)", item["relation"]):
        return True
    text = " ".join(source.lower().replace("’", "'").split())
    trigger = " ".join(item["trigger"].lower().replace("’", "'").split())
    negative = r"(?:\b(?:no|not|never|without|cannot)|n't)\b"
    if re.search(negative, trigger):
        return False
    prefix = negative + r"(?:\s+(?:\w+ly|to))?\s+$"
    return any(not re.search(prefix, text[:m.start()]) for m in re.finditer(re.escape(trigger), text))


def generate(client, model, stage, source, **context):
    settings = SETTINGS[stage]
    params = settings["decode"].copy()
    extra = {k: params.pop(k) for k in ("top_k", "min_p", "repetition_penalty")}
    extra.update(chat_template_kwargs={"enable_thinking": False},
                 structured_outputs={"json": settings["schema"]})
    payload = json.dumps({"SOURCE": source, **context}, ensure_ascii=False)
    reply = client.chat.completions.create(
        model=model, seed=42, max_tokens=16384, extra_body=extra,
        messages=[{"role": "system", "content": settings["prompt"]},
                  {"role": "user", "content": payload}], **params)
    choice = reply.choices[0]
    if choice.finish_reason != "stop":
        raise RuntimeError(f"Incomplete {stage} response: {choice.finish_reason}")
    return json.loads(choice.message.content)


def triples(value):
    rows = list(dict.fromkeys(tuple(row) for row in value["triples"]))
    if any(len(row) != 3 or not all(x.strip() for x in row) for row in rows):
        raise ValueError("Invalid triple")
    return rows


def extract_chunk(client, model, source):
    entities = generate(client, model, "entity", source)["entities"]
    relations = generate(client, model, "predicate", source)["relations"]
    entities = [e for e in dict.fromkeys(entities) if grounded(e, source)]
    relations = [r for r in relations if re.fullmatch(r"[a-z][a-z0-9_]*", r["relation"])
                 and grounded(r["trigger"], source) and polarity_ok(r, source)]
    draft = triples(generate(client, model, "triple", source, ENTITIES=entities, RELATIONS=relations))
    result = {"entities": entities, "relations": relations, "stage3": draft}
    try:
        result["stage4"] = triples(generate(client, model, "reflection", source, TRIPLES=draft))
    except Exception as exc:
        # Retain a complete draft even if its revision failed.
        result["reflection_error"] = repr(exc)
    return result


def extract(config, chunks):
    with OpenAI(base_url=config["base_url"], api_key=config["api_key"],
                timeout=1800, max_retries=0) as client:
        attempts = [extract_chunk(client, config["model"], chunk) for chunk in chunks]
    result = {"attempts": attempts}
    for stage in ("stage3", "stage4"):
        if any(stage not in attempt for attempt in attempts):
            result[stage] = {"error": "Incomplete revision"}
            continue
        rows = list(dict.fromkeys(row for attempt in attempts for row in attempt[stage]))
        result[stage] = {"triples": rows, "response": "\n".join(
            f"{s} {r.replace('_', ' ')} {o}." for s, r, o in rows)}
    return result


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline import main
    main("fourstage")
