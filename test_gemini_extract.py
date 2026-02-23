import json, uuid
from deep_research_agent.llm.registry import get_model_b
from deep_research_agent.graph.workflow import call_llm_text, parse_json_loose, safe_format
from deep_research_agent.extract.prompts import EXTRACT_PROMPT

subject = "Sam Altman"
entity_type = "person"
evidence_id = "test_" + uuid.uuid4().hex[:8]

documents = json.dumps([
    {
        "url": "https://example.com",
        "text": "Sam Altman is CEO of OpenAI. He was president of Y Combinator."
    }
], ensure_ascii=False)

prompt = safe_format(
    EXTRACT_PROMPT,
    target_entity=subject,
    entity_type=entity_type,
    evidence_id=evidence_id,
    documents=documents,
)

m = get_model_b()
raw = call_llm_text(m, prompt)

print("RAW OUTPUT:\n", raw[:800], "\n")

obj = parse_json_loose(raw, fallback={})
print("PARSED KEYS:", list(obj.keys()) if isinstance(obj, dict) else type(obj))
print("facts:", len(obj.get("facts", [])) if isinstance(obj, dict) else None)
print("edges:", len(obj.get("edges", [])) if isinstance(obj, dict) else None)
print("risk_flags:", len(obj.get("risk_flags", [])) if isinstance(obj, dict) else None)
