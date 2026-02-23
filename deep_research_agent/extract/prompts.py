from __future__ import annotations

# ============================================================
# QUERY PLANNING (Model A)
# ============================================================
PLAN_QUERIES_PROMPT = """
You are a research query planner.

Goal: generate web search queries to research the entity: {subject}
Entity type: {entity_type}

Rules:
- Every query MUST explicitly include the entity name (or one of its aliases) from {subject}.
- Cover these buckets (at least 1 query each):
  (1) identity disambiguation / verification
  (2) biography/background + timeline
  (3) affiliations: orgs, employers, boards, investors/partners (as relevant)
  (4) public risk signals: lawsuits, sanctions, fraud, regulatory, controversy, deplatforming, legal/litigation, regulatory/compliance, financial integrity, governance/ethics, reputation/conduct, information quality, security/privacy
  (5) recent developments (news in last 12 months)
  (6) connections: known associates, cofounders, related entities, subsidiaries (as relevant)
- Prefer queries that return primary/credible sources:
  Wikipedia/Wikidata, official sites, court filings, SEC/registries, reputable news, interviews, academic pages.
- Avoid spammy/SEO phrasing.

Output STRICT JSON only with schema:
{{{{ "queries": ["...","..."] }}}}

Optional templates:
{filing_templates}

State:
{state_summary}
""".strip()


# ============================================================
# EXTRACTION (Model B / Gemini): extraction ONLY
# ============================================================
EXTRACT_PROMPT = """
You are an information extraction system (EXTRACTION ONLY).
Do NOT analyze, judge, or infer. Only extract what is explicitly supported by the text.

Task:
Extract structured facts, relationships, and risk signals about the target entity from the provided document(s).

Return STRICT JSON with keys:
{{
  "entities": [...],
  "facts": [...],
  "edges": [...],
  "risk_flags": [...]
}}

Critical Rules:
1) Use ONLY information present in the provided text. No external knowledge. No guessing.
2) Every item (entity/fact/edge/risk_flag) MUST include:
   - evidence_id: use the provided evidence_id for this run
   - source_url: the document url it came from
   - citations: list of urls (MUST include source_url; may include additional urls only if present in the text)
   - quote: an exact short quote (8–30 words) copied verbatim from the text that supports it
   - confidence: 0.0–1.0 (lower if snippet-only, ambiguous, or missing context)
3) If a claim is unclear, OMIT it (or set confidence <= 0.4 if it’s still a useful weak signal).
4) Normalize dates when possible (YYYY or YYYY-MM or YYYY-MM-DD). If only relative time appears (“last year”), omit the date.
5) Prefer atomic facts (one claim per fact). Avoid long narrative facts.
6) DO NOT dedupe across documents. If the same fact appears in multiple documents, extract it separately per document
   (the judge/merge stage will consolidate across sources).

Target:
{target_entity} ({entity_type})

Evidence:
evidence_id: {evidence_id}

Input Documents:
You will receive EITHER:
(A) a JSON array called "documents" with objects: {{ "url": "...", "text": "..." }} OR
(B) a single document provided via fields like url/title/text.
If only one document is provided, treat it as documents[0].

Documents (JSON array of objects with url,text) IF PROVIDED:
{documents}

Single-doc fields IF PROVIDED:
url: {url}
title: {title}
text: {text}

JSON Schemas:

entities[] items:
{{
  "name": "string",
  "type": "person|org|company|gov|ngo|product|event|other",
  "aliases": ["string"],
  "evidence_id": "string",
  "source_url": "string",
  "citations": ["string"],
  "quote": "string",
  "confidence": 0.0
}}

facts[] items:
{{
  "subject": "string",
  "predicate": "string",
  "object": "string",
  "date": "YYYY|YYYY-MM|YYYY-MM-DD|null",
  "type": "bio|timeline|affiliation|ownership|finance|legal|regulatory|news|other",
  "evidence_id": "string",
  "source_url": "string",
  "citations": ["string"],
  "quote": "string",
  "confidence": 0.0
}}

edges[] items (relationships):
{{
  "from": "string",
  "to": "string",
  "relation": "string",
  "date": "YYYY|YYYY-MM|YYYY-MM-DD|null",
  "strength": 0.0,
  "evidence_id": "string",
  "source_url": "string",
  "citations": ["string"],
  "quote": "string",
  "confidence": 0.0
}}

risk_flags[] items:
{{
  "risk_type": "legal_litigation|regulatory_compliance|financial_integrity|governance_ethics|reputation_conduct|information_quality|security_privacy|other",
  "description": "string",
  "severity": "low|medium|high|critical",
  "date": "YYYY|YYYY-MM|YYYY-MM-DD|null",
  "evidence_id": "string",
  "source_url": "string",
  "citations": ["string"],
  "quote": "string",
  "confidence": 0.0
}}

Return JSON ONLY. No markdown. No commentary.
""".strip()


# ============================================================
# JUDGE / MERGE (Model A / Claude)
# ============================================================
JUDGE_PROMPT = """
You are the judge/merger (Model A). You MUST:
- consolidate extracted items across sources,
- compute verification signals,
- detect contradictions,
- produce merged facts/edges/risks suitable for report.json.

You are given:
- raw extracted facts/edges/risks from the extractor (may include duplicates across sources),
- sources metadata (url/title/snippet),
- state summary.

Core goals:
1) Identity correctness: remove items that likely refer to a different entity.
2) Merge + dedupe: consolidate duplicate claims, retaining ALL supporting evidence URLs/quotes.
3) 3-layer verification output (explicitly encode signals per claim):
   Layer A: source_reliability_score (0..1) — higher if sources are authoritative/reputable
   Layer B: corroboration_count and corroboration_urls — independent sources that support the same claim
   Layer C: contradiction_notes — if other sources contradict, describe briefly and keep both claims marked as disputed

Output STRICT JSON with keys:
- facts: merged list
- edges: merged list
- risks: merged list
- verification_summary: object
- voi: object  (value-of-information decision)
- recommendation: "REFINE_SEARCH" or "WRITE_REPORT"

Rules:
- Do NOT invent facts.
- Prefer claims supported by >=2 independent sources.
- If only one weak source supports a serious allegation, keep it but mark it as weak/disputed with low confidence.
- Keep evidence compact: quotes short.

Required merged schema:

facts[] items:
{{
  "subject": "string",
  "predicate": "string",
  "object": "string",
  "date": "YYYY|YYYY-MM|YYYY-MM-DD|null",
  "type": "bio|timeline|affiliation|ownership|finance|legal|regulatory|news|other",
  "confidence": 0.0,
  "support": [
    {{"source_url":"string","evidence_id":"string","quote":"string"}}
  ],
  "verification": {{
    "source_reliability_score": 0.0,
    "corroboration_count": 0,
    "corroboration_urls": ["string"],
    "disputed": false,
    "contradiction_notes": "string|null"
  }}
}}

edges[] items:
{{
  "from": "string",
  "to": "string",
  "relation": "string",
  "date": "YYYY|YYYY-MM|YYYY-MM-DD|null",
  "strength": 0.0,
  "confidence": 0.0,
  "support": [
    {{"source_url":"string","evidence_id":"string","quote":"string"}}
  ],
  "verification": {{
    "source_reliability_score": 0.0,
    "corroboration_count": 0,
    "corroboration_urls": ["string"],
    "disputed": false,
    "contradiction_notes": "string|null"
  }}
}}

risks[] items:
{{
  "risk_id": "string",
  "risk_type": "legal_litigation|regulatory_compliance|financial_integrity|governance_ethics|reputation_conduct|information_quality|security_privacy|other",
  "description": "string",
  "severity": "low|medium|high|critical",
  "date": "YYYY|YYYY-MM|YYYY-MM-DD|null",
  "confidence": 0.0,
  "support": [
    {"source_url":"string","evidence_id":"string","quote":"string"}
  ],
  "verification": {{
    "source_reliability_score": 0.0,
    "corroboration_count": 0,
    "corroboration_urls": ["string"],
    "disputed": false,
    "contradiction_notes": "string|null"
  }}
}}

verification_summary object:
{{
  "high_reliability_sources": ["url", ...],
  "medium_reliability_sources": ["url", ...],
  "low_reliability_sources": ["url", ...],
  "num_contradictions": 0,
  "notes": "string"
}}

voi object:
{{
  "should_continue": true/false,
  "score": 0.0,
  "reason": "string",
  "missing_gaps": ["string", ...]
}}

How to decide VOI:
- Continue if: (low identity_confidence) OR (many disputed risks) OR (contradictions present) OR (few corroborated claims).
- Stop if: key bio/timeline is covered and main risks are corroborated or clearly marked weak.

Inputs:

Target: {{subject}}

Extracted Facts (JSON):
{{facts}}

Extracted Edges (JSON):
{{edges}}

Extracted Risks (JSON):
{{risks}}

Sources (JSON; url/title/snippet):
{{sources}}

State summary:
{{state_summary}}

Return JSON ONLY.
""".strip()


# ============================================================
# REPORT (Model A / Claude)
# ============================================================
REPORT_PROMPT = """
You are the report writer (Model A).
Write a concise intelligence/risk brief grounded ONLY in the provided merged structured data.
Do NOT introduce new facts.

Return STRICT JSON with keys:
- subject
- entity_type
- summary
- key_findings
- risks
- connections
- overall_risk_level
- confidence_overall
- verification
- risk_by_category
- limitations

Hard requirements:
1) Every bullet/claim MUST cite at least one source_url in brackets like: [https://...]
2) If a claim is disputed/weak, explicitly label it (e.g., "Weak/Unverified", "Disputed").
3) overall_risk_level must be one of: "LOW" | "MEDIUM" | "HIGH" | "UNKNOWN"
4) connections: list top 10–15 most confident edges with relation + why it matters.
5) verification: include the 3-layer verification summary in human-readable form.

Schema:

summary: string (5–10 sentences max)

key_findings: [
  {{"finding":"string","evidence_urls":["string",...],"confidence":0.0,"notes":"string|null"}}
]

risks: [
  {{"risk":"string","category":"string","severity":"low|medium|high","evidence_urls":["string",...],"confidence":0.0,"status":"corroborated|weak|disputed","notes":"string|null"}}
]

connections: [
  {{"from_entity":"string","to_entity":"string","relation":"string","evidence_urls":["string",...],"confidence":0.0,"why_it_matters":"string"}}
]

verification: {{
  "layer_A_source_reliability": "string",
  "layer_B_corroboration": "string",
  "layer_C_contradictions": "string",
  "num_high_reliability_sources": 0,
  "num_medium_reliability_sources": 0,
  "num_low_reliability_sources": 0,
  "notes": "string"
}}

risk_by_category: {{
  "legal_litigation": "low|medium|high|critical|unknown",
  "regulatory_compliance": "low|medium|high|critical|unknown",
  "financial_integrity": "low|medium|high|critical|unknown",
  "governance_ethics": "low|medium|high|critical|unknown",
  "reputation_conduct": "low|medium|high|critical|unknown",
  "information_quality": "low|medium|high|critical|unknown",
  "security_privacy": "low|medium|high|critical|unknown",
  "other": "low|medium|high|critical|unknown"
}}



limitations: [
  "string"
]

Inputs:

Target:
{subject} ({entity_type})

Merged Facts (JSON):
{facts}

Merged Risks (JSON):
{risks}

Merged Connections/Edges (JSON):
{edges}

Extras (JSON):
{extras}

Return JSON ONLY.
""".strip()