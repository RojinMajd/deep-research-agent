
from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Literal, Optional, Dict, Any

EntityType = Literal["person","company"]

class Source(BaseModel):
    source_id: str
    url: str
    title: str | None = None
    snippet: str | None = None
    domain: str | None = None
    retrieved_text: str | None = None
    reliability: Literal["high","medium","low"] = "medium"
    reliability_reason: str | None = None

class Fact(BaseModel):
    fact_id: str
    kind: Literal["role","relationship","financial","event","bio","other"]
    subject: str
    predicate: str
    obj: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    evidence: List[str] = Field(default_factory=list)  # source_ids
    confidence: float = 0.5

class RiskFlag(BaseModel):
    risk_id: str
    risk_type: Literal["legal","regulatory","financial","reputational","governance","operational","security","other"]
    severity: Literal["low","medium","high"]
    description: str
    evidence: List[str] = Field(default_factory=list)
    confidence: float = 0.5

class Edge(BaseModel):
    from_entity: str
    relation: str
    to_entity: str
    evidence: List[str] = Field(default_factory=list)
    confidence: float = 0.5



class Lead(BaseModel):
    lead_id: str
    entity: str
    entity_type: Literal["person","company","org","event","other"] = "other"
    score: float = 0.5
    reason: str | None = None
    evidence: List[str] = Field(default_factory=list)

class RubricVOI(BaseModel):
    coverage: float = Field(ge=0, le=1)
    source_quality: float = Field(ge=0, le=1)
    identity_confidence: float = Field(ge=0, le=1)
    novelty_remaining: float = Field(ge=0, le=1)
    p_new_info: float = Field(ge=0, le=1)
    expected_impact: float = Field(ge=0, le=1)
    uncertainty: float = Field(ge=0, le=1)
    estimated_cost: float = Field(ge=0, le=1)
    voi: float
    recommendation: Literal["REFINE_SEARCH","WRITE_REPORT"]
    reason: str

class Report(BaseModel):
    entity: str
    entity_type: EntityType
    risk_by_category: dict[str, str] = {}
    summary: str
    key_findings: List[str] = Field(default_factory=list)
    facts: List[Fact] = Field(default_factory=list)
    risks: List[RiskFlag] = Field(default_factory=list)
    connections: List[Edge] = Field(default_factory=list)
    sources: List[Source] = Field(default_factory=list)
    overall_risk_level: Literal["low","medium","high","unknown"] = "unknown"
    limitations: List[str] = Field(default_factory=list)
