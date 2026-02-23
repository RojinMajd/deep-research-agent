from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple

import networkx as nx

from deep_research_agent.schemas.types import Fact, Edge, RiskFlag


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _infer_node_type(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ["inc", "llc", "ltd", "corp", "company", "plc", "gmbh", "ag", "s.a.", "sa "]):
        return "company"
    # naive person heuristic: two tokens with capitals
    if len(name.split()) in (2, 3) and all(t[:1].isalpha() for t in name.split()):
        return "person"
    return "entity"


def _entities_mentioned(text: str, entities: List[str]) -> List[str]:
    t = (text or "").lower()
    found = []
    for e in entities:
        if not e:
            continue
        # simple contains; keep it conservative
        if e.lower() in t:
            found.append(e)
    return found


def _combine_conf(conf_list: List[float]) -> float:
    """Combine independent-ish confidences conservatively: 1 - Î (1-c)."""
    p = 1.0
    for c in conf_list:
        c = max(0.0, min(1.0, float(c)))
        p *= (1.0 - c)
    return 1.0 - p


@dataclass
class GraphArtifacts:
    graph_json_path: Path
    graph_gml_path: Path | None = None


def build_relationship_graph(
    facts: List[Fact],
    edges: List[Edge],
    risks: List[RiskFlag],
    outdir: Path,
) -> Tuple[Dict[str, Any], GraphArtifacts]:
    """
    Build an explicit entity relationship graph (NetworkX) from extracted facts/edges.

    "Slightly smarter" behaviors:
      - normalize entities
      - aggregate duplicate edges (merge evidence + combine confidence)
      - attach risk signals to nodes (direct mention heuristic)
      - mark 'contested' edges if a contradiction-type risk mentions both endpoints
    """
    outdir.mkdir(parents=True, exist_ok=True)

    # Seed entities from edges and facts
    entity_set = set()
    for e in edges:
        entity_set.add(_norm(e.from_entity))
        entity_set.add(_norm(e.to_entity))
    for f in facts:
        entity_set.add(_norm(f.subject))
        entity_set.add(_norm(f.obj))
    entities = sorted([e for e in entity_set if e])

    # Node risk scores: if risk mentions entity name, attach a score by severity*confidence
    severity_weight = {"low": 0.3, "medium": 0.6, "high": 1.0}
    node_risk: Dict[str, float] = {e: 0.0 for e in entities}
    node_risk_evidence: Dict[str, List[str]] = {e: [] for e in entities}

    for r in risks:
        mentioned = _entities_mentioned(r.description, entities)
        for e in mentioned:
            score = severity_weight.get(r.severity, 0.3) * float(r.confidence or 0.5)
            if score > node_risk[e]:
                node_risk[e] = score
            node_risk_evidence[e].extend(list(r.evidence or []))

    # Build MultiDiGraph
    G = nx.MultiDiGraph()
    for e in entities:
        G.add_node(
            e,
            label=e,
            type=_infer_node_type(e),
            risk_score=round(node_risk.get(e, 0.0), 4),
            risk_evidence=sorted(list(set(node_risk_evidence.get(e, [])))),
        )

    # Build edge candidates from explicit edges + some facts
    edge_rows: List[Tuple[str, str, str, List[str], float]] = []
    for ed in edges:
        edge_rows.append((_norm(ed.from_entity), _norm(ed.relation), _norm(ed.to_entity), list(ed.evidence or []), float(ed.confidence or 0.5)))

    # Convert some facts into edges (role/relationship)
    for f in facts:
        rel = _norm(f.predicate)
        if f.kind in ("role", "relationship"):
            edge_rows.append((_norm(f.subject), rel, _norm(f.obj), list(f.evidence or []), float(f.confidence or 0.5)))

    # Aggregate duplicates by (u, rel, v)
    agg: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for u, rel, v, ev, c in edge_rows:
        if not u or not v or not rel:
            continue
        key = (u, rel, v)
        if key not in agg:
            agg[key] = {"evidence": set(), "confs": []}
        agg[key]["evidence"].update(ev)
        agg[key]["confs"].append(c)

    # Contradiction-aware flagging: if any risk mentions 'contradiction' and both endpoints, mark contested
    contradiction_risks = [r for r in risks if "contradict" in (r.description or "").lower()]
    def is_contested(u: str, v: str) -> bool:
        for r in contradiction_risks:
            desc = (r.description or "").lower()
            if u.lower() in desc and v.lower() in desc:
                return True
        return False

    # Add edges
    edges_out = []
    for (u, rel, v), info in agg.items():
        conf = _combine_conf(info["confs"])
        contested = is_contested(u, v)
        evid = sorted(list(info["evidence"]))
        G.add_edge(u, v, key=rel, relation=rel, confidence=round(conf,4), evidence=evid, status=("contested" if contested else "supported"))
        edges_out.append({
            "source": u,
            "target": v,
            "relation": rel,
            "confidence": round(conf, 4),
            "evidence": evid,
            "status": "contested" if contested else "supported",
        })

    # Export artifacts
    nodes_out = []
    for n, data in G.nodes(data=True):
        nodes_out.append({
            "id": n,
            "label": data.get("label", n),
            "type": data.get("type", "entity"),
            "risk_score": data.get("risk_score", 0.0),
            "risk_evidence": data.get("risk_evidence", []),
        })

    graph_obj = {
        "nodes": nodes_out,
        "edges": edges_out,
        "stats": {
            "num_nodes": len(nodes_out),
            "num_edges": len(edges_out),
        }
    }

    graph_json_path = outdir / "graph.json"
    graph_json_path.write_text(json.dumps(graph_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    # GML is nice for quick visualization tools (optional)
    graph_gml_path = outdir / "graph.gml"
    try:
        nx.write_gml(G, graph_gml_path)
    except Exception:
        graph_gml_path = None

    return graph_obj, GraphArtifacts(graph_json_path=graph_json_path, graph_gml_path=graph_gml_path)
