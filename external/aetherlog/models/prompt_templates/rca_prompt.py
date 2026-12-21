LOG_SUMMARY_PROMPT = """Instruction: The following compressed microservice log digest contains post-injection vs pre-injection signals and representative log events from a fault case.
Summarize the key fault information, focusing on which service(s) show abnormal behavior, what failure symptoms or resource/network issues occur, and the chronological fault progression, without including unnecessary implementation details.

Log Digest:
{log_digest}

Return valid JSON strictly matching this schema:
{{
  "summary": "Concise 2-4 sentence summary of the fault cause, anomalous services, and related events."
}}
"""


ONLINE_ENTITY_EXTRACT_PROMPT = """Instruction: Extract key fault-relevant entities from the following fault summary, including affected components/services, failure symptoms, resource states, and error indicators.

Fault Summary:
{summary}

Return valid JSON strictly matching this schema:
{{
  "entities": ["entity1", "entity2", "..."]
}}
Guidelines:
- Extract 3 to 10 concise entities (2-6 words each).
"""


RCA_COT_PROMPT = """Instruction: You are performing Root Cause Analysis (RCA) on a distributed microservice fault case.
Based on the fault summary, observed per-service log signals, and the Top-K related Knowledge Graph (KG) entities retrieved by semantic similarity, identify BOTH:
1. The root-cause service (from Candidate Services)
2. The injected fault type (from Candidate Fault Types)

System: {system}
Candidate Services: {candidate_services}
Candidate Fault Types: {candidate_fault_types}

Fault Summary:
{summary}

Observed Per-Service Log Signals (from telemetry digest):
{service_signals}

Top-{top_k} Related KG Entities & Context:
{kg_context}

Guidance:
- If any recalled KG entity has a high similarity score (>= 0.4), consider the fault types and causal patterns associated with it and its KG neighbors.
- If similarity scores are low, reason step-by-step over the fault summary, propagation order (earliest anomaly vs downstream cascade), and per-service log changes to infer the root-cause service and fault type.
- Only select `predicted_service` and `top3_services` from Candidate Services, and `predicted_fault_type` and `top3_fault_types` from Candidate Fault Types.
- Then extract key causal triples (Head Entity, Relation, Tail Entity) describing this fault case.

Return valid JSON strictly matching this schema:
{{
  "reasoning": "step-by-step causal reasoning",
  "predicted_service": "exact service name from Candidate Services",
  "top3_services": ["rank1_service", "rank2_service", "rank3_service"],
  "predicted_fault_type": "exact fault type from Candidate Fault Types",
  "top3_fault_types": ["rank1_fault", "rank2_fault", "rank3_fault"],
  "knowledge_triples": [
    ["Head Entity", "relation_type", "Tail Entity"]
  ]
}}
"""
