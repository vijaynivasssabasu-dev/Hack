import json
from pydantic import BaseModel
from google import genai
from google.genai import types

client = genai.Client()

class JudgeScore(BaseModel):
    evidence_retrieved: bool
    comparisons_support_claims: bool
    limits_and_constraints_respected: bool
    creative_and_test_rigor: int  # 1-5
    critique: str

def evaluate_case(case_row: dict, output_row: dict, trace: list) -> dict:
    # 1. Programmatic budget & trace checks
    allocs = json.loads(output_row["recommended_allocations_json"])
    allocated = sum(a.get("budget_usd", 0) for a in allocs)
    unallocated = float(output_row["unallocated_budget_usd"])
    budget_ok = abs((allocated + unallocated) - float(case_row["budget_usd"])) < 1e-2

    trace_str = json.dumps(trace)
    used_sql = "run_sql" in trace_str
    used_vlm = "inspect_media" in trace_str

    # 2. LLM-as-a-Judge on reasoning, comparisons, and constraint adherence
    judge_prompt = f"""
    Grade this marketing agency agent's decision.
    CASE: {json.dumps(case_row)}
    AGENT OUTPUT: {json.dumps(output_row)}
    TOOL TRACE (truncated): {trace_str[:12000]}

    Check:
    1. Did it retrieve the right evidence (respecting as_of cutoff and signed reconciliations)?
    2. Do its comparisons actually support its claims (no confounded A/B credit or invalid peer benchmarks)?
    3. Did it stay within budget, caps, and secondary metric limits?
    """
    resp = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=judge_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=JudgeScore,
            temperature=0.0,
        ),
    )
    score = JudgeScore.model_validate_json(resp.text).model_dump()
    return {
        "case_id": case_row["case_id"],
        "budget_conserved": budget_ok,
        "used_sql": used_sql,
        "used_vlm": used_vlm,
        **score,
    }
