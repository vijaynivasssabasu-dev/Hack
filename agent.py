from pydantic import BaseModel
from google import genai
from google.genai import types
from tools import WorkspaceTools

client = genai.Client()

# TODO: Match exact column names from problem_statement.md
class OutputRow(BaseModel):
    case_id: str
    campaign_id: str
    recommended_allocations_json: str   # e.g., [{"ad_id": "...", "market": "...", "budget_usd": 100}]
    unallocated_budget_usd: float
    recommendation_summary: str
    creative_or_test_recommendation: str
    what_would_change_the_plan: str

SYSTEM_PROMPT = """
You are a senior marketing analytics & budget-allocation agent.
For each case:
1. Call `list_tables` first, then `run_sql` to fetch the campaign brief, delivery performance, audits, caps, and creative metadata.
2. Strictly respect the case's `as_of` cutoff date—ignore any data or caps effective after `as_of`. Prefer signed reconciliations over operational dashboards.
3. Whenever a question involves creative compliance, visual details, crops, timestamps, or peer creatives, call `inspect_media` on the actual local asset.
4. Use `run_math` for all rate checks, floor projections, net-value calculations, and budget splits.
5. Enforce all secondary metric limits (<= or >=). Leave unsupported spend unallocated and explain what evidence would change the plan.
"""

def solve_case(case_row: dict, tools: WorkspaceTools, model: str = "gemini-2.5-flash"):
    tool_funcs = [tools.list_tables, tools.run_sql, tools.inspect_media, tools.run_math]
    chat = client.chats.create(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=tool_funcs,
            temperature=0.1,
        ),
    )

    user_prompt = f"Evaluate this budget review case and produce a complete evidence-backed plan:\n{case_row}"
    response = chat.send_message(user_prompt)

    # Extract final structured output matching output.csv schema
    structured = client.models.generate_content(
        model=model,
        contents=(
            f"Convert the following campaign analysis into the required structured JSON for case_id={case_row['case_id']}:\n\n"
            f"{response.text}"
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=OutputRow,
            temperature=0.0,
        ),
    )

    # Capture trace for the evaluator
    trace = [{"role": m.role, "parts": [str(p) for p in m.parts]} for m in chat.get_history()]
    return OutputRow.model_validate_json(structured.text), trace
