import json
import pandas as pd
from typing import Literal, Optional
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import mock_llm
from llm_client import call_llm


class TicketRecord(BaseModel):
    """Validated record extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# --- what Pydantic does with three hand-made inputs ---
print("--- Pydantic demos ---")
print("urgency '3' ->", TicketRecord(category="billing", urgency="3", wants_refund=False).urgency)
for label, kw in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                  ("category='refund'", dict(category="refund", urgency=3, wants_refund=False))]:
    try:
        TicketRecord(wants_refund=False, **{k: v for k, v in kw.items() if k != "wants_refund"})
    except ValidationError as e:
        for err in e.errors():
            print(f"{label}: field={err['loc'][0]} error_type={err['type']}")

parser = PydanticOutputParser(pydantic_object=TicketRecord)
SYSTEM = ("TICKET EXTRACTOR. Extract the fields of the support ticket as one JSON object. "
          "Reply with JSON only.\n{format_instructions}")
prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{ticket}")]).partial(
    format_instructions=parser.get_format_instructions())

stats = {"recovered": 0}


def run_model(msgs):
    """Call the LLM with a list of role/content dicts and count recovered 429s."""
    text, _, retries = call_llm(msgs, return_meta=True)
    stats["recovered"] += retries
    return text


def to_dicts(prompt_value):
    """Convert LangChain messages to role/content dicts."""
    role = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role[m.type], "content": m.content} for m in prompt_value.to_messages()]


tickets = pd.read_csv("data/raw/tickets.csv")
mock_llm.reset()
rows, first_fail = [], {"not_json": 0, "chatty": 0, "unreadable": 0, "urgency": 0, "category": 0, "other": 0}
n_first_fail = 0
for _, t in tickets.iterrows():
    msgs = to_dicts(prompt.invoke({"ticket": t["text"]}))
    record, attempts = None, 0
    for attempt in range(3):               # first try + 2 retries
        attempts = attempt + 1
        reply = run_model(msgs)
        try:
            record = parser.parse(reply)
            break
        except Exception as e:
            if attempt == 0:
                n_first_fail += 1
                if t["text"].strip() == "...":
                    first_fail["unreadable"] += 1
                elif not reply.strip().startswith("{"):
                    first_fail["chatty"] += 1
                elif "Input should be less than or equal to 5" in str(e):
                    first_fail["urgency"] += 1
                elif "Input should be 'billing'" in str(e):
                    first_fail["category"] += 1
                else:
                    first_fail["other"] += 1
            msgs = msgs + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    status = "valid" if record is not None and attempts == 1 else ("valid_after_retry" if record is not None else "manual_review")
    rows.append({"ticket_id": t["ticket_id"], "status": status, "attempts": attempts,
                 "record": record.model_dump_json() if record else None})

with open("outputs/ticket_extractions.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps({"ticket_id": r["ticket_id"], "status": r["status"], "attempts": r["attempts"],
                            "record": json.loads(r["record"]) if r["record"] else None}) + "\n")

df = pd.DataFrame(rows)
print("\noutcomes:\n", df["status"].value_counts())
print("first-attempt failures:", n_first_fail, first_fail)
print("recovered 429s:", stats["recovered"])
good = [json.loads(r["record"]) for r in rows if r["record"]]
print("valid records:", len(good), "| wants_refund true:", sum(g["wants_refund"] for g in good),
      "| null subscriber_id:", sum(g["subscriber_id"] is None for g in good))