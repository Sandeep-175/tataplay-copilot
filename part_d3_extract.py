"""Part D task 3 -- validated structured extraction with retry and graceful failure.

Run: python part_d3_extract.py
Reads data/raw/tickets.csv. Writes outputs/ticket_extractions.jsonl.
Chain: ChatPromptTemplate (system with format instructions via .partial, human = ticket text)
       | chat_step | PydanticOutputParser(TicketRecord)
"""
import json
import os
from collections import Counter
from typing import Literal, Optional

import mock_llm
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

from features import OUT, RAW
from llm_client import STATS, call_llm, lc_to_dicts, reset_stats

MAX_RETRIES = 2


class TicketRecord(BaseModel):
    """The fields the support desk needs from one ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


parser = PydanticOutputParser(pydantic_object=TicketRecord)

SYSTEM = ("TICKET EXTRACTOR. You turn one customer support ticket into a JSON record. "
          "Use subscriber_id null when no ID like TP01234 appears. category must be one of billing, signal, "
          "plan_change, cancellation, other. urgency is an integer from 1 (low) to 5 (critical). "
          "Reply with the JSON object only.\n{format_instructions}")

prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{ticket}")]).partial(
    format_instructions=parser.get_format_instructions())


def chat_messages(messages):
    """Plain function in the chain: LangChain messages (or a prompt value) in, reply text out."""
    return call_llm(lc_to_dicts(messages))


# The full chain, as specified: prompt | function | parser
extract_chain = prompt | chat_messages | parser
# The same first two steps without the parser, so the raw reply is available for a retry
raw_chain = prompt | chat_messages


def pydantic_demo():
    """Show what Pydantic does with three hand-made inputs."""
    ok = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)
    print(f"urgency='3' -> {ok.urgency!r} ({type(ok.urgency).__name__})")
    for bad in [dict(category="billing", urgency=9, wants_refund=False),
                dict(category="refund", urgency=2, wants_refund=True)]:
        try:
            TicketRecord(**bad)
        except ValidationError as e:
            for err in e.errors():
                print(f"{bad} -> ValidationError field={err['loc'][0]} type={err['type']}")


def classify_failure(text, exc):
    """Name the kind of a parse failure: chatty prose, unreadable reply, or schema violation."""
    try:
        obj = json.loads(text)
    except Exception:
        return "not_json_unreadable" if text.startswith("I am unable") else "not_json_prose"
    if isinstance(obj, dict) and isinstance(obj.get("urgency"), int) and not 1 <= obj["urgency"] <= 5:
        return "schema_urgency_out_of_range"
    return "schema_bad_category"


def extract(ticket_text):
    """Run the chain with up to 2 corrective retries. Never raises on bad model output."""
    messages = prompt.invoke({"ticket": ticket_text}).to_messages()
    history = lc_to_dicts(messages)
    first_failure = None
    for attempt in range(1, MAX_RETRIES + 2):
        reply = call_llm(history)
        try:
            rec = parser.parse(reply)
            return {"status": "valid", "attempts": attempt, "record": rec, "first_failure": first_failure}
        except OutputParserException as e:
            if first_failure is None:
                first_failure = classify_failure(reply, e)
            history = history + [{"role": "assistant", "content": reply},
                                 {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return {"status": "manual_review", "attempts": MAX_RETRIES + 1, "record": None, "first_failure": first_failure}


def main():
    """Process all 150 tickets in file order and write the JSONL file."""
    pydantic_demo()
    tickets = pd.read_csv(os.path.join(RAW, "tickets.csv"))
    mock_llm.reset()
    reset_stats()
    rows = []
    for tid, text in zip(tickets["ticket_id"], tickets["text"]):
        rows.append({"ticket_id": tid, **extract(text)})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "ticket_extractions.jsonl"), "w") as f:
        for r in rows:
            rec = json.loads(r["record"].model_dump_json()) if r["record"] else None
            f.write(json.dumps({"ticket_id": r["ticket_id"], "status": r["status"],
                                "attempts": r["attempts"], "record": rec}) + "\n")
    outcome = Counter((r["status"], r["attempts"]) for r in rows)
    print("\noutcomes (status, attempts):", dict(outcome))
    print("valid first attempt:", outcome[("valid", 1)], "| valid after one retry:", outcome[("valid", 2)],
          "| valid after two retries:", outcome[("valid", 3)],
          "| manual_review:", sum(v for (s, _), v in outcome.items() if s == "manual_review"))
    fails = Counter(r["first_failure"] for r in rows if r["first_failure"])
    print("first-attempt failures:", sum(fails.values()), dict(fails))
    print("rate limits recovered:", STATS["rate_limited_recovered"], "| posts:", STATS["posts"])
    valid = [r["record"] for r in rows if r["record"]]
    print("valid records:", len(valid), "| wants_refund true:", sum(v.wants_refund for v in valid),
          "| null subscriber_id:", sum(v.subscriber_id is None for v in valid))
    print("manual_review tickets:", [r["ticket_id"] for r in rows if r["status"] == "manual_review"])


if __name__ == "__main__":
    main()
