"""Part D task 2 -- prompt design and few-shot ticket classification.

Run: python part_d2_classify.py
Reads data/raw/tickets.csv and few_shot_examples.csv. Writes outputs/ticket_classification.csv.
Chain: ChatPromptTemplate | chat_step (plain function -> call_llm) | StrOutputParser.
"""
import os

import mock_llm
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from features import OUT, RAW
from llm_client import STATS, chat_step, reset_stats

LABELS = ["billing", "signal", "plan_change", "cancellation"]

WEAK = "TICKET CLASSIFIER. Classify the ticket."

STRONG = ("TICKET CLASSIFIER. You are a support-desk triage assistant for a satellite TV and broadband provider. "
          "Your task is to read one customer ticket and assign it to exactly one category. "
          "The allowed labels are: billing, signal, plan_change, cancellation. "
          "Respond with only the label, in lower case, with no other words or punctuation. "
          "Do not create new labels; if unsure, pick the closest of the four.")


def few_shot_prompt():
    """The strong prompt followed by the 13 labelled examples, in the exact Ticket:/Label: format."""
    ex = pd.read_csv(os.path.join(RAW, "few_shot_examples.csv"))
    lines = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(ex["text"], ex["label"]))
    return STRONG + "\n\nExamples:\n\n" + lines


def make_chain(system_text):
    """prompt | plain function | StrOutputParser. Braces are escaped so the text is taken literally."""
    safe = system_text.replace("{", "{{").replace("}", "}}")
    prompt = ChatPromptTemplate.from_messages([("system", safe), ("human", "{ticket}")])
    return prompt | chat_step | StrOutputParser()


def run(system_text, texts):
    """Classify every ticket after a fresh mock reset. Returns (outputs, recovered rate limits)."""
    mock_llm.reset()
    reset_stats()
    chain = make_chain(system_text)
    outs = [chain.invoke({"ticket": t}).strip() for t in texts]
    return outs, STATS["rate_limited_recovered"]


def main():
    """Run the three prompts and write the results."""
    t = pd.read_csv(os.path.join(RAW, "tickets.csv"))
    t = t[t["text"].str.strip() != "..."].reset_index(drop=True)
    print("readable tickets:", len(t))
    results = {}
    for name, sys_text in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", few_shot_prompt())]:
        outs, rl = run(sys_text, t["text"].tolist())
        results[name] = outs
        valid = sum(o in LABELS for o in outs)
        correct = sum(o == c for o, c in zip(outs, t["true_category"]))
        print(f"{name}: valid {valid}/{len(t)}, correct {correct} ({100 * correct / len(t):.2f}%), "
              f"rate limits recovered {rl}")
        if name == "weak":
            print("   example weak output:", repr(outs[0]))
    out = pd.DataFrame({"ticket_id": t["ticket_id"], "true_category": t["true_category"],
                        "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "ticket_classification.csv"), index=False)
    wrong = out[out["few_shot"] != out["true_category"]].merge(t[["ticket_id", "text"]])
    print("\nfew-shot errors:")
    for _, r in wrong.iterrows():
        print(f"  {r.ticket_id} true={r.true_category} pred={r.few_shot}: {r.text}")
    zs_wrong = out[out["zero_shot"] != out["true_category"]]
    print("\nzero-shot errors by true category:", zs_wrong["true_category"].value_counts().to_dict())


if __name__ == "__main__":
    main()
