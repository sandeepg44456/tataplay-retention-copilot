import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import mock_llm
from llm_client import call_llm

LABELS = ["billing", "signal", "plan_change", "cancellation"]
tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
print("readable tickets:", len(tickets))
shots = pd.read_csv("data/raw/few_shot_examples.csv")

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a satellite TV and broadband company. "
          "Classify each customer ticket into exactly one of these four labels: billing, signal, plan_change, cancellation. "
          "Respond with only the label, in lower case, and nothing else. Do not create new labels.")
EXAMPLES = "\n\nExamples:\n" + "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(shots["text"], shots["label"]))
FEW = STRONG + EXAMPLES

recovered = {"n": 0}


def llm_fn(prompt_value):
    """Send the rendered chat messages to call_llm and return the text; counts recovered 429s."""
    role = {"system": "system", "human": "user", "ai": "assistant"}
    msgs = [{"role": role[m.type], "content": m.content} for m in prompt_value.to_messages()]
    text, _, retries = call_llm(msgs, return_meta=True)
    recovered["n"] += retries
    return text


def run(system_text):
    """Classify all readable tickets with one system prompt; returns outputs and recovered-429 count."""
    prompt = ChatPromptTemplate.from_messages([("system", "{system_text}"), ("human", "{ticket}")])
    chain = prompt | llm_fn | StrOutputParser()
    mock_llm.reset(); recovered["n"] = 0
    outs = [chain.invoke({"system_text": system_text, "ticket": t}).strip() for t in tickets["text"]]
    return outs, recovered["n"]


results = {}
for name, sysmsg in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW)]:
    outs, rec = run(sysmsg)
    results[name] = outs
    valid = sum(o in LABELS for o in outs)
    correct = sum(o == t for o, t in zip(outs, tickets["true_category"]))
    print(f"{name}: valid {valid}/{len(outs)} | correct {correct} ({correct/len(outs)*100:.2f}%) | recovered 429s: {rec}")

out = pd.DataFrame({"ticket_id": tickets["ticket_id"], "true_category": tickets["true_category"],
                    "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
out.to_csv("outputs/ticket_classification.csv", index=False)

wrong = tickets.assign(few_shot=results["few_shot"])
wrong = wrong[wrong["few_shot"] != wrong["true_category"]]
print("\nfew-shot mistakes:")
for _, r in wrong.iterrows():
    print(f"  {r['ticket_id']} true={r['true_category']} predicted={r['few_shot']} | {r['text']}")