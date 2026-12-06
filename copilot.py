import glob, json, os, sqlite3
from typing import Literal
import numpy as np
import pandas as pd
import joblib
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from chromadb.utils import embedding_functions
import mock_llm
from llm_client import call_llm
from features import build_features, FEATURES

DB = "data/tataplay.db"
POLICY_FILES = sorted(os.path.basename(p) for p in glob.glob("data/policies/*.txt"))
EF = embedding_functions.ONNXMiniLM_L6_V2()


def embed(texts):
    """Embed texts with the ONNX MiniLM model; return an L2-normalised float matrix."""
    m = np.array([[float(x) for x in v] for v in EF(list(texts))])
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def chunk_text(text, size=400, overlap=60):
    """Cut text into chunks starting every size-overlap characters while start + overlap < len(text)."""
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


DOCS, SRCS = [], []
for p in sorted(glob.glob("data/policies/*.txt")):
    for c in chunk_text(open(p).read()):
        DOCS.append(c); SRCS.append(os.path.basename(p))
VECS = embed(DOCS)


def retrieve(query, k=3):
    """Return the top-k policy chunks as dicts with source, similarity and text."""
    sims = VECS @ embed([query])[0]
    order = np.argsort(-sims, kind="stable")[:k]
    return [{"source": SRCS[i], "similarity": float(sims[i]), "text": DOCS[i]} for i in order]


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the model."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


PARSER = PydanticOutputParser(pydantic_object=RetentionBrief)
MODEL = joblib.load("outputs/churn_model.joblib")
SEGMENTS = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")["segment_name"]
PRIORITY = pd.read_csv("outputs/retention_priority.csv")
SYSTEM = ("RETENTION BRIEF. You write a retention brief for one subscriber. Reply with one JSON object only, with the keys "
          "subscriber_id, risk_band, recommended_action and policy_source. Use only the policy context provided.")
stats = {"recovered": 0}


def band_of(p):
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band, tenure, nfail):
    """Offer implied by the retention policy text for this band, tenure and failed-recharge count."""
    if band == "High" and nfail >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if band == "High" and tenure >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    if band == "High":
        return "Offer a free add-on pack for 2 months."
    return "No retention offer applies; keep monitoring the account."


def load_facts(sid):
    """Read tenure and failed recharges with SQL, build the feature row, and re-score with the saved model."""
    con = sqlite3.connect(DB)
    tenure = int(con.execute("SELECT tenure_months FROM subscribers WHERE subscriber_id = ?", (sid,)).fetchone()[0])
    nfail = int(con.execute("SELECT COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) "
                            "FROM recharges WHERE subscriber_id = ?", (sid,)).fetchone()[0])
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql_query("SELECT recharge_id, subscriber_id, recharge_date, amount_inr, status "
                             "FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    con.close()
    df = build_features(subs, rech).replace({None: np.nan})
    assert int(df["n_failed_6m"].iloc[0]) == nfail
    p_model = float(MODEL.predict_proba(df[FEATURES])[0, 1])
    return tenure, nfail, p_model


def build_brief(sid):
    """Build, validate and return the retention brief record for one subscriber."""
    tenure, nfail, p_model = load_facts(sid)
    p_file = float(PRIORITY.loc[PRIORITY["subscriber_id"] == sid, "churn_probability"].iloc[0])
    assert abs(p_model - p_file) < 1e-4, f"{sid}: model {p_model:.6f} vs file {p_file:.6f}"
    band = band_of(p_file)
    segment = SEGMENTS[sid]
    hits = retrieve(f"retention offer for a {band} risk subscriber with {tenure} months tenure and {nfail} failed recharges")
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    user = (f"FACTS:\nsubscriber_id: {sid}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n"
            f"failed_recharges_6m: {int(nfail)}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    brief, attempts = None, 0
    for attempt in range(3):                      # first try + 2 retries
        attempts = attempt + 1
        reply, _, r = call_llm(msgs, return_meta=True)
        stats["recovered"] += r
        try:
            b = PARSER.parse(reply)
            if b.subscriber_id != sid or b.risk_band != band:
                raise ValueError("subscriber_id or risk_band does not match the facts sent")
            if b.policy_source not in POLICY_FILES:
                raise ValueError(f"policy_source {b.policy_source!r} is not a real policy file")
            brief = b
            break
        except Exception as e:
            msgs = msgs + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return {"subscriber_id": sid, "status": "valid" if brief else "manual_review", "attempts": attempts,
            "facts": {"churn_probability": p_file, "risk_band": band, "tenure_months": tenure,
                      "failed_recharges_6m": nfail, "segment": segment},
            "brief": brief.model_dump() if brief else None}


if __name__ == "__main__":
    mock_llm.reset()
    results = [build_brief(s) for s in PRIORITY["subscriber_id"]]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in results if r["status"] == "valid"]
    print("briefs:", len(results), "| valid:", len(ok), "| recovered 429s:", stats["recovered"])
    print("per risk_band:", pd.Series([r["facts"]["risk_band"] for r in ok]).value_counts().to_dict())
    print("per action:\n", pd.Series([r["brief"]["recommended_action"] for r in ok]).value_counts())
    rule_ok = sum(r["brief"]["recommended_action"] == expected_action(
        r["facts"]["risk_band"], r["facts"]["tenure_months"], r["facts"]["failed_recharges_6m"])
        and (r["facts"]["risk_band"] != "High" or r["brief"]["policy_source"] == "retention_offers_policy.txt")
        for r in ok)
    print("briefs following the policy rule:", rule_ok, "of", len(ok))
    print("\nsubscriber  prob   band    tenure fails  action")
    for r in results:
        f = r["facts"]
        print(f"{r['subscriber_id']}  {f['churn_probability']:.3f}  {f['risk_band']:<6}  {f['tenure_months']:>4}  "
              f"{f['failed_recharges_6m']:>4}  {r['brief']['recommended_action'] if r['brief'] else 'MANUAL REVIEW'}")