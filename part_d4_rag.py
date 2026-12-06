import glob, os, re, uuid
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import mock_llm
from llm_client import call_llm

pd.set_option("display.width", 200)
FALLBACK = "I don't have enough information to answer that."

# PyTorch cannot load on this machine, so use Chroma's built-in ONNX build of all-MiniLM-L6-v2.
EF = embedding_functions.ONNXMiniLM_L6_V2()
EF_NAME = "ONNXMiniLM_L6_V2"
print("embedding function used:", EF_NAME, flush=True)

FILES = sorted(glob.glob("data/policies/*.txt"))
TEXTS = {os.path.basename(p): open(p).read() for p in FILES}


def chunk_text(text, size=400, overlap=60):
    """Cut text into chunks of `size` characters starting every size-overlap characters.

    A start position is used only while start + overlap < len(text).
    """
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build(size, overlap):
    """Build an in-memory cosine Chroma collection from the policy files; return it and per-file chunk counts."""
    client = chromadb.Client()
    name = "pol_" + uuid.uuid4().hex[:8]
    try:
        col = client.create_collection(name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=EF)
    except Exception:
        col = client.create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=EF)
    ids, docs, metas, per = [], [], [], {}
    for src, text in TEXTS.items():
        ch = chunk_text(text, size, overlap)
        per[src] = len(ch)
        for i, c in enumerate(ch):
            ids.append(f"{src}::{i}"); docs.append(c); metas.append({"source": src, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, per


def retrieve(col, query, k=3):
    """Return the top-k chunks as dicts with source, similarity (1 - cosine distance) and text."""
    r = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])]


def context_block(hits):
    """Each chunk preceded by [file name] on its own line, separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


GROUNDED = ("POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED = "POLICY ASSISTANT. Answer the question."
stats = {"rec": 0}


def ask(system, hits, question):
    """Send system + CONTEXT/QUESTION user message to the model."""
    user = f"CONTEXT:\n{context_block(hits)}\nQUESTION:\n{question}"
    text, _, r = call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}], return_meta=True)
    stats["rec"] += r
    return text


def answer(col, question, threshold):
    """Grounded answer: fallback sentence (no model call) if best similarity < threshold."""
    hits = retrieve(col, question)
    if hits[0]["similarity"] < threshold:
        return FALLBACK, hits
    return ask(GROUNDED, hits, question), hits


def norm(s):
    """Collapse whitespace so fragments with stray line breaks can be searched."""
    return " ".join(str(s).split())


ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
ans_mask = ev["expected_file"] != ""

# ---------- (a) chunking ----------
col, per = build(400, 60)
print("\nchunks per file:", per, "| total:", sum(per.values()), flush=True)

# ---------- (c) retrieval evaluation ----------
top1, hit3, sims = [], [], []
for q, ef in zip(ev["question"], ev["expected_file"]):
    h = retrieve(col, q)
    top1.append(h[0]["source"]); sims.append(h[0]["similarity"])
    hit3.append(ef in [x["source"] for x in h] if ef else None)
ev["top1_source"], ev["top1_similarity"], ev["hit_at_3"] = top1, sims, hit3
A = ev[ans_mask]; U = ev[~ans_mask]
print("\nanswerable: top-3 file hits", int(A["hit_at_3"].sum()), "of", len(A),
      "| top-1 file correct", int((A["top1_source"] == A["expected_file"]).sum()), "of", len(A))
print(f"answerable top-1 similarity: {A['top1_similarity'].min():.3f} to {A['top1_similarity'].max():.3f} "
      f"(mean {A['top1_similarity'].mean():.3f})")
print("unanswerable top-1 similarities:", [round(x, 3) for x in U["top1_similarity"]])
for q, s in zip(U["question"], U["top1_similarity"]):
    print(f"   {s:.3f}  {q}")

STOPW = mock_llm.STOP
words = lambda t: set(re.findall(r"[a-z]+", t.lower())) - STOPW
kw_hits = 0
for q, ef in zip(A["question"], A["expected_file"]):
    qw = words(q)
    best = max(sorted(TEXTS), key=lambda f: len(qw & words(TEXTS[f])))   # ties -> alphabetically first
    kw_hits += best == ef
print("keyword baseline top-1 correct:", kw_hits, "of", len(A), flush=True)

# ---------- (d) calibrate and ground ----------
lo, hi = A["top1_similarity"].min(), U["top1_similarity"].max()
THRESH = round((lo + hi) / 2, 3)
print(f"\nlowest answerable {lo:.3f}, highest unanswerable {hi:.3f}, window {lo-hi:.3f}, threshold {THRESH}")

mock_llm.reset(); stats["rec"] = 0
g_ans = [answer(col, q, THRESH)[0] for q in ev["question"]]
mock_llm.reset()
u_ans = [ask(UNGROUNDED, retrieve(col, q), q) for q in ev["question"]]
ev["grounded_answer"], ev["ungrounded_answer"] = [norm(a) for a in g_ans], [norm(a) for a in u_ans]
facts = ev["expected_fact"]
ok = sum(norm(f) in a for f, a, m in zip(facts, ev["grounded_answer"], ans_mask) if m)
fb = sum(a == FALLBACK for a, m in zip(ev["grounded_answer"], ans_mask) if not m)
print(f"grounded answers containing expected fact: {ok} of {int(ans_mask.sum())}")
print(f"unanswerable getting the fallback: {fb} of {int((~ans_mask).sum())}")
print("distinct ungrounded answers:", ev["ungrounded_answer"].nunique())
ev[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3",
    "grounded_answer", "ungrounded_answer"]].to_csv("outputs/rag_eval.csv", index=False)

# ---------- (e) chunk size matters ----------
col2, per2 = build(200, 30)
in_top3 = ok2 = 0
for q, f, m in zip(ev["question"], facts, ans_mask):
    if not m:
        continue
    hits = retrieve(col2, q)
    in_top3 += any(norm(f) in norm(h["text"]) for h in hits)
mock_llm.reset()
for q, f, m in zip(ev["question"], facts, ans_mask):
    if m:
        ok2 += norm(f) in norm(answer(col2, q, THRESH)[0])
print(f"\n200/30: {sum(per2.values())} chunks | fact in top-3 chunks: {in_top3} of 12 | grounded answers with fact: {ok2} of 12")