import joblib
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from guardrails.input_guard import check_input
REFUSAL = "I don't have information about that. Please contact support."
def answer(question, threshold=0.25):
    p=Path("chroma_store/tfidf_index.joblib")
    if not p.exists(): return REFUSAL, True
    idx=joblib.load(p)
    qv=idx["vectorizer"].transform([question])
    scores=cosine_similarity(qv,idx["matrix"])[0]
    j=int(np.argmax(scores))
    if check_input(question)["blocked"] or float(scores[j]) < threshold: return REFUSAL, True
    return idx["docs"][j]["text"], False
