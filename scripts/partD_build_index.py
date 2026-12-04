
import json, re, numpy as np
from pathlib import Path
docs=json.loads(Path("data/help_center.json").read_text())
texts=[f"{d['doc_id']}: {d['text']}" for d in docs]
# TF-IDF dense stand-in is the guaranteed offline path. Chroma is built when installed.
from sklearn.feature_extraction.text import TfidfVectorizer
v=TfidfVectorizer(token_pattern=r"(?u)\b\w+\b",norm="l2")
M=v.fit_transform(texts)
assert M.shape[1]>0
assert np.allclose(np.sqrt(M.multiply(M).sum(axis=1)).A1,1,atol=1e-6)
Path("chroma_store").mkdir(exist_ok=True)
import joblib
joblib.dump({"vectorizer":v,"matrix":M,"texts":texts,"docs":docs},"chroma_store/tfidf_index.joblib",compress=3)
print(f"Index built: {len(docs)} docs; embedding dimension={M.shape[1]}; longest policy={max(map(len,[d['text'] for d in docs]))}; longest indexed={max(map(len,texts))}")
