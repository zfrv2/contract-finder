"""Find a clause in real contracts. Compares search methods, then two ways to apply permissions."""
import csv, json, re, sys, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from sklearn.feature_extraction.text import CountVectorizer
from tokenizers import Tokenizer

if len(sys.argv) < 4: sys.exit("usage: python search.py <CUAD folder> <model folder> <category_descriptions.csv>")
DATA, MODELS, CATS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SIZE, OVERLAP = 1000, 200    # characters

def load():
    docs = json.loads((DATA / "CUADv1.json").read_text())["data"]
    test = {d["title"] for d in json.loads((DATA / "test.json").read_text())["data"]}
    ask = {}
    for r in csv.reader(CATS.open(encoding="utf-8-sig")):
        if r[0].startswith("Category:"):
            ask[r[0].split(":", 1)[1].strip().lower()] = r[1].split(":", 1)[1].strip()
    return docs, test, ask

def cut(text):
    """Cuts near a paragraph or sentence end, with an overlap, and keeps the position of every piece."""
    out, a = [], 0
    while a < len(text):
        b = min(a + SIZE, len(text))
        if b < len(text):
            e = max(text.rfind("\n\n", a + SIZE // 2, b), text.rfind(". ", a + SIZE // 2, b))
            b = e + 1 if e > 0 else b
        out.append((a, b))
        if b >= len(text): break
        a = max(b - OVERLAP, a + 1)
    return out

class MiniLM:
    def __init__(self):
        p = MODELS / "mini/onnx"; self.t = Tokenizer.from_file(str(p / "tokenizer.json"))
        self.t.enable_truncation(256); self.t.enable_padding()
        self.s = ort.InferenceSession(str(p / "model.onnx"))
    def __call__(self, texts, batch=64):
        out = np.zeros((len(texts), 384), "float32"); order = np.argsort([len(x) for x in texts])
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]; e = self.t.encode_batch([texts[j] for j in idx])
            ids, mask = np.array([x.ids for x in e]), np.array([x.attention_mask for x in e])
            h = self.s.run(None, dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids)))[0]
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True); out[idx] = v / np.linalg.norm(v, axis=1, keepdims=True)
        return out

class BM25:
    def __init__(self, texts, k=1.2, b=.75):
        self.cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b", stop_words="english"); x = self.cv.fit_transform(texts).tocsr().astype("float32")
        n = x.shape[0]; df = np.bincount(x.indices, minlength=x.shape[1]); idf = np.log(1 + (n - df + .5) / (df + .5))
        dl = np.asarray(x.sum(1)).ravel(); rows = np.repeat(np.arange(n), np.diff(x.indptr))
        x.data = idf[x.indices] * x.data * (k + 1) / (x.data + k * (1 - b + b * dl[rows] / dl.mean())); self.x = x.tocsc()
    def __call__(self, q):
        t = [self.cv.vocabulary_[w] for w in set(self.cv.build_analyzer()(q)) if w in self.cv.vocabulary_]
        return np.asarray(self.x[:, t].sum(1)).ravel()

def ranks(s): r = np.empty(len(s)); r[np.argsort(-s, kind="stable")] = np.arange(len(s)); return r

def main():
    docs, test, ask = load()
    texts, owner, pos, title = [], [], [], [d["title"] for d in docs]
    for i, d in enumerate(docs):
        c = d["paragraphs"][0]["context"]
        for a, b in cut(c): texts.append(c[a:b]); owner.append(i); pos.append((a, b))
    owner = np.array(owner); pos = np.array(pos); print(len(docs), "contracts", len(texts), "passages", flush=True)
    emb = MiniLM(); t = time.time(); V = emb(texts); embed_s = time.time() - t
    t = time.time(); bm = BM25(texts); print("embed", round(embed_s), "s  words index", round(time.time() - t, 1), "s", flush=True)
    np.save(DATA / "v.npy", V)      # kept for answer.py
    cats = sorted(ask); Q = emb([ask[c] for c in cats]); qi = {c: i for i, c in enumerate(cats)}; W = {c: bm(ask[c] + " " + c) for c in cats}
    res, by = {k: [] for k in ("words", "meaning", "both")}, {}
    miss = 0
    for i, d in enumerate(docs):
        if d["title"] not in test: continue
        mine = np.flatnonzero(owner == i)
        for qa in d["paragraphs"][0]["qas"]:
            c = qa["id"].rsplit("__", 1)[1].strip().lower()
            if qa["is_impossible"] or c not in ask or c in ("document name", "parties"): continue
            gold = np.zeros(len(mine), bool)
            for a in qa["answers"]:      # a passage counts if it holds at least half of the marked text
                s, e = a["answer_start"], a["answer_start"] + len(a["text"])
                gold |= np.minimum(pos[mine, 1], e) - np.maximum(pos[mine, 0], s) >= .5 * min(e - s, SIZE)
            if not gold.any(): miss += 1; continue
            w, v = W[c][mine], V[mine] @ Q[qi[c]]
            rr = 1 / (60 + ranks(w)) + 1 / (60 + ranks(v))
            for k, s in (("words", w), ("meaning", v), ("both", rr)):
                r = int(ranks(s)[gold].min()) + 1; res[k].append(r)
                if k == "both": by.setdefault(c, []).append(r)
    out = {k: {f"hit_at_{n}": round(float(np.mean(np.array(r) <= n)), 3) for n in (1, 3, 5, 10)} | dict(n=len(r)) for k, r in res.items()}
    for k, v in out.items(): print(k, v)
    per = {c: [round(float(np.mean(np.array(r) <= 5)), 2), len(r)] for c, r in by.items()}
    print(sorted(per.items(), key=lambda x: x[1][0])[:6], sorted(per.items(), key=lambda x: -x[1][0])[:4], "no passage", miss)

    # Permissions. Each contract belongs to one of 20 teams; a person sees only their team's contracts.
    team = np.array([i % 20 for i in range(len(docs))])[owner]; allq = np.arange(len(cats)); after, inside, leak = [], [], 0
    for tm in range(20):
        ok = team == tm
        for c in allq:
            s = V @ Q[c]; top = np.argsort(-s)[:10]; after.append(int(ok[top].sum())); leak += int((~ok[top]).sum())
            sub = np.flatnonzero(ok); inside.append(len(sub[np.argsort(-s[sub])[:10]]))
    perm = dict(questions=len(after), empty_when_filtered_after=int(sum(a == 0 for a in after)), mean_results_after=round(float(np.mean(after)), 2),
                mean_results_inside=round(float(np.mean(inside)), 2), foreign_share_without_filter=round(leak / (10 * len(after)), 3))
    print(perm)
    json.dump(dict(contracts=len(docs), passages=len(texts), characters=sum(len(d["paragraphs"][0]["context"]) for d in docs), embed_seconds=round(embed_s),
                   vectors_mb=round(V.nbytes / 1e6, 1), test_contracts=len(test), search=out, by_clause_hit_at_5=per, permissions=perm), open("results.json", "w"), indent=1)
if __name__ == "__main__": main()
