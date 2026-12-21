"""Dense retrieval: rank chunks by cosine similarity of sentence embeddings.
 
All chunk embeddings are L2-normalized and stacked into a matrix D (n_chunks x dim),
so scoring a query is a single matrix-vector product: scores = D @ q.
 
Usage:
    python -m paperpal.dense "what is multi-head attention?"
"""
import hashlib
import sys
from pathlib import Path
 
import numpy as np
 
from paperpal.chunking import load_chunks
from paperpal.utils import top_k
 
DEFAULT_MODEL = "all-MiniLM-L6-v2"  # 384-dimensional sentence embeddings
 
 
def normalize(x):
    """Scale vectors to unit length along the last axis, so dot product equals cosine similarity."""
    return x / np.linalg.norm(x, axis=-1, keepdims=True)
 
 
class DenseRetriever:
    def __init__(self, chunks, model_name=DEFAULT_MODEL, cache_dir=".cache"):
        from sentence_transformers import SentenceTransformer
 
        self.chunks = chunks
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
 
        # Embedding the corpus is the slow step, so the matrix is cached on disk.
        # The cache key covers the model and every chunk's text, so any change triggers a rebuild.
        texts = [c["text"] for c in chunks]
        key = hashlib.sha1("\n".join([model_name, *texts]).encode()).hexdigest()[:12]
        cache = Path(cache_dir) / f"embeddings_{model_name.replace('/', '_')}_{key}.npy"
        if cache.exists():
            self.D = np.load(cache)
        else:
            self.D = normalize(self.model.encode(texts, batch_size=64, show_progress_bar=True))
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.D)
 
    def embed_query(self, query):
        return normalize(self.model.encode(query))
 
    def scores(self, query):
        """Cosine similarity between the query and every chunk."""
        return self.D @ self.embed_query(query)
 
    def search(self, query, k=5):
        """Return the k best (chunk, score) pairs, best first."""
        s = self.scores(query)
        return [(self.chunks[i], float(s[i])) for i in top_k(s, k)]
 
 
if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "What is attention?"
    retriever = DenseRetriever(load_chunks())
    for rank, (c, score) in enumerate(retriever.search(query), start=1):
        print(f"{rank}. {score:.3f}  [{c['source']} p.{c['page']}]  {c['text'][:120]}...")
 