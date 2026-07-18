import os
import json
import math
import re
import numpy as np

# Try importing ChromaDB, default to fallback if not installed/error
try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

# --- Helper Text Splitter ---

class SimpleTextSplitter:
    def __init__(self, chunk_size=800, chunk_overlap=150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text):
        """Splits text into chunks of roughly chunk_size with chunk_overlap."""
        if not text:
            return []
        
        # Clean whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            
            # If we are not at the end of the text, try to find a natural boundary (sentence, period, space)
            if end < text_len:
                # Search backwards for a sentence ending
                boundary = -1
                for punct in ['. ', '? ', '! ']:
                    pos = text.rfind(punct, start + self.chunk_size // 2, end)
                    if pos > boundary:
                        boundary = pos + 1 # Include the period
                
                # If no sentence ending found, search for space
                if boundary == -1:
                    pos = text.rfind(' ', start + self.chunk_size // 2, end)
                    if pos != -1:
                        boundary = pos
                
                if boundary != -1:
                    end = boundary
            
            chunks.append(text[start:end].strip())
            
            if end >= text_len:
                break
                
            next_start = end - self.chunk_overlap
            if next_start <= start:
                # Force progress to avoid infinite loop
                start = end
            else:
                start = next_start
                
        return [c for c in chunks if len(c) > 10]


# --- Fallback Pure-Python Vector Store ---

class SimpleVectorStore:
    """
    A pure-Python vector database that stores documents in a local JSON file.
    Supports:
    - Text indexing.
    - TF-IDF word-overlap scoring for mock/offline usage.
    - Cosine similarity on dense floats for real API embeddings.
    """
    def __init__(self, filepath="simple_vector_store.json"):
        self.filepath = filepath
        self.documents = []  # List of dicts: {"id": str, "text": str, "metadata": dict, "embedding": list[float]}
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    self.documents = json.load(f)
            except Exception:
                self.documents = []
        else:
            self.documents = []

    def save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)

    def add_documents(self, texts, metadatas, ids, embeddings=None):
        """Add documents to the store."""
        for i, text in enumerate(texts):
            doc_id = ids[i]
            meta = metadatas[i]
            emb = embeddings[i] if embeddings is not None else None
            
            # Remove existing doc with same id if present
            self.documents = [d for d in self.documents if d["id"] != doc_id]
            
            self.documents.append({
                "id": doc_id,
                "text": text,
                "metadata": meta,
                "embedding": emb
            })
        self.save()

    def _get_words(self, text):
        """Tokenize text into lower-case words for simple matching."""
        return set(re.findall(r'\w+', text.lower()))

    def _tfidf_score(self, query, doc_text):
        """Calculate a basic overlap score for fallback TF-IDF."""
        q_words = self._get_words(query)
        d_words = self._get_words(doc_text)
        if not q_words:
            return 0.0
        
        # Word overlap intersection
        intersection = q_words.intersection(d_words)
        
        # Jaccard-like score as overlap weight
        score = len(intersection) / math.sqrt(len(q_words) * len(d_words) + 1e-9)
        return score

    def _cosine_similarity(self, vec1, vec2):
        """Calculate cosine similarity between two float vectors."""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0
        return float(dot_product / (norm_v1 * norm_v2))

    def similarity_search(self, query, k=2, filter_metadata=None, query_embedding=None):
        """
        Search for top k most similar documents.
        Filters by metadata key-values if filter_metadata is provided.
        """
        filtered_docs = self.documents
        if filter_metadata:
            for key, val in filter_metadata.items():
                filtered_docs = [d for d in filtered_docs if d.get("metadata", {}).get(key) == val]

        if not filtered_docs:
            return []

        scored_docs = []
        for doc in filtered_docs:
            if query_embedding is not None and doc.get("embedding") is not None:
                # Use real cosine similarity on embeddings
                score = self._cosine_similarity(query_embedding, doc["embedding"])
            else:
                # Fallback to smart word-overlap similarity
                score = self._tfidf_score(query, doc["text"])
            
            scored_docs.append((doc, score))

        # Sort by score descending
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top k documents
        return [item[0] for item in scored_docs[:k]]

    def clear(self):
        self.documents = []
        self.save()


# --- Unified Vector Store Manager ---

class VectorStoreManager:
    """
    Unified database manager wrapping ChromaDB or SimpleVectorStore fallback.
    """
    def __init__(self, course_id, chromadb_dir="chroma_db", fallback_file="simple_vector_store.json"):
        self.course_id = course_id
        self.chromadb_dir = chromadb_dir
        self.fallback_file = fallback_file
        self.use_chromadb = CHROMADB_AVAILABLE
        
        if self.use_chromadb:
            try:
                # Initialize local persistent chromadb client
                self.client = chromadb.PersistentClient(path=self.chromadb_dir)
                self.collection_name = f"course_{course_id.lower().replace('-', '_')}"
                self.collection = self.client.get_or_create_collection(name=self.collection_name)
            except Exception as e:
                # Graceful fallback on init failure
                self.use_chromadb = False
                self.simple_store = SimpleVectorStore(self.fallback_file)
        else:
            self.simple_store = SimpleVectorStore(self.fallback_file)

    def add_documents(self, texts, metadatas, ids, embeddings=None):
        """Index raw texts with metadata."""
        if self.use_chromadb:
            try:
                # Chroma DB expects embeddings list to be exactly matching
                kwargs = {
                    "documents": texts,
                    "metadatas": metadatas,
                    "ids": ids
                }
                if embeddings is not None:
                    kwargs["embeddings"] = embeddings
                self.collection.add(**kwargs)
            except Exception:
                # Fallback
                self.use_chromadb = False
                self.simple_store = SimpleVectorStore(self.fallback_file)
                self.simple_store.add_documents(texts, metadatas, ids, embeddings)
        else:
            self.simple_store.add_documents(texts, metadatas, ids, embeddings)

    def similarity_search(self, query, k=2, query_embedding=None):
        """Query top k relevant text chunks for the active course."""
        if self.use_chromadb:
            try:
                kwargs = {
                    "query_texts": [query],
                    "n_results": k,
                    "where": {"course_id": self.course_id}
                }
                if query_embedding is not None:
                    kwargs["query_embeddings"] = [query_embedding]
                    del kwargs["query_texts"] # prioritize embeddings
                    
                results = self.collection.query(**kwargs)
                
                # Format Chroma DB output into a list of dicts matching SimpleVectorStore return format
                formatted = []
                if results and 'documents' in results and results['documents']:
                    docs = results['documents'][0]
                    metas = results['metadatas'][0] if 'metadatas' in results and results['metadatas'] else [{}] * len(docs)
                    ids = results['ids'][0]
                    for idx in range(len(docs)):
                        formatted.append({
                            "id": ids[idx],
                            "text": docs[idx],
                            "metadata": metas[idx]
                        })
                return formatted
            except Exception:
                self.use_chromadb = False
                self.simple_store = SimpleVectorStore(self.fallback_file)
                # Let it filter manually
        
        # Simple store query
        return self.simple_store.similarity_search(
            query=query, 
            k=k, 
            filter_metadata={"course_id": self.course_id},
            query_embedding=query_embedding
        )

    def clear_course_store(self):
        """Clear all entries for this course."""
        if self.use_chromadb:
            try:
                self.collection.delete(where={"course_id": self.course_id})
            except Exception:
                pass
        
        # Always clear fallback too to keep sync
        store = SimpleVectorStore(self.fallback_file)
        store.documents = [d for d in store.documents if d.get("metadata", {}).get("course_id") != self.course_id]
        store.save()
