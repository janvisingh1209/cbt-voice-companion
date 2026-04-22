import os
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import numpy as np

# 1. Imports EmotionDetector from emotion_detector.py
from emotion_detector import EmotionDetector

class RAGPipeline:
    def __init__(self):
        print("Initializing Emotion Detector...")
        self.emotion_detector = EmotionDetector()
        
        # 2. Loads ChromaDB persistent client from embeddings/ folder
        print("Loading ChromaDB client...")
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        embeddings_dir = os.path.join(base_dir, "embeddings")
        self.client = chromadb.PersistentClient(path=embeddings_dir)
        self.collection = self.client.get_collection(name="cbt_knowledge")
        
        # 3. Loads sentence-transformers model "all-MiniLM-L6-v2"
        print("Loading Sentence Transformer...")
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Load all documents to prepare BM25
        print("Preparing BM25 index...")
        all_data = self.collection.get(include=["documents", "metadatas"])
        self.all_documents = all_data["documents"]
        self.all_metadatas = all_data["metadatas"]
        
        # Tokenize documents for BM25
        tokenized_corpus = [doc.lower().split() for doc in self.all_documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    # 4. Implements hybrid search
    def hybrid_search(self, query, top_k=3):
        # Semantic search using ChromaDB embeddings
        query_embedding = self.encoder.encode([query]).tolist()
        semantic_results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=10,
            include=["documents", "metadatas"]
        )
        
        semantic_docs = semantic_results["documents"][0]
        semantic_metas = semantic_results["metadatas"][0]
        
        # BM25 keyword search using rank_bm25
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        top_n_bm25_indices = np.argsort(bm25_scores)[::-1][:10]
        bm25_docs = [self.all_documents[i] for i in top_n_bm25_indices]
        bm25_metas = [self.all_metadatas[i] for i in top_n_bm25_indices]
        
        # Combines both results using Reciprocal Rank Fusion (RRF) and removes duplicates
        rrf_scores = {}
        
        for rank, doc in enumerate(semantic_docs):
            if doc not in rrf_scores:
                rrf_scores[doc] = {"score": 0, "metadata": semantic_metas[rank]}
            rrf_scores[doc]["score"] += 1.0 / (60 + rank)
            
        for rank, doc in enumerate(bm25_docs):
            if doc not in rrf_scores:
                rrf_scores[doc] = {"score": 0, "metadata": bm25_metas[rank]}
            rrf_scores[doc]["score"] += 1.0 / (60 + rank)
            
        # Returns top 3 most relevant chunks
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1]["score"], reverse=True)
        
        combined_chunks = []
        for doc, data in sorted_docs[:top_k]:
            combined_chunks.append({
                "document": doc,
                "metadata": data["metadata"]
            })
            
        return combined_chunks

    def process_query(self, text):
        # 6. Detects emotion using EmotionDetector
        emotion_result = self.emotion_detector.analyze(text)
        emotion = emotion_result["emotion"]
        score = emotion_result["score"]
        cbt_technique = emotion_result["cbt_technique"]
        
        # 7. Builds search query: user text + CBT technique
        search_query = f"{text} {cbt_technique}"
        
        # 8. Runs hybrid search on ChromaDB collection "cbt_knowledge"
        top_chunks = self.hybrid_search(search_query, top_k=3)
        
        # Format chunks
        formatted_chunks = []
        for chunk in top_chunks:
            source = chunk["metadata"]["source"]
            formatted_chunks.append({
                "source": source,
                "text": chunk["document"]
            })
            
        # 9. Returns dictionary containing emotion, score, technique, and chunks
        return {
            "emotion": emotion,
            "confidence": score,
            "cbt_technique": cbt_technique,
            "top_chunks": formatted_chunks
        }

if __name__ == "__main__":
    pipeline = RAGPipeline()
    
    # 10. Test with input
    test_input = "I feel like a complete failure, nothing ever works out for me"
    
    # 5. Takes user text input (in this case, our test_input)
    result = pipeline.process_query(test_input)
    
    # 11. Print all results clearly
    print("\n" + "="*60)
    print("RAG PIPELINE RESULTS")
    print("="*60)
    print(f"User Input       : \"{test_input}\"")
    print(f"Detected Emotion : {result['emotion'].capitalize()} (Confidence: {result['confidence']:.4f})")
    print(f"CBT Technique    : {result['cbt_technique'].title()}")
    print("="*60)
    print(f"TOP 3 RETRIEVED CHUNKS")
    print("="*60)
    
    for i, chunk in enumerate(result['top_chunks'], 1):
        print(f"\n[{i}] SOURCE: {chunk['source']}")
        print("-" * 60)
        print(chunk['text'].strip())
        print("-" * 60)
