import os
import chromadb
from sentence_transformers import SentenceTransformer
from chunks import process_pdfs

def build_vector_store():
    # 1. Get chunks using the function from chunks.py
    print("Extracting chunks from PDFs...")
    all_chunks, all_metadata = process_pdfs()
    
    if not all_chunks:
        print("No chunks found. Make sure PDFs are in the data/ folder.")
        return

    # 2. Load the sentence-transformers model
    print("Loading sentence-transformers model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # 3. Convert all text chunks into embeddings
    print(f"Generating embeddings for {len(all_chunks)} chunks...")
    embeddings = model.encode(all_chunks, show_progress_bar=True)
    embeddings_list = embeddings.tolist()
    
    # 4. Create a ChromaDB persistent client storing data in embeddings/ folder
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    embeddings_dir = os.path.join(base_dir, "embeddings")
    
    print(f"Initializing ChromaDB client at {embeddings_dir}...")
    client = chromadb.PersistentClient(path=embeddings_dir)
    
    # 5. Create a collection called "cbt_knowledge"
    print("Creating collection 'cbt_knowledge'...")
    collection = client.get_or_create_collection(name="cbt_knowledge")
    
    # 6. Add all chunks, embeddings, metadata, and unique IDs to the collection
    print("Adding data to ChromaDB collection...")
    
    # Generate unique IDs for ChromaDB
    # We can use the source name and chunk_id to make a more descriptive unique ID
    ids = [f"{meta['source']}_{meta['chunk_id']}" for meta in all_metadata]
    
    # upsert handles both adding new and updating existing records
    collection.upsert(
        documents=all_chunks,
        embeddings=embeddings_list,
        metadatas=all_metadata,
        ids=ids
    )
    
    # 7. Print total chunks stored at the end
    print(f"Success! Total chunks stored in vector space: {len(all_chunks)}")

if __name__ == "__main__":
    build_vector_store()
