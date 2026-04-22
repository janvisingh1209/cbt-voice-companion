import os
import glob
from pypdf import PdfReader

def get_word_chunks(text, chunk_size=400, overlap=50):
    """Splits text into chunks of `chunk_size` words with `overlap` words."""
    words = text.split()
    chunks = []
    
    if not words:
        return chunks
        
    i = 0
    while i < len(words):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
        
        # If this chunk reached the end of the text, stop
        if i + chunk_size >= len(words):
            break
            
        i += chunk_size - overlap
        
    return chunks

def process_pdfs():
    """Reads PDFs from data/ directory, chunks the text, and returns chunks and metadata."""
    all_chunks = []
    all_metadata = []
    
    # Determine the absolute path to the data/ folder
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data")
    
    if not os.path.exists(data_path):
        print(f"Error: Data directory not found at {data_path}")
        return all_chunks, all_metadata
        
    pdf_files = glob.glob(os.path.join(data_path, "*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {data_path}")
        return all_chunks, all_metadata
        
    total_chunks = 0
    
    # Loop through all PDF files
    for pdf_file in pdf_files:
        filename = os.path.basename(pdf_file)
        
        try:
            # Extract all text using pypdf
            reader = PdfReader(pdf_file)
            text = ""
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + " "
                    
            # Split text into chunks
            chunks = get_word_chunks(text, chunk_size=400, overlap=50)
            
            # Store chunk and metadata
            for chunk_id, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append({
                    "source": filename,
                    "chunk_id": chunk_id
                })
                
            # Print how many chunks were created per PDF
            print(f"{filename}: {len(chunks)} chunks created")
            total_chunks += len(chunks)
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            
    # Print total chunks at the end
    print(f"Total chunks created across all PDFs: {total_chunks}")
    
    # Return the two lists
    return all_chunks, all_metadata

if __name__ == "__main__":
    # When run directly, process the PDFs and store in variables
    print("Starting PDF processing...")
    all_chunks, all_metadata = process_pdfs()
    print("Processing complete.")
