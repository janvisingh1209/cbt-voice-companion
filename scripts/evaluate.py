import os
import json
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

# Import our backend modules
from rag_pipeline import RAGPipeline
from llm_response import TherapistLLM
from dotenv import load_dotenv

load_dotenv()

def run_evaluation():
    print("Setting up RAGAS Evaluation Framework...")
    
    # 1. Initialize our existing application components
    print("Loading RAG Pipeline and Therapist LLM...")
    rag = RAGPipeline()
    llm = TherapistLLM()
    
    # 2. Initialize the Judge LLM and Embeddings for RAGAS
    print("Initializing Groq (Judge) and HuggingFace Embeddings for evaluation...")
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY not found in environment variables.")
        return
        
    # We use ChatGroq for evaluation
    judge_llm = ChatGroq(model_name="llama-3.3-70b-versatile", api_key=api_key)
    judge_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 3. Define our test dataset (Simulating typical user inputs)
    test_queries = [
        "I feel like a complete failure. Nothing I ever do seems to work out.",
        "I'm having a panic attack right now, my heart is racing.",
        "I am so angry at my boss, I can't stop thinking about what they said to me."
    ]
    
    questions = []
    answers = []
    contexts = []
    
    print("\nRunning test queries through our pipeline...")
    for query in test_queries:
        print(f"Processing query: '{query}'")
        questions.append(query)
        
        # A. Run our RAG
        rag_result = rag.process_query(query)
        
        # B. Extract texts for RAGAS context requirement (must be a list of strings)
        extracted_contexts = [chunk["text"] for chunk in rag_result["top_chunks"]]
        contexts.append(extracted_contexts)
        
        # C. Run our LLM
        response = llm.generate_response(
            user_text=query,
            emotion=rag_result["emotion"],
            cbt_technique=rag_result["cbt_technique"],
            top_chunks=extracted_contexts
        )
        answers.append(response)
        
    # 4. Format data for RAGAS (HuggingFace Dataset format)
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts
    }
    dataset = Dataset.from_dict(data)
    
    print("\nExecuting RAGAS Evaluation (This may take a few minutes as it grades the responses)...")
    
    # 5. Run the evaluation
    # Note: Using raise_exceptions=False so if an API rate limit hits, it doesn't crash the whole script
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=judge_embeddings,
        raise_exceptions=False
    )
    
    # 6. Output and save results
    print("\n" + "="*50)
    print("FINAL EVALUATION SCORES:")
    print("="*50)
    print(result)
    print("="*50)
    
    # Save to a report file
    df = result.to_pandas()
    
    report_content = "# RAGAS Evaluation Report\n\n"
    report_content += "This report was automatically generated using the RAGAS framework and Groq Llama-3 as the judge.\n\n"
    report_content += "### Overall Metrics\n"
    
    # Safely extract means from the DataFrame instead of .items()
    if 'faithfulness' in df.columns:
        report_content += f"- **Faithfulness**: {df['faithfulness'].mean():.4f}\n"
    if 'answer_relevancy' in df.columns:
        report_content += f"- **Answer Relevancy**: {df['answer_relevancy'].mean():.4f}\n"
        
    report_content += "\n### Detailed Query Results\n"
    report_content += df.to_markdown(index=False)
    
    with open("evaluation_report.md", "w", encoding="utf-8") as f:
        f.write(report_content)
        
    print("\nDetailed evaluation report saved to: evaluation_report.md")

if __name__ == "__main__":
    run_evaluation()
