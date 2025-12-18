from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy, AnswerCorrectness, ContextPrecision, ContextRecall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import Dataset
from openai import OpenAI
import requests
import json
import os
from dotenv import load_dotenv

eval_data_file = "eval/eval_data_FINAL.json"
eval_result_file = "eval/eval_result_FINAL.json"

# Load environment variables from .env file
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ============ Set ragas LLM and Embeddings ============
llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings())

# Instance metrics
faithfulness = Faithfulness(llm=llm)
answer_relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)
answer_correctness = AnswerCorrectness(llm=llm)
context_precision = ContextPrecision(llm=llm)
context_recall = ContextRecall(llm=llm)


# ============ Prepare test dataset ============
# Load test data from JSON file
def load_eval_data() -> list[dict[str, str]]:
    with open(eval_data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Convert to the format expected by the evaluation
    eval_questions: list[dict[str, str]] = []
    for item in data:
        gt = item['ground_truth']
        ground_truth_text = f"{gt['answer']}\n\nRelevant Credits:\n{gt['chapters']}"
        
        eval_questions.append({
            "question": item["question"],
            "ground_truth": ground_truth_text
        })
    
    return eval_questions[:]

eval_questions = load_eval_data()

# ============ Generate RAG answer ============
def get_rag_response(question: str) -> dict[str, any]:
    try:
        resp = requests.post(
            "http://127.0.0.1:8080/query",
            json={"question": question, "top_k": 5}
        )
        
        print(f"Status: {resp.status_code}")
        print(f"Response text: {resp.text[:300]}") 
        
        if resp.status_code != 200:
            # raise Exception(f"API error: {resp.status_code} - {resp.text}")
            print(f"API error {resp.status_code}: {question[:50]}...")
            return
        
        data = resp.json()
        return {
            "answer": data["answer"],
            "contexts": data["contexts"]
        }
    
    except Exception as e:
        print(f"Request failed: {e}")
        return

# ============ Generate Baseline answer ============
def get_baseline_response(question: str) -> dict[str, any]:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer questions about LEED green building certification."},
            {"role": "user", "content": question}
        ]
    )
    return {
        "answer": response.choices[0].message.content,
        "contexts": []  # baseline has no context
    }


# ============ Run Evaluation ============
def run_comparison() -> tuple:
    rag_results = []
    baseline_results = []
    
    for i, item in enumerate(eval_questions, 1):
        print(f"Processing {i}/{len(eval_questions)}")
        q = item["question"]
        ground_truth = item["ground_truth"]
        
        # RAG
        rag_resp = get_rag_response(q)
        if rag_resp is None:
            print(f"   Skipped question {i}")
            continue

        rag_results.append({
            "question": q,
            "answer": rag_resp["answer"],
            "contexts": rag_resp["contexts"],
            "ground_truth": ground_truth
        })
        
        # Baseline
        baseline_resp = get_baseline_response(q)
        baseline_results.append({
            "question": q,
            "answer": baseline_resp["answer"],
            "contexts": baseline_resp["contexts"],
            "ground_truth": ground_truth
        })
    
    # Build Dataset
    rag_dataset = Dataset.from_dict({
        "user_input": [r["question"] for r in rag_results],
        "response": [r["answer"] for r in rag_results],
        "retrieved_contexts": [r["contexts"] for r in rag_results],
        "reference": [r["ground_truth"] for r in rag_results]
    })
    
    baseline_dataset = Dataset.from_dict({
        "user_input": [r["question"] for r in baseline_results],
        "response": [r["answer"] for r in baseline_results],
        "retrieved_contexts": [r["contexts"] for r in baseline_results],
        "reference": [r["ground_truth"] for r in baseline_results]
    })
    
    # RAG metrics
    rag_metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        answer_correctness
    ]
    
    # Baseline metrics (no context-dependent metrics)
    baseline_metrics = [
        answer_relevancy,
        answer_correctness
    ]
    
    print("\n=== Evaluating RAG Results ===")
    rag_result = evaluate(dataset=rag_dataset, metrics=rag_metrics)
    rag_df = rag_result.to_pandas()
    print(rag_df)
    
    print("\n=== Evaluating Baseline (LLM only) Results ===")
    baseline_result = evaluate(dataset=baseline_dataset, metrics=baseline_metrics)
    baseline_df = baseline_result.to_pandas()
    print(baseline_df)
    

    # ============ Saving result ============
    print(f"\n=== Saving Results {eval_result_file} ===")

    def safe_float(value):
        import math
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        return float(value)

    # ============ Calculate metric mean ============
    rag_mean_scores = {col: rag_df[col].mean() for col in rag_df.columns if col not in ['user_input', 'response', 'retrieved_contexts', 'reference']}
    baseline_mean_scores = {col: baseline_df[col].mean() for col in baseline_df.columns if col not in ['user_input', 'response', 'retrieved_contexts', 'reference']}
    
    print("\n=== Mean Scores ===")
    print(f"RAG Mean: {rag_mean_scores}")
    print(f"Baseline Mean: {baseline_mean_scores}")
    
    output = {
        "metadata": {
            "total_questions": len(eval_questions),
            "valid_responses": len(rag_results),
            "rag_metrics": ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"],
            "baseline_metrics": ["answer_relevancy", "answer_correctness"]
        },
        "rag_mean_scores": {k: safe_float(v) for k, v in rag_mean_scores.items()},
        "baseline_mean_scores": {k: safe_float(v) for k, v in baseline_mean_scores.items()},
        "rag_per_question_scores": rag_df.to_dict(orient='records'),
        "baseline_per_question_scores": baseline_df.to_dict(orient='records'),
        "rag_detailed_results": rag_results,
        "baseline_detailed_results": baseline_results
    }
    
    with open(eval_result_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"✓ Results saved {eval_result_file}")
    
    return rag_df, baseline_df

if __name__ == "__main__":
    run_comparison()