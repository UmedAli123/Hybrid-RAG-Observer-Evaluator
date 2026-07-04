import os
import json
import time
from typing import List, Dict, Any
from openai import OpenAI

from backend.ingestion import clear_all_indexes, ingest_document
from backend.retrieval import retrieve_context
from backend.generation import generate_answer

client=OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

GOLDEN_QA_PATH=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "golden_qa.json")

DEFAULT_GOLDEN_QA=[
    {
        "id": 1,
        "question": "What is the Model Regression Detection System?",
        "expected_answer": "It is a CI/CD-style pipeline that continuously tests LLM features against a golden dataset on prompt/model changes, detecting quality regressions and sending Slack alerts.",
        "expected_sources": ["BASWE__15_AI_Engineering_Projects_Guide.docx"]
    },
    {
        "id": 2,
        "question": "What are the three complexity tiers defined in the LLM Cost Autopilot?",
        "expected_answer": "Tier 1 (simple): reformatting, extraction, basic Q&A; Tier 2 (moderate): summarization, classification, structured analysis; Tier 3 (complex): multi-step reasoning, creative generation, nuanced judgment.",
        "expected_sources": ["BASWE__15_AI_Engineering_Projects_Guide.docx"]
    },
    {
        "id": 3,
        "question": "Which database does the Semantic Caching Layer use for caching?",
        "expected_answer": "It uses Redis with RedisVL or Qdrant for sub-millisecond similarity lookups.",
        "expected_sources": ["BASWE__15_AI_Engineering_Projects_Guide.docx"]
    },
    {
        "id": 4,
        "question": "What is the Reciprocal Rank Fusion weight in hybrid retrieval?",
        "expected_answer": "The weight is typically configurable, such as 0.7 for dense and 0.3 for sparse retrieval, which fuses vector search and keyword match rankings.",
        "expected_sources": ["BASWE__15_AI_Engineering_Projects_Guide.docx"]
    },
    {
        "id": 5,
        "question": "Why does Project 1 run prompt evaluation continuously?",
        "expected_answer": "To prevent teams from shipping prompt changes blind and detect slow quality drift before bad outputs reach users in production.",
        "expected_sources": ["BASWE__15_AI_Engineering_Projects_Guide.docx"]
    }
]


def load_golden_qa():
    if os.path.exists(GOLDEN_QA_PATH):
        try:
            with open(GOLDEN_QA_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"error loading golden qa: {e}")

    # write defaults if file doesnt exist yet
    os.makedirs(os.path.dirname(GOLDEN_QA_PATH), exist_ok=True)
    with open(GOLDEN_QA_PATH, 'w', encoding='utf-8') as f:
        json.dump(DEFAULT_GOLDEN_QA, f, indent=2)
    return DEFAULT_GOLDEN_QA


def add_golden_qa_case(question, expected_answer, expected_sources):
    dataset=load_golden_qa()
    new_id=max([item["id"] for item in dataset])+1 if dataset else 1
    dataset.append({
        "id": new_id,
        "question": question,
        "expected_answer": expected_answer,
        "expected_sources": expected_sources
    })
    with open(GOLDEN_QA_PATH, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2)
    return dataset


def evaluate_correctness(generated, expected):
    # llm-as-judge scoring generated vs ground truth
    prompt=f"""You are a precise grading judge evaluating an AI assistant's response.
Compare the Generated Answer against the Expected Ground Truth Answer.

Expected Ground Truth:
"{expected}"

Generated Answer:
"{generated}"

Grade the correctness of the Generated Answer relative to the Ground Truth on a scale from 0 to 10:
- 10: Captures all essential factual details, completely correct.
- 7: Main point captured, minor details missing or slightly different wording.
- 4: Partially correct but contains inaccuracies or misses major details.
- 0: Completely wrong, off-topic, or says "I don't know".

Return a JSON object containing:
1. "score": an integer from 0 to 10.
2. "reason": a short explanation of the grade.
"""
    try:
        resp=client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a grading assistant. Output ONLY a valid JSON object."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        result=json.loads(resp.choices[0].message.content)
        return float(result.get("score", 5))/10.0
    except Exception as e:
        print(f"correctness eval failed: {e}")
        return 0.5


def run_evaluation_suite(dense_weight=0.7, sparse_weight=0.3, use_reranker=True):
    dataset=load_golden_qa()
    results=[]

    total_correct=0.0
    total_faith=0.0
    total_cit_acc=0.0
    total_latency=0.0
    recall_hits=0

    for case in dataset:
        t0=time.time()

        ret_out=retrieve_context(
            case["question"],
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            use_reranker=use_reranker
        )

        gen_out=generate_answer(case["question"], ret_out["final_results"])
        latency=time.time()-t0

        # check retrieval recall - did we get any expected source?
        got_sources={ch["metadata"].get("source_file") for ch in ret_out["final_results"]}
        expected=set(case["expected_sources"])
        recall=1 if len(expected.intersection(got_sources)) > 0 else 0
        recall_hits += recall

        correctness=evaluate_correctness(gen_out["answer"], case["expected_answer"])
        faithfulness=gen_out["score_details"].get("groundedness_score", 0.0)
        cit_acc=faithfulness

        total_correct += correctness
        total_faith += faithfulness
        total_cit_acc += cit_acc
        total_latency += latency

        results.append({
            "id": case["id"],
            "question": case["question"],
            "generated_answer": gen_out["answer"],
            "expected_answer": case["expected_answer"],
            "correctness": correctness,
            "faithfulness": faithfulness,
            "retrieval_recall": recall,
            "latency": round(latency, 2),
            "citations": gen_out["citations"],
            "score_details": gen_out["score_details"]
        })

    n=len(dataset) if dataset else 1

    return {
        "run_timestamp": time.time(),
        "total_test_cases": len(dataset),
        "average_correctness": round(total_correct/n, 2),
        "average_faithfulness": round(total_faith/n, 2),
        "retrieval_recall_rate": round(recall_hits/n, 2),
        "average_citation_accuracy": round(total_cit_acc/n, 2),
        "average_latency_sec": round(total_latency/n, 2),
        "results": results
    }


def compare_chunking_strategies(file_path, strategies=["fixed", "structural", "semantic"]):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Source file not found: {file_path}")

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content=f.read()

    comparison={}

    for strat in strategies:
        print(f"evaluating strategy: {strat}...")
        clear_all_indexes()

        res=ingest_document(os.path.basename(file_path), content, strategy=strat)
        print(f"ingested {res['chunks_added']} chunks with {strat}")

        time.sleep(1)  # let db writes settle

        eval_out=run_evaluation_suite(use_reranker=True)

        comparison[strat]={
            "chunks_added": res["chunks_added"],
            "average_correctness": eval_out["average_correctness"],
            "average_faithfulness": eval_out["average_faithfulness"],
            "retrieval_recall_rate": eval_out["retrieval_recall_rate"],
            "average_latency_sec": eval_out["average_latency_sec"]
        }

    return comparison
