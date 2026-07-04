import os
import re
import json
import numpy as np
from typing import List, Dict, Any, Tuple
from openai import OpenAI

client=OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


def extract_claims_and_citations(text):
    # split by sentence boundaries
    sentences=re.split(r'(?<=[.!?])\s+', text)
    claims=[]

    for sent in sentences:
        cits=re.findall(r'\[(\d+)\]', sent)
        if cits:
            clean=re.sub(r'\s*\[\d+\]\s*', ' ', sent).strip()
            clean=re.sub(r'\s+', ' ', clean)
            for c in cits:
                claims.append({
                    "claim": clean,
                    "citation_index": int(c),
                    "original_sentence": sent.strip()
                })
    return claims


def verify_single_citation(claim, context_chunk):
    # uses llm-as-judge to check if chunk supports the claim
    prompt=f"""You are an objective factual auditing assistant. 
Your task is to verify if the Claim is directly supported by the Context Chunk provided.

Context Chunk:
"{context_chunk}"

Claim to verify:
"{claim}"

Review the Context Chunk carefully. Is the Claim fully supported and grounded in the Context Chunk?
Return your answer as a JSON object with two fields:
1. "supported": true if the context chunk supports the claim, false otherwise.
2. "reason": a short, one-sentence explanation of why the claim is or is not supported.

Do not output any explanation outside of the JSON object.
"""
    try:
        resp=client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a factual verification judge. Output ONLY a valid JSON object."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        )

        result=json.loads(resp.choices[0].message.content)
        return result.get("supported", False), result.get("reason", "No reason given.")
    except Exception as e:
        print(f"citation verify error: {e}")
        return False, f"Verification failed: {str(e)}"


def verify_all_citations(claims, retrieved_chunks):
    verified=[]

    for c in claims:
        cit_idx=c["citation_index"]
        chunk_idx=cit_idx-1  # citations are 1-based, list is 0-based

        if 0 <= chunk_idx < len(retrieved_chunks):
            ctx=retrieved_chunks[chunk_idx]["content"]
            src=retrieved_chunks[chunk_idx]["metadata"].get("source_file", "unknown")
            section=retrieved_chunks[chunk_idx]["metadata"].get("section_heading", "unknown")

            supported, reason=verify_single_citation(c["claim"], ctx)

            verified.append({
                "claim": c["claim"],
                "citation_index": cit_idx,
                "source_file": src,
                "section_heading": section,
                "supported": supported,
                "reason": reason
            })
        else:
            # hallucinated citation index
            verified.append({
                "claim": c["claim"],
                "citation_index": cit_idx,
                "source_file": "unknown",
                "section_heading": "unknown",
                "supported": False,
                "reason": f"Citation [{cit_idx}] doesn't exist in retrieved context."
            })

    return verified


def evaluate_completeness(query, answer):
    prompt=f"""You are an expert QA evaluator.
Evaluate if the following Answer fully addresses and answers the user Query.

Query: "{query}"
Answer: "{answer}"

Rate the completeness of the answer on a scale of 0 to 10:
- 10: Answer fully and completely answers all parts of the query.
- 5: Answer partially addresses the query but misses key components or is vague.
- 0: Answer is completely off-topic or doesn't address the query at all.

Return a JSON object with:
1. "score": an integer from 0 to 10.
2. "reason": a brief explanation for the score.
"""
    try:
        resp=client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a completeness evaluator. Output ONLY a valid JSON object."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        )

        result=json.loads(resp.choices[0].message.content)
        return float(result.get("score", 5))/10.0
    except Exception as e:
        print(f"completeness eval error: {e}")
        return 0.5


def calculate_composite_score(retrieved_chunks, verified_citations, completeness_score):
    # weights: 40% groundedness, 30% retrieval relevance, 30% completeness
    if not verified_citations:
        groundedness=1.0 if len(retrieved_chunks)==0 else 0.0
    else:
        supported_n=sum(1 for c in verified_citations if c["supported"])
        groundedness=supported_n/len(verified_citations)

    # avg similarity of chunks backing supported citations
    used_idxs={c["citation_index"]-1 for c in verified_citations if c["supported"]}
    if used_idxs:
        rel_scores=[]
        for idx in used_idxs:
            if 0 <= idx < len(retrieved_chunks):
                rel_scores.append(retrieved_chunks[idx].get("score", 0.5))
        retrieval_rel=float(np.mean(rel_scores)) if rel_scores else 0.0
    else:
        retrieval_rel=0.0

    composite=(0.4*groundedness)+(0.3*retrieval_rel)+(0.3*completeness_score)

    return {
        "composite_score": float(round(composite, 3)),
        "groundedness_score": float(round(groundedness, 2)),
        "retrieval_relevance_score": float(round(retrieval_rel, 2)),
        "completeness_score": float(round(completeness_score, 2))
    }


def generate_answer(query, retrieved_chunks):
    if not retrieved_chunks:
        return {
            "answer": "I could not find any relevant documentation to answer this question.",
            "citations": [],
            "score_details": {
                "composite_score": 0.0, "groundedness_score": 0.0,
                "retrieval_relevance_score": 0.0, "completeness_score": 0.0
            },
            "unsupported_claims_count": 0
        }

    # build context blocks for the prompt
    ctx_text=""
    for i, chunk in enumerate(retrieved_chunks):
        ref=i+1
        src=chunk["metadata"].get("source_file", "unknown")
        sec=chunk["metadata"].get("section_heading", "general")
        ctx_text += f"--- CONTEXT BLOCK [{ref}] (Source: {src} > {sec}) ---\n{chunk['content']}\n\n"

    sys_prompt="""You are a precise technical documentation assistant.
Your job is to answer the user query based ONLY on the provided Context Blocks. 

Follow these strict rules:
1. Grounding: Every fact or statement in your answer must be directly supported by one of the Context Blocks. Do not assume or extrapolate.
2. Citation Format: Append inline bracketed citations matching the context block number immediately after the sentence or clause containing the statement.
   Example sentence: "To configure the server port, set the PORT environment variable [2]."
   Example with multiple sources: "Both API gateways support rate limiting [1][3]."
3. Strictness: If the context blocks do not contain the answer, state clearly: "I cannot answer this question based on the provided documentation." Do not try to make up an answer.
4. Style: Keep answers professional, concise, and structured.
"""

    try:
        resp=client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Context Blocks:\n{ctx_text}\nQuery: \"{query}\""}
            ],
            temperature=0.0
        )

        answer=resp.choices[0].message.content.strip()

        if "cannot answer" in answer.lower() or "not find any relevant" in answer.lower():
            return {
                "answer": answer,
                "citations": [],
                "score_details": {
                    "composite_score": 0.0, "groundedness_score": 0.0,
                    "retrieval_relevance_score": 0.0, "completeness_score": 0.0
                },
                "unsupported_claims_count": 0
            }

        # parse and verify citations
        claims=extract_claims_and_citations(answer)
        verified=verify_all_citations(claims, retrieved_chunks)
        completeness=evaluate_completeness(query, answer)
        scores=calculate_composite_score(retrieved_chunks, verified, completeness)

        unsupported=sum(1 for c in verified if not c["supported"])

        return {
            "answer": answer,
            "citations": verified,
            "score_details": scores,
            "unsupported_claims_count": unsupported
        }

    except Exception as e:
        print(f"generation failed: {e}")
        return {
            "answer": f"Error generating answer: {str(e)}",
            "citations": [],
            "score_details": {
                "composite_score": 0.0, "groundedness_score": 0.0,
                "retrieval_relevance_score": 0.0, "completeness_score": 0.0
            },
            "unsupported_claims_count": 0
        }
