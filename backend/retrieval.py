import os
import re
import json
import pickle
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi

from backend.ingestion import get_chroma_collection, get_embeddings, BM25_INDEX_PATH

client=OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


def tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())


def run_dense_retrieval(query, top_k=10):
    collection=get_chroma_collection()

    try:
        q_embed=get_embeddings([query])[0]
    except Exception as e:
        print(f"error embedding query: {e}")
        return []

    results=collection.query(
        query_embeddings=[q_embed],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    out=[]
    if results and results.get("documents") and results["documents"]:
        docs=results["documents"][0]
        metas=results["metadatas"][0]
        dists=results["distances"][0]

        for i in range(len(docs)):
            # convert distance to similarity
            sim=1.0-(dists[i]/2.0)
            out.append({
                "content": docs[i],
                "metadata": metas[i],
                "score": float(sim),
                "type": "dense"
            })

    return out


def run_sparse_retrieval(query, top_k=10):
    if not os.path.exists(BM25_INDEX_PATH):
        print("bm25 corpus missing, ingest docs first")
        return []

    try:
        with open(BM25_INDEX_PATH, 'rb') as f:
            corpus=pickle.load(f)
    except Exception as e:
        print(f"error loading bm25: {e}")
        return []

    if not corpus:
        return []

    tokenized_corpus=[tokenize(doc["content"]) for doc in corpus]
    bm25=BM25Okapi(tokenized_corpus)

    tok_query=tokenize(query)
    scores=bm25.get_scores(tok_query)

    scored=list(zip(scores, corpus))
    scored.sort(key=lambda x: x[0], reverse=True)

    out=[]
    for score, doc in scored[:top_k]:
        if score > 0:
            norm=float(score/(max(scores)+1e-9))
            out.append({
                "content": doc["content"],
                "metadata": doc["metadata"],
                "score": norm,
                "raw_bm25_score": float(score),
                "type": "sparse"
            })

    return out


def reciprocal_rank_fusion(dense_results, sparse_results, rrf_k=60, dense_weight=0.7, sparse_weight=0.3):
    rrf_scores={}
    doc_map={}

    for rank, doc in enumerate(dense_results):
        h=doc["metadata"]["hash"]
        doc_map[h]=doc
        if h not in rrf_scores:
            rrf_scores[h]=0.0
        rrf_scores[h] += dense_weight*(1.0/(rrf_k+rank+1))

    for rank, doc in enumerate(sparse_results):
        h=doc["metadata"]["hash"]
        doc_map[h]=doc
        if h not in rrf_scores:
            rrf_scores[h]=0.0
        rrf_scores[h] += sparse_weight*(1.0/(rrf_k+rank+1))

    sorted_hashes=sorted(rrf_scores.keys(), key=lambda h: rrf_scores[h], reverse=True)

    fused=[]
    for h in sorted_hashes:
        doc=doc_map[h].copy()
        doc["rrf_score"]=float(rrf_scores[h])
        # track where each doc came from
        d_rank=next((i+1 for i, d in enumerate(dense_results) if d["metadata"]["hash"]==h), None)
        s_rank=next((i+1 for i, d in enumerate(sparse_results) if d["metadata"]["hash"]==h), None)
        doc["dense_rank"]=d_rank
        doc["sparse_rank"]=s_rank
        fused.append(doc)

    return fused


def run_llm_reranking(query, candidates, top_n=5):
    if not candidates:
        return []

    # only rerank top 15 to keep costs down
    pool=candidates[:15]

    cand_text=""
    for i, c in enumerate(pool):
        cand_text += f"--- CANDIDATE ID: {i} ---\n{c['content']}\n\n"

    prompt=f"""You are an expert information retrieval evaluator. 
Given a user query and a list of candidate context document chunks, evaluate and rank the candidates based on how helpful they are for answering the query.

User Query: "{query}"

Candidates:
{cand_text}

Return the top {top_n} most relevant candidate IDs as a JSON array of integers, most relevant first.
Example: [3, 0, 5]
Output ONLY the JSON array, nothing else.
"""
    try:
        resp=client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a search reranker. Output ONLY a raw JSON array of integers."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        )

        raw=resp.choices[0].message.content.strip()
        data=json.loads(raw)

        # handle both dict and list responses
        if isinstance(data, dict):
            indices=[]
            for val in data.values():
                if isinstance(val, list):
                    indices=val
                    break
        elif isinstance(data, list):
            indices=data
        else:
            indices=[]

        reranked=[]
        seen=set()
        for idx in indices:
            try:
                idx=int(idx)
                if 0 <= idx < len(pool) and idx not in seen:
                    cand=pool[idx].copy()
                    cand["rerank_score"]=len(indices)-len(reranked)
                    reranked.append(cand)
                    seen.add(idx)
            except (ValueError, TypeError):
                continue

        # fill remaining slots if LLM output was incomplete
        for i, cand in enumerate(pool):
            if i not in seen and len(reranked) < top_n:
                cand=cand.copy()
                cand["rerank_score"]=0
                reranked.append(cand)
                seen.add(i)

        return reranked[:top_n]

    except Exception as e:
        print(f"reranking failed, falling back to rrf order: {e}")
        for i, cand in enumerate(pool[:top_n]):
            cand=cand.copy()
            cand["rerank_score"]=top_n-i
        return pool[:top_n]


def retrieve_context(query, dense_weight=0.7, sparse_weight=0.3, top_k_retrieve=15, top_n_final=5, use_reranker=True):
    dense=run_dense_retrieval(query, top_k=top_k_retrieve)
    sparse=run_sparse_retrieval(query, top_k=top_k_retrieve)

    fused=reciprocal_rank_fusion(dense, sparse, dense_weight=dense_weight, sparse_weight=sparse_weight)

    if use_reranker:
        final=run_llm_reranking(query, fused, top_n=top_n_final)
    else:
        final=fused[:top_n_final]
        for i, item in enumerate(final):
            item["rerank_score"]=top_n_final-i

    return {
        "query": query,
        "dense_results": dense,
        "sparse_results": sparse,
        "fused_results": fused,
        "final_results": final
    }
