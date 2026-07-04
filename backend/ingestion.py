import os
import re
import json
import pickle
import hashlib
from typing import List, Dict, Any
import numpy as np
from openai import OpenAI

DATA_DIR=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)
CHROMA_DB_PATH=os.path.join(DATA_DIR, "chroma")
BM25_INDEX_PATH=os.path.join(DATA_DIR, "bm25_corpus.pkl")


def get_chroma_client():
    import chromadb
    return chromadb.PersistentClient(path=CHROMA_DB_PATH)

def get_chroma_collection():
    import chromadb
    from chromadb.utils import embedding_functions
    client=get_chroma_client()
    ef=embedding_functions.ONNXMiniLM_L6_V2()
    return client.get_or_create_collection(name="rag_documents", embedding_function=ef)


# --- chunking ---

def clean_text(text):
    text=re.sub(r'\s+', ' ', text)
    return text.strip()

def chunk_fixed_size(text, chunk_size=500, chunk_overlap=100):
    chunks=[]
    text_len=len(text)
    start=0
    idx=0

    while start < text_len:
        end=min(start+chunk_size, text_len)
        if end < text_len:
            while end > start and text[end] not in (' ', '\n', '.', ','):
                end -= 1
            if end == start:
                end=min(start+chunk_size, text_len)

        chunk_txt=text[start:end].strip()
        if chunk_txt:
            chunks.append({
                "content": chunk_txt,
                "metadata": {
                    "strategy": "fixed",
                    "chunk_index": idx,
                    "section_heading": "General"
                }
            })
            idx += 1

        start=end-chunk_overlap
        if start >= text_len-chunk_overlap:
            break

    return chunks


def chunk_structural(text):
    # split by markdown headings
    heading_pat=re.compile(r'(^|\n)(#{1,6}\s+[^\n]+)\n')
    parts=heading_pat.split(text)
    chunks=[]

    current_heading="Introduction"
    prefix=parts[0].strip()
    if prefix:
        chunks.extend(chunk_fixed_size(prefix, chunk_size=600, chunk_overlap=100))
        for c in chunks:
            c["metadata"]["section_heading"]="Introduction"
            c["metadata"]["strategy"]="structural"

    i=1
    chunk_idx=len(chunks)
    while i < len(parts):
        if i+2 < len(parts):
            heading=parts[i+1].strip().replace('#', '').strip()
            body=parts[i+2].strip()
            if body:
                sec_chunks=chunk_fixed_size(body, chunk_size=800, chunk_overlap=150)
                for sc in sec_chunks:
                    sc["metadata"]["section_heading"]=heading
                    sc["metadata"]["strategy"]="structural"
                    sc["metadata"]["chunk_index"]=chunk_idx
                    chunks.append(sc)
                    chunk_idx += 1
        i += 3

    return chunks


_local_ef=None

def get_embeddings(texts):
    if not texts:
        return []
    global _local_ef
    if _local_ef is None:
        from chromadb.utils import embedding_functions
        _local_ef=embedding_functions.ONNXMiniLM_L6_V2()
    return _local_ef(texts)


def chunk_semantic(text, sim_threshold=0.65):
    # split into sentences, embed each, split where similarity drops
    sentences=re.split(r'(?<=[.!?])\s+', text)
    sentences=[s.strip() for s in sentences if s.strip()]
    if not sentences:
        return []

    try:
        embeddings=get_embeddings(sentences)
    except Exception as e:
        print(f"embedding error in semantic chunking: {e}")
        return chunk_fixed_size(text)  # fallback

    chunks=[]
    current=[sentences[0]]
    idx=0

    for i in range(1, len(sentences)):
        v1=np.array(embeddings[i-1])
        v2=np.array(embeddings[i])
        sim=np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9)

        if sim < sim_threshold and len(" ".join(current)) > 200:
            chunks.append({
                "content": " ".join(current),
                "metadata": {
                    "strategy": "semantic",
                    "chunk_index": idx,
                    "section_heading": "Semantic Chunk"
                }
            })
            idx += 1
            current=[sentences[i]]
        else:
            current.append(sentences[i])

    if current:
        chunks.append({
            "content": " ".join(current),
            "metadata": {
                "strategy": "semantic",
                "chunk_index": idx,
                "section_heading": "Semantic Chunk"
            }
        })

    return chunks


# --- ingestion pipeline ---

def calculate_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def ingest_document(file_name, content, strategy="structural"):
    if strategy == "fixed":
        chunks=chunk_fixed_size(content)
    elif strategy == "structural":
        chunks=chunk_structural(content)
    elif strategy == "semantic":
        chunks=chunk_semantic(content)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    if not chunks:
        return {"file_name": file_name, "chunks_added": 0, "chunks_skipped": 0}

    for i, c in enumerate(chunks):
        c["metadata"]["source_file"]=file_name
        c["metadata"]["hash"]=calculate_hash(c["content"])

    collection=get_chroma_collection()

    # grab existing hashes to skip dupes
    existing_hashes=set()
    try:
        results=collection.get(include=["metadatas"])
        if results and results.get("metadatas"):
            for meta in results["metadatas"]:
                if meta and "hash" in meta:
                    existing_hashes.add(meta["hash"])
    except Exception as e:
        print(f"error querying existing metadata: {e}")

    to_index=[]
    skipped=0
    for c in chunks:
        if c["metadata"]["hash"] in existing_hashes:
            skipped += 1
        else:
            to_index.append(c)

    if not to_index:
        return {"file_name": file_name, "chunks_added": 0, "chunks_skipped": skipped}

    texts=[c["content"] for c in to_index]
    try:
        embeddings=get_embeddings(texts)
    except Exception as e:
        raise RuntimeError(f"Failed to embed: {e}")

    ids=[f"{file_name}_{c['metadata']['strategy']}_{c['metadata']['chunk_index']}_{c['metadata']['hash'][:10]}" for c in to_index]
    metadatas=[c["metadata"] for c in to_index]

    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    update_bm25_corpus(to_index)

    return {
        "file_name": file_name,
        "chunks_added": len(to_index),
        "chunks_skipped": skipped
    }


def update_bm25_corpus(new_chunks):
    corpus=[]
    if os.path.exists(BM25_INDEX_PATH):
        try:
            with open(BM25_INDEX_PATH, 'rb') as f:
                corpus=pickle.load(f)
        except Exception as e:
            print(f"error loading bm25 index: {e}")

    existing={c["metadata"]["hash"] for c in corpus if "metadata" in c and "hash" in c["metadata"]}

    added=0
    for chunk in new_chunks:
        if chunk["metadata"]["hash"] not in existing:
            corpus.append(chunk)
            added += 1

    if added > 0:
        with open(BM25_INDEX_PATH, 'wb') as f:
            pickle.dump(corpus, f)
        print(f"added {added} chunks to bm25 index")


def list_documents():
    collection=get_chroma_collection()
    results=collection.get(include=["metadatas"])
    names=set()
    if results and results.get("metadatas"):
        for meta in results["metadatas"]:
            if meta and "source_file" in meta:
                names.add(meta["source_file"])
    return sorted(list(names))


def clear_all_indexes():
    collection=get_chroma_collection()
    results=collection.get()
    if results and results["ids"]:
        collection.delete(ids=results["ids"])

    if os.path.exists(BM25_INDEX_PATH):
        try:
            os.remove(BM25_INDEX_PATH)
        except Exception as e:
            print(f"error removing bm25 file: {e}")
    print("cleared all indexes")
