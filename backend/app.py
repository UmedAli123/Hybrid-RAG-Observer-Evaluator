import os
import shutil
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.ingestion import ingest_document, list_documents, clear_all_indexes
from backend.retrieval import retrieve_context
from backend.generation import generate_answer
from backend.eval import run_evaluation_suite, add_golden_qa_case, compare_chunking_strategies, load_golden_qa

app=FastAPI(title="Hybrid RAG Dashboard API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    query: str
    dense_weight: float=0.7
    sparse_weight: float=0.3
    use_reranker: bool=True

class EvalCaseRequest(BaseModel):
    question: str
    expected_answer: str
    expected_sources: list[str]


@app.post("/v1/ingest")
async def api_ingest_document(
    file: UploadFile=File(...),
    strategy: str=Form("structural")
):
    if strategy not in ["fixed", "structural", "semantic"]:
        raise HTTPException(status_code=400, detail="Invalid strategy. Use 'fixed', 'structural', or 'semantic'.")

    temp_dir=os.path.join(os.path.dirname(__file__), "temp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_path=os.path.join(temp_dir, file.filename)

    try:
        with open(temp_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)

        ext=os.path.splitext(file.filename)[1].lower()
        if ext in [".txt", ".md", ".json"]:
            with open(temp_path, "r", encoding="utf-8", errors="ignore") as f:
                content=f.read()
        elif ext == ".docx":
            import zipfile
            import xml.etree.ElementTree as ET
            with zipfile.ZipFile(temp_path) as z:
                doc_xml=z.read('word/document.xml')
                root=ET.fromstring(doc_xml)
                texts=[]
                for elem in root.iter():
                    if elem.tag.endswith('t'):
                        if elem.text:
                            texts.append(elem.text)
                    elif elem.tag.endswith('p'):
                        texts.append('\n')
                content="".join(texts)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

        result=ingest_document(file.filename, content, strategy=strategy)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/v1/ask")
async def api_ask_pipeline(request: AskRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        retrieval_out=retrieve_context(
            request.query,
            dense_weight=request.dense_weight,
            sparse_weight=request.sparse_weight,
            use_reranker=request.use_reranker
        )

        gen_out=generate_answer(request.query, retrieval_out["final_results"])

        return {
            "query": request.query,
            "answer": gen_out["answer"],
            "citations": gen_out["citations"],
            "score_details": gen_out["score_details"],
            "unsupported_claims_count": gen_out["unsupported_claims_count"],
            "retrieval_details": {
                "dense_results": retrieval_out["dense_results"],
                "sparse_results": retrieval_out["sparse_results"],
                "fused_results": retrieval_out["fused_results"],
                "final_results": retrieval_out["final_results"]
            }
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {str(e)}")


@app.get("/v1/documents")
async def api_list_documents():
    try:
        return {"documents": list_documents()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/v1/documents")
async def api_clear_indexes():
    try:
        clear_all_indexes()
        return {"status": "success", "message": "All indexes cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/evaluation")
async def api_run_eval_suite():
    try:
        return run_evaluation_suite()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/evaluation/golden")
async def api_get_golden_cases():
    try:
        return load_golden_qa()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/evaluation/add")
async def api_add_eval_case(request: EvalCaseRequest):
    try:
        updated=add_golden_qa_case(
            request.question,
            request.expected_answer,
            request.expected_sources
        )
        return {"status": "success", "dataset": updated}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/evaluation/compare")
async def api_compare_chunking_strategies(
    file_name: str=Form(...),
    strategies: str=Form("fixed,structural,semantic")
):
    target=os.path.join("/Users/datascientist/Downloads/BASWE_AI", file_name)
    if not os.path.exists(target):
        # fallback to extracted text if available
        target="/Users/datascientist/.gemini/antigravity-ide/brain/911462ff-2fd4-4ec0-8141-5398642d5d21/scratch/extracted_text.txt"
        if not os.path.exists(target):
            raise HTTPException(status_code=404, detail=f"File {file_name} not found.")

    strat_list=[s.strip() for s in strategies.split(",") if s.strip()]
    try:
        results=compare_chunking_strategies(target, strategies=strat_list)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# serve frontend
frontend_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")
else:
    print(f"Warning: frontend dir '{frontend_path}' not found, skipping mount")
