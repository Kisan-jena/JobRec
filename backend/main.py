"""
Job Recommendation System - FastAPI Application
"""

import os
import sys
from contextlib import asynccontextmanager

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import pandas as pd

# Load environment variables
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from backend.data_loader import (
    load_jobs,
)
from backend.resume_parser import parse_resume
from backend.embeddings import (
    encode_batch,
    save_embeddings,
    load_embeddings,
)
from backend.vector_store import (
    build_index,
    save_index,
    is_index_ready,
)
from backend.recommender import get_recommendations
from backend.llm_service import (
    explain_recommendation,
    is_available as llm_available,
)
from backend.rag import rag_recommend

# ─── Global State ────────────────────────────────────────────────────────────

jobs_df: pd.DataFrame | None = None
current_resume: dict | None = None

UPLOAD_DIR = os.path.join(PROJECT_ROOT, "uploads")
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ─── Lifespan Handler (Modern FastAPI) ───────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load jobs from CSV dataset. Manual scraping available via API."""
    global jobs_df
    try:
        print("🚀 Initializing Job Recommendation System (CSV Mode)...")

        # Load from CSV (postings.csv) - Load ALL available jobs
        jobs_df = load_jobs()

        print(f"✅ Loaded {len(jobs_df)} jobs from dataset")

        # Check if we have jobs to work with
        if jobs_df is None or len(jobs_df) == 0:
            print("⚠️  No jobs loaded. Please add data or use manual scraping endpoint.")
            yield
            return

        # Try loading existing FAISS index
        if is_index_ready():
            print("✅ FAISS index loaded from disk")
        else:
            # Auto-build FAISS index
            print("⏳ Building FAISS index for the first time...")
            try:
                texts = jobs_df["combined_text"].tolist()
                embeddings = encode_batch(texts)
                save_embeddings(embeddings)
                index = build_index(embeddings)
                save_index(index)
                print(f"✅ FAISS index built with {len(jobs_df)} vectors")
            except Exception as e:
                print(f"⚠️  Could not build FAISS index: {e}")

    except Exception as e:
        print(f"⚠️  Startup error: {e}")
        import traceback

        traceback.print_exc()

    print("✅ Application ready!")
    yield  # At this point, app is running

    # Cleanup on shutdown (if needed)
    print("👋 Application shutting down...")


# ─── App Setup ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="🎯 AI Job Recommendation System",
    description="AI-powered job recommendations using Sentence Transformers, FAISS, and Groq LLM",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Frontend ─────────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the frontend HTML page."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(
        content="<h1>Frontend not found</h1><p>Place index.html in frontend/ folder.</p>"
    )


# ─── API Endpoints ───────────────────────────────────────────────────────────


@app.get("/api/status")
async def get_status():
    """Get system status."""
    return {
        "status": "running",
        "jobs_loaded": jobs_df is not None and len(jobs_df) > 0,
        "total_jobs": len(jobs_df) if jobs_df is not None else 0,
        "index_ready": is_index_ready(),
        "llm_available": llm_available(),
        "resume_uploaded": current_resume is not None,
    }


@app.post("/api/index/build")
async def build_job_index():
    """Build FAISS index from job embeddings."""
    global jobs_df

    if jobs_df is None or len(jobs_df) == 0:
        raise HTTPException(
            status_code=400,
            detail="No jobs loaded. Place job_postings.csv in data/ folder.",
        )

    try:
        # Check for cached embeddings
        cached = load_embeddings()
        if cached is not None and len(cached) == len(jobs_df):
            embeddings = cached
            print("Using cached embeddings")
        else:
            # Generate embeddings
            print(f"Generating embeddings for {len(jobs_df)} jobs...")
            texts = jobs_df["combined_text"].tolist()
            embeddings = encode_batch(texts)
            save_embeddings(embeddings)
            print("Embeddings generated and saved!")

        # Build FAISS index
        index = build_index(embeddings)
        save_index(index)

        return {
            "status": "success",
            "message": f"FAISS index built with {index.ntotal} vectors",
            "dimensions": embeddings.shape[1],
            "total_jobs": index.ntotal,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error building index: {str(e)}")


@app.post("/api/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    """Upload and parse a resume PDF."""
    global current_resume

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    try:
        contents = await file.read()

        # Save file
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as f:
            f.write(contents)

        # Parse resume
        parsed = parse_resume(contents)
        current_resume = parsed

        return {
            "status": "success",
            "filename": file.filename,
            "name": parsed.get("name", ""),
            "email": parsed.get("email", ""),
            "phone": parsed.get("phone", ""),
            "skills": parsed.get("skills", []),
            "experience": parsed.get("experience", []),
            "education": parsed.get("education", []),
            "summary": parsed.get("summary", "")[:300],
            "text_length": len(parsed.get("raw_text", "")),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error parsing resume: {str(e)}")


@app.post("/api/recommend")
async def recommend_jobs(
    top_k: int = Form(default=15),
    location: str = Form(default=None),
    work_type: str = Form(default=None),
    min_salary: float = Form(default=None),
    use_rag: bool = Form(default=False),
    query: str = Form(default=None),
):
    """Get job recommendations based on uploaded resume."""
    global current_resume, jobs_df

    if current_resume is None:
        raise HTTPException(
            status_code=400, detail="No resume uploaded. Upload a resume first."
        )

    if jobs_df is None or len(jobs_df) == 0:
        raise HTTPException(status_code=400, detail="No jobs loaded.")

    if not is_index_ready():
        raise HTTPException(
            status_code=400,
            detail="FAISS index not built. Call /api/index/build first.",
        )

    try:
        resume_text = current_resume.get("raw_text", "")

        if use_rag:
            result = await rag_recommend(
                resume_text=resume_text,
                jobs_df=jobs_df,
                user_query=query,
                top_k=top_k,
                location_pref=location,
                work_type_pref=work_type,
                min_salary=min_salary,
            )
            return result
        else:
            recommendations = get_recommendations(
                resume_text=resume_text,
                jobs_df=jobs_df,
                top_k=top_k,
                location_pref=location,
                work_type_pref=work_type,
                min_salary=min_salary,
            )
            return {
                "recommendations": recommendations,
                "total_retrieved": len(recommendations),
                "llm_response": None,
            }
    except Exception as e:
        error_msg = str(e)
        print(f"❌ Recommendation endpoint error: {error_msg}")
        import traceback

        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Error getting recommendations: {error_msg}"
        )


@app.post("/api/explain")
async def explain_job(
    job_index: int = Form(...),
):
    """Get AI explanation for why a job matches the resume."""
    global current_resume, jobs_df

    if current_resume is None:
        raise HTTPException(status_code=400, detail="No resume uploaded.")

    if jobs_df is None or job_index >= len(jobs_df):
        raise HTTPException(status_code=400, detail="Invalid job index.")

    try:
        job = jobs_df.iloc[job_index]
        job_dict = {
            "title": str(job.get("title", "")),
            "company": str(job.get("company", "")),
            "location": str(job.get("location", "")),
            "description": str(job.get("description", ""))[:600],
            "match_percentage": 0,
        }

        resume_summary = current_resume.get("raw_text", "")[:800]
        explanation = await explain_recommendation(resume_summary, job_dict)

        return {
            "explanation": explanation,
            "llm_used": llm_available(),
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error generating explanation: {str(e)}"
        )


@app.get("/api/jobs/stats")
async def get_job_stats():
    """Get dataset statistics."""
    global jobs_df

    if jobs_df is None:
        raise HTTPException(status_code=400, detail="No jobs loaded.")

    stats = {
        "total_jobs": len(jobs_df),
        "locations": jobs_df["location"].value_counts().head(10).to_dict(),
        "work_types": jobs_df["work_type"].value_counts().to_dict(),
        "top_titles": jobs_df["title"].value_counts().head(10).to_dict(),
        "has_salary": int((jobs_df["salary_range"] != "Not Specified").sum()),
    }
    return stats


@app.get("/api/system/info")
async def system_info():
    """Get detailed system information for debugging and monitoring."""
    global jobs_df

    if jobs_df is None:
        jobs_count = 0
        jobs_indexed = 0
    else:
        jobs_count = len(jobs_df)
        jobs_indexed = len(jobs_df) if is_index_ready() else 0

    return {
        "system_mode": "SMART_HYBRID (Live + CSV Support)",
        "total_jobs": jobs_count,
        "jobs_in_index": jobs_indexed,
        "index_ready": is_index_ready(),
        "llm_available": llm_available(),
        "resume_uploaded": current_resume is not None,
        "features": {
            "auto_indexing": "✅ Enabled",
            "rag_pipeline": (
                "✅ Available" if llm_available() else "⚠️  Requires GROQ_API_KEY"
            ),
            "scheduler": "📋 Available (see docs for setup with APScheduler)",
        },
        "data_persistence": "💾 Dataset from postings.csv",
    }


# ─── Run ──────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
