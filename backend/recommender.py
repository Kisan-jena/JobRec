"""
Recommender - Core recommendation engine combining similarity search with ranking.
"""
import numpy as np
from backend.embeddings import encode_text
from backend.vector_store import search as faiss_search
from backend.preprocessor import preprocess_for_embedding


def get_recommendations(
    resume_text: str,
    jobs_df,
    top_k: int = 20,
    location_pref: str = None,
    work_type_pref: str = None,
    min_salary: float = None,
) -> list[dict]:
    """
    Get job recommendations for a resume.

    1. Generate resume embedding
    2. Search FAISS for similar jobs
    3. Apply preference-based re-ranking
    4. Return ranked results
    """
    # Preprocess and encode resume
    processed_resume = preprocess_for_embedding(resume_text)
    resume_embedding = encode_text(processed_resume)

    # FAISS similarity search — get more candidates for re-ranking
    candidates_k = min(top_k * 3, 100)
    scores, indices = faiss_search(resume_embedding, top_k=candidates_k)

    # Build recommendations with metadata
    recommendations = []
    for score, idx in zip(scores, indices):
        if idx < 0 or idx >= len(jobs_df):
            continue

        job = jobs_df.iloc[int(idx)]
        job_dict = {
            "job_id": str(job.get("job_id", idx)),
            "title": str(job.get("title", "Unknown")),
            "company": str(job.get("company", "Unknown")),
            "description": str(job.get("description", ""))[:500],
            "location": str(job.get("location", "Not Specified")),
            "work_type": str(job.get("work_type", "Not Specified")),
            "salary_range": str(job.get("salary_range", "Not Specified")),
            "remote_allowed": bool(job.get("remote_allowed", False)) if not _is_nan(job.get("remote_allowed")) else False,
            "application_url": str(job.get("application_url", "")) if not _is_nan(job.get("application_url")) else "",
            "similarity_score": float(score),
            "preference_score": 0.0,
            "final_score": float(score),
            "index": int(idx),
        }

        # Calculate preference bonus
        pref_score = _calculate_preference_score(
            job_dict, location_pref, work_type_pref, min_salary
        )
        job_dict["preference_score"] = pref_score
        job_dict["final_score"] = 0.7 * float(score) + 0.3 * pref_score
        job_dict["match_percentage"] = round(job_dict["final_score"] * 100, 1)

        recommendations.append(job_dict)

    # Sort by final score and return top_k
    recommendations.sort(key=lambda x: x["final_score"], reverse=True)
    return recommendations[:top_k]


def _calculate_preference_score(
    job: dict,
    location_pref: str = None,
    work_type_pref: str = None,
    min_salary: float = None,
) -> float:
    """Calculate a preference-based bonus score (0-1)."""
    score = 0.0
    factors = 0

    # Location match
    if location_pref:
        factors += 1
        job_location = job.get("location", "").lower()
        if location_pref.lower() in job_location:
            score += 1.0
        elif job.get("remote_allowed"):
            score += 0.7  # Remote is a partial match

    # Work type match
    if work_type_pref:
        factors += 1
        if work_type_pref.lower() in job.get("work_type", "").lower():
            score += 1.0

    # Salary match
    if min_salary is not None:
        factors += 1
        salary_str = job.get("salary_range", "")
        try:
            # Try to extract max salary from range
            import re
            numbers = re.findall(r"[\d,]+", salary_str.replace(",", ""))
            if numbers:
                max_sal = max(int(n) for n in numbers)
                if max_sal >= min_salary:
                    score += 1.0
                elif max_sal >= min_salary * 0.8:
                    score += 0.5
        except (ValueError, AttributeError):
            pass

    return score / max(factors, 1)


def _is_nan(value) -> bool:
    """Check if a value is NaN."""
    try:
        return value is None or (isinstance(value, float) and np.isnan(value))
    except (TypeError, ValueError):
        return False
