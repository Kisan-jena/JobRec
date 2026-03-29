"""
RAG Pipeline - Retrieval-Augmented Generation for refined recommendations.
"""

from backend.recommender import get_recommendations
from backend.llm_service import chat_about_jobs, is_available as llm_available


async def rag_recommend(
    resume_text: str,
    jobs_df,
    user_query: str = None,
    top_k: int = 10,
    location_pref: str = None,
    work_type_pref: str = None,
    min_salary: float = None,
) -> dict:
    """
    Full RAG pipeline:
    1. Retrieve top jobs via FAISS similarity search
    2. Build context from retrieved jobs
    3. Use LLM to refine and explain recommendations
    """
    # Step 1: Retrieve relevant jobs
    recommendations = get_recommendations(
        resume_text=resume_text,
        jobs_df=jobs_df,
        top_k=top_k,
        location_pref=location_pref,
        work_type_pref=work_type_pref,
        min_salary=min_salary,
    )

    # Step 2: Build context from retrieved jobs
    context = _build_context(recommendations)

    # Step 3: If user has a specific query, use LLM with RAG context
    llm_response = None
    if user_query and llm_available():
        try:
            llm_response = await chat_about_jobs(
                user_message=user_query,
                context=context,
            )
        except Exception as e:
            print(f"⚠️  RAG LLM call failed, returning None: {str(e)}")
            llm_response = None
    elif user_query and not llm_available():
        llm_response = (
            "LLM features require a GROQ_API_KEY. "
            "Please add it to your .env file for AI-powered insights."
        )

    return {
        "recommendations": recommendations,
        "context": context,
        "llm_response": llm_response,
        "total_retrieved": len(recommendations),
    }


def _build_context(recommendations: list[dict]) -> str:
    """Build a text context from retrieved job recommendations."""
    context_parts = []
    for i, job in enumerate(recommendations[:10], 1):
        context_parts.append(
            f"[Job {i}] {job['title']} at {job['company']} "
            f"(Match: {job.get('match_percentage', 0)}%) | "
            f"Location: {job['location']} | Type: {job['work_type']} | "
            f"Salary: {job.get('salary_range', 'N/A')}\n"
            f"Description: {job['description'][:300]}"
        )
    return "\n\n".join(context_parts)
