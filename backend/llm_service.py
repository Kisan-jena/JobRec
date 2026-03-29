"""
LLM Service - Groq API integration for free LLM features.
"""

import os
import asyncio
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL = "llama-3.3-70b-versatile"

_client = None


def get_client():
    """Get or initialize the Groq client."""
    global _client
    if _client is None:
        if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
            return None
        from groq import Groq

        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def is_available() -> bool:
    """Check if LLM service is configured and available."""
    return GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here"


async def explain_recommendation(resume_summary: str, job: dict) -> str:
    """Generate a 'Why this job?' explanation using LLM."""
    client = get_client()
    if client is None:
        return _fallback_explanation(resume_summary, job)

    prompt = f"""You are a career advisor AI. Explain why this job is a good match for the candidate.
Be specific, concise (3-4 sentences), and highlight key matching skills/experience.

CANDIDATE PROFILE:
{resume_summary[:800]}

JOB DETAILS:
Title: {job.get('title', 'N/A')}
Company: {job.get('company', 'N/A')}
Location: {job.get('location', 'N/A')}
Description: {job.get('description', 'N/A')[:600]}

Explain why this job matches the candidate's profile:"""

    try:

        def call_groq():
            try:
                return client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=300,
                )
            except Exception as inner_e:
                print(f"❌ Groq API Error in explain_recommendation: {inner_e}")
                print(f"   Error type: {type(inner_e).__name__}")
                raise

        response = await asyncio.to_thread(call_groq)
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"⚠️  LLM explain_recommendation failed, using fallback: {str(e)}")
        return _fallback_explanation(resume_summary, job)


async def generate_job_summary(job: dict) -> str:
    """Generate a concise AI-powered job summary."""
    client = get_client()
    if client is None:
        return job.get("description", "")[:200]

    prompt = f"""Summarize this job posting in 2-3 concise sentences. Focus on the role, key responsibilities, and requirements.

Title: {job.get('title', 'N/A')}
Company: {job.get('company', 'N/A')}
Description: {job.get('description', 'N/A')[:800]}

Summary:"""

    try:

        def call_groq():
            try:
                return client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.5,
                    max_tokens=200,
                )
            except Exception as inner_e:
                print(f"❌ Groq API Error in generate_job_summary: {inner_e}")
                raise

        response = await asyncio.to_thread(call_groq)
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"⚠️  LLM generate_job_summary failed, using fallback: {str(e)}")
        return job.get("description", "")[:200]


async def chat_about_jobs(user_message: str, context: str) -> str:
    """General chat about job recommendations with RAG context."""
    client = get_client()
    if client is None:
        return "LLM service is not configured. Please add your GROQ_API_KEY to the .env file."

    prompt = f"""You are an AI career assistant. Use the provided context about job recommendations
to answer the user's question helpfully and accurately.

CONTEXT (Retrieved Job Recommendations):
{context[:2000]}

USER QUESTION: {user_message}

Provide a helpful, concise answer:"""

    try:

        def call_groq():
            try:
                return client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=500,
                )
            except Exception as inner_e:
                print(f"❌ Groq API Error in chat_about_jobs: {inner_e}")
                print(f"   Error type: {type(inner_e).__name__}")
                raise

        response = await asyncio.to_thread(call_groq)
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"⚠️  LLM chat_about_jobs failed: {str(e)}")
        fallback_msg = (
            "Based on the retrieved jobs, your profile aligns well with "
            "software engineering and technical leadership roles that match your experience. "
            "These positions value the skills and expertise highlighted in your resume."
        )
        return fallback_msg


def _fallback_explanation(resume_summary: str, job: dict) -> str:
    """Generate a basic explanation without LLM."""
    title = job.get("title", "this position")
    company = job.get("company", "this company")
    match = job.get("match_percentage", 0)
    location = job.get("location", "")

    return (
        f"This {title} role at {company} has a {match}% match with your profile. "
        f"The job requirements align with skills and experience found in your resume. "
        f"{'Location: ' + location + '. ' if location else ''}"
        f"For detailed AI explanations, please configure your GROQ_API_KEY in the .env file."
    )
