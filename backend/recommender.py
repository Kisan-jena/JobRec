"""
Recommender - Core recommendation engine combining similarity search with ranking.
"""

import re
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
    Get job recommendations using STRICT industry-standard criteria.

    1. Parse resume and extract career level, skills
    2. Search FAISS for similar jobs
    3. Calculate skill gap between resume and job
    4. Apply career level matching
    5. Apply preference-based re-ranking
    6. Return ranked results
    """
    from backend.resume_parser import parse_resume
    from backend.resume_analyzer import detect_career_stage, analyze_skill_gaps

    # Parse resume to get structured info
    resume_dict = parse_resume(
        resume_text.encode() if isinstance(resume_text, str) else resume_text
    )
    resume_skills = set(s.lower() for s in resume_dict.get("skills", []))

    # Detect career stage
    career_info = detect_career_stage(resume_dict)
    resume_career_level = career_info.get("stage_number", 2)

    # Preprocess and encode resume
    processed_resume = preprocess_for_embedding(resume_text)
    resume_embedding = encode_text(processed_resume)

    # FAISS similarity search — get more candidates for re-ranking
    candidates_k = min(top_k * 5, 200)
    scores, indices = faiss_search(resume_embedding, top_k=candidates_k)

    # Build recommendations with STRICT scoring
    recommendations = []
    for score, idx in zip(scores, indices):
        if idx < 0 or idx >= len(jobs_df):
            continue

        job = jobs_df.iloc[int(idx)]
        job_description = str(job.get("description", ""))

        # Extract job skills from description
        job_skills = _extract_job_skills(job_description)

        # Calculate skill gap (how many required skills candidate has)
        skill_gap_score = _calculate_skill_gap(resume_skills, job_skills)

        # Estimate job career level from title
        job_title = str(job.get("title", ""))
        job_career_level = _estimate_career_level(job_title)

        # Career level compatibility (stricter)
        career_match = _calculate_career_match(resume_career_level, job_career_level)

        job_dict = {
            "job_id": str(job.get("job_id", idx)),
            "title": job_title,
            "company": str(job.get("company", "Unknown")),
            "description": job_description[:500],
            "location": str(job.get("location", "Not Specified")),
            "work_type": str(job.get("work_type", "Not Specified")),
            "salary_range": str(job.get("salary_range", "Not Specified")),
            "remote_allowed": (
                bool(job.get("remote_allowed", False))
                if not _is_nan(job.get("remote_allowed"))
                else False
            ),
            "application_url": (
                str(job.get("application_url", ""))
                if not _is_nan(job.get("application_url"))
                else ""
            ),
            # Detailed scores
            "semantic_similarity": float(score),
            "skill_gap_score": skill_gap_score,
            "career_match_score": career_match,
            "preference_score": 0.0,
            "final_score": 0.0,
            "match_percentage": 0.0,
            # Details
            "missing_skills": list(set(job_skills) - resume_skills)[:5],
            "matched_skills": list(resume_skills & set(skill for skill in job_skills))[
                :5
            ],
            "index": int(idx),
        }

        # Calculate preference bonus (location, work type, salary)
        pref_score = _calculate_preference_score(
            job_dict, location_pref, work_type_pref, min_salary
        )
        job_dict["preference_score"] = pref_score

        # STRICTER final score: Heavier weight on skill match
        # Formula: 40% semantic + 35% skills + 15% career + 10% preferences
        job_dict["final_score"] = (
            0.40 * float(score)
            + 0.35 * (skill_gap_score / 100.0)
            + 0.15 * (career_match / 100.0)
            + 0.10 * pref_score
        )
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


def _extract_job_skills(job_description: str) -> set:
    """
    Extract required skills from job description.
    Uses keyword matching against common tech stacks and soft skills.
    """
    description_lower = job_description.lower()

    # Define comprehensive skill lists
    technical_skills = {
        # Languages
        "python",
        "javascript",
        "java",
        "c++",
        "c#",
        "go",
        "rust",
        "kotlin",
        "scala",
        "typescript",
        "php",
        "ruby",
        "swift",
        "r",
        "matlab",
        "perl",
        "bash",
        # Web frameworks
        "react",
        "angular",
        "vue",
        "django",
        "flask",
        "fastapi",
        "spring",
        "asp.net",
        "rails",
        "node.js",
        "express",
        "next.js",
        "nuxt",
        # Databases
        "sql",
        "postgresql",
        "mysql",
        "mongodb",
        "redis",
        "elasticsearch",
        "cassandra",
        "dynamodb",
        "firebase",
        "oracle",
        "couchdb",
        # Cloud & DevOps
        "aws",
        "azure",
        "gcp",
        "docker",
        "kubernetes",
        "jenkins",
        "gitlab",
        "github",
        "terraform",
        "ansible",
        "cloudformation",
        "ci/cd",
        "cloud",
        # Data & ML
        "tensorflow",
        "pytorch",
        "scikit-learn",
        "pandas",
        "numpy",
        "spark",
        "hadoop",
        "machine learning",
        "data science",
        "deep learning",
        "nlp",
        "computer vision",
        "apache",
        "kafka",
        "airflow",
        "dbt",
        # Tools & Services
        "git",
        "jira",
        "confluence",
        "slack",
        "rest api",
        "graphql",
        "soap",
        "json",
        "xml",
        "microservices",
        "api",
        "design patterns",
    }

    soft_skills = {
        "communication",
        "leadership",
        "teamwork",
        "collaboration",
        "problem-solving",
        "analytical",
        "detail-oriented",
        "project management",
        "agile",
        "scrum",
        "mentoring",
        "critical thinking",
        "time management",
        "multitasking",
    }

    found_skills = set()

    # Check technical skills
    for skill in technical_skills:
        # Exact word match to avoid false positives
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, description_lower):
            found_skills.add(skill.title())

    # Check soft skills
    for skill in soft_skills:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, description_lower):
            found_skills.add(skill.title())

    return found_skills


def _calculate_skill_gap(resume_skills: set, job_skills: set) -> float:
    """
    Calculate skill gap score (0-100).
    100 = perfect match, 0 = no overlap.
    """
    if not job_skills:
        return 80.0  # Default if no job skills identified

    matched = resume_skills & job_skills
    coverage = len(matched) / len(job_skills)

    # Convert to 0-100 scale with penalty for missing skills
    if coverage >= 0.8:
        score = 95
    elif coverage >= 0.6:
        score = 80
    elif coverage >= 0.4:
        score = 60
    elif coverage >= 0.2:
        score = 40
    else:
        score = 20

    return score


def _estimate_career_level(job_title: str) -> int:
    """
    Estimate career level from job title (1-9 scale).
    1=Intern, 2=Junior, 3=Mid, 4=Senior, 5=Lead, 6=Staff, 7=Manager, 8=Director, 9=Executive
    """
    title_lower = job_title.lower()

    # C-level & Executive
    if any(
        word in title_lower for word in ["ceo", "cto", "cfo", "founder", "president"]
    ):
        return 9

    # Director & VP
    if any(
        word in title_lower for word in ["director", "vp", "vice president", "head of"]
    ):
        return 8

    # Manager & Principal
    if any(
        word in title_lower for word in ["manager", "lead", "principal", "architect"]
    ):
        return 7

    # Senior
    if "senior" in title_lower:
        return 4

    # Mid-level
    if any(word in title_lower for word in ["mid", "intermediate", "mid-level"]):
        return 3

    # Junior & Associate
    if any(word in title_lower for word in ["junior", "associate", "entry"]):
        return 2

    # Intern
    if any(word in title_lower for word in ["intern", "trainee", "apprentice"]):
        return 1

    # Default to mid-level
    return 3


def _calculate_career_match(resume_level: int, job_level: int) -> float:
    """
    Calculate career level match score (0-100).
    Resume level should be within 1 level of job (stricter).
    """
    level_diff = abs(resume_level - job_level)

    if level_diff == 0:
        return 100.0
    elif level_diff == 1:
        return 70.0
    elif level_diff == 2:
        return 40.0
    else:
        return 10.0
