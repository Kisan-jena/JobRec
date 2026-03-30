"""
Resume Analyzer — BERT Similarity, Career Stage Detection, Skill Gap Analysis
Uses Sentence-BERT embeddings for semantic matching.
"""

import re
import numpy as np
from backend.embeddings import encode_text


# ─── Career Title Mappings ───────────────────────────────────────────────────

CAREER_LEVELS = {
    "intern": 1,
    "trainee": 1,
    "apprentice": 1,
    "junior": 2,
    "associate": 2,
    "entry": 2,
    "mid": 3,
    "intermediate": 3,
    "senior": 4,
    "lead": 5,
    "staff": 5,
    "principal": 6,
    "architect": 6,
    "manager": 5,
    "director": 7,
    "vp": 8,
    "vice president": 8,
    "head": 7,
    "cto": 9,
    "ceo": 9,
    "chief": 9,
    "founder": 9,
}


def compare_resume_to_jd(resume_text: str, job_description: str) -> dict:
    """
    Compare resume against a job description using BERT embeddings.
    Returns similarity score, matching aspects, and gaps.
    """
    # Overall semantic similarity
    resume_emb = encode_text(resume_text)
    jd_emb = encode_text(job_description)
    overall_similarity = float(np.dot(resume_emb, jd_emb))

    # Section-level comparison
    resume_sections = _extract_sections_text(resume_text)
    jd_sections = _extract_jd_requirements(job_description)

    section_scores = {}
    for section_name, section_text in resume_sections.items():
        if section_text and len(section_text.strip()) > 20:
            sec_emb = encode_text(section_text)
            score = float(np.dot(sec_emb, jd_emb))
            section_scores[section_name] = round(score * 100, 1)

    # Extract matching and missing keywords
    resume_lower = resume_text.lower()
    jd_words = set(re.findall(r'\b[a-z]{3,}\b', job_description.lower()))
    resume_words = set(re.findall(r'\b[a-z]{3,}\b', resume_lower))

    # Filter out stop words
    stop_words = {
        "the", "and", "for", "with", "that", "this", "from", "have", "will",
        "are", "was", "were", "been", "being", "has", "had", "may", "can",
        "should", "would", "could", "about", "into", "over", "such", "than",
        "other", "which", "their", "them", "they", "your", "you", "our",
        "all", "any", "each", "every", "both", "few", "more", "most",
        "some", "also", "well", "just", "not", "only",
    }
    jd_important = jd_words - stop_words
    matching_keywords = list(resume_words & jd_important)[:20]
    missing_keywords = list(jd_important - resume_words)[:15]

    return {
        "overall_similarity": round(overall_similarity * 100, 1),
        "section_scores": section_scores,
        "matching_keywords": sorted(matching_keywords),
        "missing_keywords": sorted(missing_keywords),
        "match_level": _get_match_level(overall_similarity * 100),
    }


def detect_career_stage(parsed_resume: dict) -> dict:
    """
    Detect career stage using rule-based analysis of titles and experience.
    Mimics HMM career progression modeling.
    """
    raw_text = parsed_resume.get("raw_text", "").lower()
    experience = parsed_resume.get("experience", [])

    # Find career-level indicators in text
    detected_levels = []
    for title_keyword, level in CAREER_LEVELS.items():
        if title_keyword in raw_text:
            detected_levels.append((title_keyword, level))

    # Years of experience estimation
    year_matches = re.findall(r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)', raw_text)
    years_experience = max([int(y) for y in year_matches], default=0)

    # Date range analysis
    date_ranges = re.findall(r'(20\d{2})\s*[-–]\s*(20\d{2}|present|current)', raw_text, re.IGNORECASE)
    if date_ranges and not years_experience:
        try:
            start_years = [int(d[0]) for d in date_ranges]
            years_experience = 2026 - min(start_years)
        except (ValueError, IndexError):
            pass

    # Determine stage
    if detected_levels:
        max_level = max(detected_levels, key=lambda x: x[1])
        stage_num = max_level[1]
    elif years_experience > 0:
        if years_experience <= 1:
            stage_num = 1
        elif years_experience <= 3:
            stage_num = 2
        elif years_experience <= 6:
            stage_num = 3
        elif years_experience <= 10:
            stage_num = 4
        else:
            stage_num = 5
    else:
        stage_num = 2  # Default to entry-level

    stage_labels = {
        1: "Entry / Intern",
        2: "Junior",
        3: "Mid-Level",
        4: "Senior",
        5: "Lead / Staff",
        6: "Principal / Architect",
        7: "Director / Head",
        8: "VP Level",
        9: "C-Suite / Executive",
    }

    # Career progression path
    progression = []
    sorted_levels = sorted(set(detected_levels), key=lambda x: x[1])
    for title, lvl in sorted_levels:
        progression.append({"title": title.title(), "level": lvl, "stage": stage_labels.get(lvl, "Unknown")})

    return {
        "current_stage": stage_labels.get(stage_num, "Unknown"),
        "stage_number": stage_num,
        "years_experience": years_experience,
        "detected_titles": [(t.title(), l) for t, l in detected_levels],
        "career_progression": progression,
        "next_stage": stage_labels.get(min(stage_num + 1, 9), "Executive"),
    }


def analyze_skill_gaps(parsed_resume: dict, target_role: str) -> dict:
    """
    Analyze skill gaps between resume and target role using BERT similarity.
    """
    skills = parsed_resume.get("skills", [])
    if not skills:
        return {
            "gap_score": 0,
            "matching_skills": [],
            "gap_areas": ["No skills detected in resume"],
        }

    # Encode target role and each skill
    role_emb = encode_text(target_role)
    skill_scores = []
    for skill in skills:
        skill_emb = encode_text(skill)
        sim = float(np.dot(role_emb, skill_emb))
        skill_scores.append({"skill": skill, "relevance": round(sim * 100, 1)})

    # Sort by relevance
    skill_scores.sort(key=lambda x: x["relevance"], reverse=True)

    # Categorize
    strong_match = [s for s in skill_scores if s["relevance"] >= 40]
    moderate_match = [s for s in skill_scores if 25 <= s["relevance"] < 40]
    weak_match = [s for s in skill_scores if s["relevance"] < 25]

    gap_score = len(strong_match) / max(len(skills), 1) * 100

    return {
        "gap_score": round(gap_score, 1),
        "strong_match": strong_match[:10],
        "moderate_match": moderate_match[:10],
        "weak_match": weak_match[:5],
        "total_skills": len(skills),
        "recommendation": _get_gap_recommendation(gap_score),
    }


def _extract_sections_text(text: str) -> dict:
    """Extract text under common resume sections."""
    sections = {}
    lines = text.split("\n")
    current_section = "header"
    current_text = []

    for line in lines:
        stripped = line.strip()
        if re.match(r'^(summary|objective|profile|about)', stripped, re.IGNORECASE):
            if current_text:
                sections[current_section] = " ".join(current_text)
            current_section = "summary"
            current_text = []
        elif re.match(r'^(work\s+)?experience|employment|professional', stripped, re.IGNORECASE):
            if current_text:
                sections[current_section] = " ".join(current_text)
            current_section = "experience"
            current_text = []
        elif re.match(r'^education|academic', stripped, re.IGNORECASE):
            if current_text:
                sections[current_section] = " ".join(current_text)
            current_section = "education"
            current_text = []
        elif re.match(r'^skills|technical|competencies', stripped, re.IGNORECASE):
            if current_text:
                sections[current_section] = " ".join(current_text)
            current_section = "skills"
            current_text = []
        elif stripped:
            current_text.append(stripped)

    if current_text:
        sections[current_section] = " ".join(current_text)

    return sections


def _extract_jd_requirements(jd_text: str) -> dict:
    """Extract requirement sections from a job description."""
    return {"full": jd_text}


def _get_match_level(score: float) -> str:
    if score >= 75:
        return "Excellent Match"
    elif score >= 55:
        return "Strong Match"
    elif score >= 40:
        return "Moderate Match"
    elif score >= 25:
        return "Partial Match"
    else:
        return "Low Match"


def _get_gap_recommendation(gap_score: float) -> str:
    if gap_score >= 70:
        return "Your skills align well with this role. Focus on highlighting relevant projects."
    elif gap_score >= 40:
        return "Moderate alignment. Consider upskilling in the missing areas or highlighting transferable skills."
    else:
        return "Significant skill gaps detected. Consider taking targeted courses or certifications."
