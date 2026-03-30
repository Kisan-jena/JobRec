"""
Resume Scorer — Ensemble Scoring System
Combines Skill Match, Grammar, Keyword, and Structure scores
into a weighted ATS-compatible score.
"""

import re
import numpy as np
from sklearn.mixture import GaussianMixture
from backend.embeddings import encode_text, get_model


# ─── ATS Keywords by Role Category ───────────────────────────────────────────

ATS_KEYWORDS = {
    "general": [
        "leadership",
        "teamwork",
        "communication",
        "problem-solving",
        "analytical",
        "project management",
        "strategic",
        "collaboration",
        "innovation",
        "results-driven",
        "detail-oriented",
        "self-motivated",
        "deadline",
        "stakeholder",
        "cross-functional",
    ],
    "tech": [
        "python",
        "java",
        "javascript",
        "react",
        "aws",
        "docker",
        "kubernetes",
        "machine learning",
        "deep learning",
        "sql",
        "api",
        "microservices",
        "ci/cd",
        "agile",
        "scrum",
        "full-stack",
        "backend",
        "frontend",
        "devops",
        "cloud",
        "data",
        "algorithm",
        "scalable",
        "performance",
    ],
    "data": [
        "data analysis",
        "data science",
        "machine learning",
        "statistics",
        "visualization",
        "tableau",
        "power bi",
        "sql",
        "python",
        "pandas",
        "numpy",
        "tensorflow",
        "pytorch",
        "model",
        "prediction",
        "pipeline",
        "etl",
        "data engineering",
        "feature engineering",
        "a/b testing",
    ],
}

# ─── Section Headers Expected ────────────────────────────────────────────────

EXPECTED_SECTIONS = [
    r"(professional\s+)?summary|objective|profile|about",
    r"(work\s+)?experience|employment|professional\s+experience",
    r"education|academic",
    r"skills|technical\s+skills|core\s+competencies",
]

BONUS_SECTIONS = [
    r"certifications?|licenses?",
    r"projects?",
    r"awards?|achievements?|honors?",
    r"publications?",
]


def score_resume(parsed_resume: dict, target_role: str = None) -> dict:
    """
    Score a parsed resume using an ensemble of industry-standard ATS criteria.

    Stricter scoring aligned with professional ATS systems.
    Returns:
        dict with individual scores and weighted ATS score.
    """
    raw_text = parsed_resume.get("raw_text", "")
    skills = parsed_resume.get("skills", [])
    experience = parsed_resume.get("experience", [])
    education = parsed_resume.get("education", [])
    summary = parsed_resume.get("summary", "")

    # Sub-scores with stricter criteria
    skill_score = _score_skills(raw_text, skills, target_role)
    grammar_score = _score_grammar(raw_text)
    keyword_score = _score_keywords(raw_text, target_role)
    structure_score = _score_structure(raw_text, skills, experience, education, summary)
    formatting_score = _score_formatting(raw_text, parsed_resume)
    quantification_score = _score_quantification(raw_text, experience)

    # Industry-standard weighted ensemble (stricter)
    weights = {
        "skill": 0.25,
        "grammar": 0.15,
        "keyword": 0.20,
        "structure": 0.20,
        "formatting": 0.10,
        "quantification": 0.10,
    }

    ats_score = round(
        weights["skill"] * skill_score["score"]
        + weights["grammar"] * grammar_score["score"]
        + weights["keyword"] * keyword_score["score"]
        + weights["structure"] * structure_score["score"]
        + weights["formatting"] * formatting_score["score"]
        + weights["quantification"] * quantification_score["score"],
        1,
    )

    # 🚨 FINAL TARGET ROLE OVERRIDE 🚨
    # If the user provides a target role and it's completely irrelevant to the core skills
    # we simulate an immediate ATS rejection (or massive penalty).
    if target_role and "Relevance similarity" in skill_score["details"]:
        sim_str = re.search(r"Relevance similarity: ([0-9\.]+)", skill_score["details"])
        if sim_str:
            sim_val = float(sim_str.group(1))
            if sim_val < 0.35:
                # Terrible match - hard cap at 35
                ats_score = min(ats_score * 0.4, 35.0)
            elif sim_val < 0.45:
                # Poor match - hard cap at 50
                ats_score = min(ats_score * 0.7, 50.0)

    # Industry-standard quality labels (STRICTER thresholds)
    if ats_score >= 85:
        quality_label = "Excellent"
    elif ats_score >= 70:
        quality_label = "Good"
    elif ats_score >= 55:
        quality_label = "Average"
    elif ats_score >= 40:
        quality_label = "Below Average"
    else:
        quality_label = "Poor"

    return {
        "ats_score": ats_score,
        "quality_label": quality_label,
        "skill_score": skill_score,
        "grammar_score": grammar_score,
        "keyword_score": keyword_score,
        "structure_score": structure_score,
        "formatting_score": formatting_score,
        "quantification_score": quantification_score,
        "weights": weights,
    }


def _score_skills(raw_text: str, skills: list, target_role: str = None) -> dict:
    """
    Score skills with ULTRA-STRICT criteria aligned to industry standards.
    Validates skill relevance based heavily on the target role.
    """
    total_found = len(skills)
    feedback = []

    # STRICT base score from count - Lowered significantly
    # Industry standard ATS usually checks density of relevant skills, not just raw volume
    if total_found >= 18:
        base = 65
    elif total_found >= 12:
        base = 50
    elif total_found >= 8:
        base = 35
    elif total_found >= 5:
        base = 25
    else:
        base = 15
        feedback.append(
            "❌ Critical: Less than 5 skills detected. Industry standard requires 12-20 relevant skills."
        )

    # Soft skills (must have at least 1)
    text_lower = raw_text.lower()
    soft_skills = [
        "leadership",
        "communication",
        "teamwork",
        "collaboration",
        "problem-solving",
        "mentoring",
    ]
    has_soft = sum(1 for skill in soft_skills if skill in text_lower)

    variety_score = 0
    if has_soft >= 1:
        variety_score += 5
    else:
        feedback.append(
            "⚠️  No soft skills detected. Add leadership, communication, or teamwork."
        )

    # Semantic relevance scaling if target role is provided (VERY STRICT)
    similarity = 0.0
    if target_role and total_found > 0:
        try:
            role_emb = encode_text(target_role)
            skills_text = ", ".join(skills)
            skills_emb = encode_text(skills_text)
            similarity = float(np.dot(role_emb, skills_emb))

            # Massive penalties for role mismatch
            if similarity < 0.35:
                base = base * 0.2  # Slash score by 80%
                feedback.append(
                    f"❌ CRITICAL MISMATCH: Skills are largely irrelevant to target role '{target_role}'. ATS will auto-reject."
                )
            elif similarity < 0.45:
                base = base * 0.5  # Slash score by 50%
                feedback.append(
                    f"⚠️  Major Mismatch: Many skills do not align with target role '{target_role}'."
                )
            elif similarity > 0.6:
                base = base * 1.2  # Bonus multiplier
                feedback.append(f"✅ High skill relevance to '{target_role}'.")
            else:
                feedback.append(f"ℹ️ Moderate skill relevance to '{target_role}'.")
        except Exception:
            pass
    else:
        # If no target role, scale down the max score (cap at ~80)
        feedback.append(
            "⚠️  No target role specified. Score artificially capped to simulate average general relevance."
        )
        base = base * 0.8  # Penalty for not defining a role

    final_score = base + variety_score

    return {
        "score": round(max(0, min(final_score, 100)), 1),
        "details": f"{total_found} skills found. Relevance similarity: {similarity:.2f}",
        "feedback": feedback,
    }


def _score_grammar(raw_text: str) -> dict:
    """
    Score grammar quality using STRICTER industry-standard checks.
    Penalizes ATS-incompatible formatting heavily.
    """
    score = 70  # Start more conservative (was 85)
    feedback = []
    lines = [l.strip() for l in raw_text.split("\n") if l.strip()]

    # Check 1: Sentence length issues (STRICTER)
    very_long = [l for l in lines if len(l) > 150]  # Reduced from 200
    if len(very_long) > 2:
        score -= 15  # Increased penalty
        feedback.append(
            "❌ Multiple lines exceed 150 chars. Break into shorter, punchier bullets."
        )

    # Check 2: First-person pronouns (STRICTER)
    first_person_count = len(re.findall(r"\bI\b|\bMe\b|\bMy\b", raw_text))
    if first_person_count > 3:
        score -= 15
        feedback.append(
            "❌ Excessive first-person pronouns ('I', 'Me', 'My'). Use action verbs instead."
        )
    elif first_person_count > 0:
        score -= 8
        feedback.append(
            "⚠️  Reduce first-person references. Use action verbs for professional tone."
        )

    # Check 3: Action verbs at start of bullets (STRICTER)
    action_verbs = [
        "led",
        "developed",
        "managed",
        "designed",
        "implemented",
        "created",
        "built",
        "achieved",
        "improved",
        "reduced",
        "increased",
        "delivered",
        "established",
        "launched",
        "coordinated",
        "analyzed",
        "optimized",
        "spearheaded",
        "orchestrated",
        "mentored",
        "drove",
        "executed",
        "transformed",
        "scaled",
        "streamlined",
        "accelerated",
        "enhanced",
    ]
    bullet_lines = [
        l
        for l in lines
        if l.startswith(("•", "-", "–", "→", "*"))
        or (len(l) < 150 and not l.endswith(":"))
    ]
    action_starts = 0
    for bl in bullet_lines:
        clean = re.sub(r"^[•\-–→*]\s*", "", bl).lower()
        if any(clean.startswith(v) for v in action_verbs):
            action_starts += 1

    if bullet_lines:
        action_ratio = action_starts / max(len(bullet_lines), 1)
        if action_ratio < 0.3:  # Increased from 0.2
            score -= 12
            feedback.append(
                f"❌ Only {int(action_ratio*100)}% of bullets start with action verbs. Target 70%+"
            )

    # Check 4: Quantified achievements (STRICTER)
    numbers = re.findall(r"\b\d+[%+$KMB]*\b", raw_text)
    impact_words = re.findall(
        r"\b(increased|decreased|reduced|improved|saved|generated|earned|delivered)\b",
        raw_text,
        re.I,
    )

    if len(numbers) < 3 or len(impact_words) < 2:
        score -= 10
        feedback.append(
            "❌ Limited quantified achievements. Add metrics like '25% increase', 'managed $5M budget'."
        )

    # Check 5: Spelling-like issues (repeated characters)
    repeated = re.findall(r"(.)\1{3,}", raw_text)
    if repeated:
        score -= 5
        feedback.append("⚠️  Potential typos detected — check for repeated characters.")

    if not feedback:
        feedback.append(
            "✅ Grammar quality is strong. Well-written and professional content."
        )

    return {
        "score": round(max(score, 10), 1),
        "details": f"Analyzed {len(lines)} lines",
        "feedback": feedback,
    }


def _score_keywords(raw_text: str, target_role: str = None) -> dict:
    """Score ATS keyword coverage, heavily influenced by target role relevance."""
    text_lower = raw_text.lower()
    feedback = []

    # Determine category
    category = "general"
    if target_role:
        role_lower = target_role.lower()
        if any(k in role_lower for k in ["data", "analyst", "scientist", "ml", "ai"]):
            category = "data"
        elif any(
            k in role_lower
            for k in [
                "engineer",
                "developer",
                "software",
                "devops",
                "full",
                "frontend",
                "backend",
            ]
        ):
            category = "tech"
        elif any(
            k in role_lower for k in ["accountant", "finance", "auditor", "cfo", "bank"]
        ):
            category = "finance"  # Even if strictly not in ATS keywords, we fallback

    # Check primary keyword list
    keywords = ATS_KEYWORDS.get(category, ATS_KEYWORDS["general"])
    if category == "finance":
        keywords = [
            "accounting",
            "finance",
            "gaap",
            "reconciliation",
            "audit",
            "tax",
            "budget",
            "ledger",
            "payroll",
            "cpa",
            "financial reporting",
            "excel",
            "forecast",
            "balance sheet",
        ]

    general_keywords = ATS_KEYWORDS["general"]
    all_keywords = list(set(keywords + general_keywords))

    found = []
    missing = []
    for kw in all_keywords:
        if kw.lower() in text_lower:
            found.append(kw)
        else:
            missing.append(kw)

    coverage = len(found) / max(len(all_keywords), 1)
    base_score = coverage * 100

    # HEAVY penalization if target role is provided but semantic match is extremely poor
    similarity = 0.0
    if target_role:
        try:
            role_emb = encode_text(target_role)
            text_emb = encode_text(raw_text[:2000])  # Sample portion of resume
            similarity = float(np.dot(role_emb, text_emb))

            if similarity < 0.35:
                base_score = (
                    base_score * 0.1
                )  # Nuke the keyword score for completely unrelated roles
                feedback.append(
                    f"❌ CRITICAL MISMATCH: Keywords are entirely irrelevant to '{target_role}'."
                )
            elif similarity < 0.45:
                base_score = base_score * 0.4
                feedback.append(f"⚠️  Poor alignment with '{target_role}' keywords.")
        except Exception:
            pass

    score = round(base_score, 1)

    if coverage < 0.3:
        feedback.append(
            f"Low ATS keyword coverage ({len(found)}/{len(all_keywords)}). Add more industry-standard keywords."
        )
    elif coverage < 0.6:
        feedback.append(
            f"Moderate keyword coverage. Consider adding: {', '.join(missing[:5])}."
        )
    else:
        feedback.append(
            f"Strong keyword coverage — {len(found)} relevant keywords found."
        )

    # Top missing suggestions
    top_missing = missing[:8]

    return {
        "score": round(min(score, 100), 1),
        "details": f"{len(found)}/{len(all_keywords)} keywords matched. Relevance: {similarity:.2f}",
        "feedback": feedback,
        "found_keywords": found,
        "missing_keywords": top_missing,
        "category": category,
    }


def _score_structure(
    raw_text: str, skills: list, experience: list, education: list, summary: str
) -> dict:
    """Score resume structure and completeness."""
    score = 0
    feedback = []
    text_lower = raw_text.lower()

    # Check required sections
    sections_found = 0
    for pattern in EXPECTED_SECTIONS:
        if re.search(pattern, text_lower):
            sections_found += 1

    section_score = (sections_found / len(EXPECTED_SECTIONS)) * 40
    score += section_score

    if sections_found < len(EXPECTED_SECTIONS):
        missing = len(EXPECTED_SECTIONS) - sections_found
        feedback.append(
            f"Missing {missing} core section(s). Ensure you have: Summary, Experience, Education, Skills."
        )

    # Bonus sections
    bonus_found = 0
    for pattern in BONUS_SECTIONS:
        if re.search(pattern, text_lower):
            bonus_found += 1
    score += bonus_found * 5  # Up to 20 bonus

    # Content completeness
    if len(skills) >= 5:
        score += 10
    elif len(skills) >= 2:
        score += 5
    else:
        feedback.append("Skills section is thin. Add at least 5-8 relevant skills.")

    if len(experience) >= 2:
        score += 15
    elif len(experience) >= 1:
        score += 8
    else:
        feedback.append("Experience section needs more entries.")

    if len(education) >= 1:
        score += 10
    else:
        feedback.append("Add an Education section with your degree details.")

    if summary and len(summary) > 50:
        score += 10
    else:
        feedback.append(
            "Add a professional summary (3-4 sentences) at the top of your resume."
        )

    # Length check
    word_count = len(raw_text.split())
    if word_count < 150:
        score -= 10
        feedback.append(
            "Resume is very short. Aim for 300-700 words for a strong single-page resume."
        )
    elif word_count > 1500:
        score -= 5
        feedback.append("Resume may be too long. Consider trimming to 1-2 pages.")

    if not feedback:
        feedback.append(
            "Excellent structure — all key sections present and well-organized."
        )

    return {
        "score": round(min(max(score, 10), 100), 1),
        "details": f"{sections_found}/{len(EXPECTED_SECTIONS)} core sections",
        "feedback": feedback,
    }


def _score_formatting(raw_text: str, parsed_resume: dict) -> dict:
    """
    Score resume formatting and ATS compatibility.
    Checks for proper structure, consistency, and parsing issues.
    """
    score = 80
    feedback = []

    # Check 1: Date format consistency
    date_patterns = [
        r"\d{1,2}/\d{1,2}/\d{4}",  # MM/DD/YYYY
        r"\d{1,2}-\d{1,2}-\d{4}",  # MM-DD-YYYY
        r"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec",  # Month names
    ]

    date_matches = []
    for pattern in date_patterns:
        date_matches.extend(re.findall(pattern, raw_text))

    if len(date_matches) < 2:
        feedback.append(
            "⚠️  Unclear date formatting. Use consistent format (MM/YYYY or Month YYYY)."
        )
        score -= 10

    # Check 2: Consistent bullet formatting
    bullets = re.findall(r"^[•\-–→*]", raw_text, re.MULTILINE)
    dash_count = len(re.findall(r"^\-", raw_text, re.MULTILINE))
    bullet_count = len(re.findall(r"^•", raw_text, re.MULTILINE))

    if bullets and (dash_count > 0 and bullet_count > 0):
        score -= 8
        feedback.append(
            "❌ Mixed bullet styles (• and -). Use one consistent style throughout."
        )

    # Check 3: Contact info presence
    email_pattern = r"\S+@\S+"
    phone_pattern = r"\d{3}[-.]?\d{3}[-.]?\d{4}"

    has_email = bool(re.search(email_pattern, raw_text))
    has_phone = bool(re.search(phone_pattern, raw_text))
    has_name = parsed_resume.get("name", "")

    if not has_email:
        score -= 5
        feedback.append("❌ Missing email address. Include a professional email.")
    if not has_phone and not has_email:
        score -= 5
        feedback.append("⚠️  Missing contact information (phone or email).")

    # Check 4: Unlikely formatting issues for ATS
    special_chars = len(re.findall(r"[©®™§¶†‡♠♥♦♣]", raw_text))
    if special_chars > 0:
        score -= 10
        feedback.append(
            "❌ Special symbols detected. ATS parsers may struggle. Use plain text only."
        )

    if not feedback:
        feedback.append("✅ Formatting looks ATS-compatible.")

    return {
        "score": round(min(max(score, 10), 100), 1),
        "details": f"Contact info: Email={has_email}, Phone={has_phone}",
        "feedback": feedback,
    }


def _score_quantification(raw_text: str, experience: list) -> dict:
    """
    Score the level of quantified impact and measurable results.
    Industry-standard resumes should have 60%+ of bullets with metrics.
    """
    score = 50
    feedback = []

    # Extract bullet points
    bullet_pattern = r"^[•\-–→*]\s*(.+?)(?=\n|$)"
    bullets = re.findall(bullet_pattern, raw_text, re.MULTILINE)

    if not bullets:
        # Fallback: split by newlines
        bullets = [
            line.strip()
            for line in raw_text.split("\n")
            if line.strip() and len(line.strip()) < 200
        ]

    quantified_bullets = 0
    impact_metrics = []

    # Metrics to look for
    metric_patterns = [
        r"\d+\%",  # Percentages: 25%
        r"\$\d+[KM]*",  # Money: $5M, $50K
        r"\b\d+x\b",  # Multiplication: 3x
        r"(increased|decreased|improved|reduced|grew|scaled|delivered|achieved)\s+(\d+|\S+)",  # Impact verbs with numbers
        r"team\s+(?:of\s+)?\d+",  # Team size
        r"\d+%?\s*(increase|decrease|growth|improvement)",  # Growth metrics
    ]

    for bullet in bullets:
        bullet_lower = bullet.lower()
        has_metric = False

        for pattern in metric_patterns:
            if re.search(pattern, bullet, re.IGNORECASE):
                has_metric = True
                matches = re.findall(pattern, bullet)
                impact_metrics.extend([str(m) for m in matches if m])
                break

        if has_metric:
            quantified_bullets += 1

    # Calculate quantification ratio
    if bullets:
        quantification_ratio = quantified_bullets / len(bullets)
        score = int(quantification_ratio * 100)

        if quantification_ratio >= 0.7:
            feedback.append(
                f"✅ Excellent quantification ({int(quantification_ratio*100)}%). Strong metrics throughout."
            )
        elif quantification_ratio >= 0.5:
            feedback.append(
                f"⚠️  Moderate quantification ({int(quantification_ratio*100)}%). Add more specific metrics."
            )
            score = max(score - 10, 40)
        else:
            feedback.append(
                f"❌ Low quantification ({int(quantification_ratio*100)}%). Most bullets lack metrics. Add numbers!"
            )
            score = max(score - 20, 20)
    else:
        feedback.append("❌ Could not parse bullet points. Ensure proper formatting.")
        score = 20

    return {
        "score": round(min(max(score, 0), 100), 1),
        "details": f"{quantified_bullets}/{len(bullets)} bullets quantified",
        "feedback": feedback,
        "top_metrics": impact_metrics[:10],
    }


def classify_resume_quality(embedding: np.ndarray) -> dict:
    """
    Use GMM to classify a resume embedding into quality tiers.
    Note: In production, this would be pre-trained on a labeled dataset.
    Here we use a simple heuristic based on embedding magnitude.
    """
    # Simple quality estimation based on embedding properties
    magnitude = float(np.linalg.norm(embedding))
    density = float(np.mean(np.abs(embedding)))

    # Simulated GMM classification (3 clusters: weak, average, good)
    if density > 0.06:
        cluster = "Strong"
        confidence = min(density * 10, 0.95)
    elif density > 0.04:
        cluster = "Average"
        confidence = 0.6
    else:
        cluster = "Weak"
        confidence = 0.4

    return {
        "quality_cluster": cluster,
        "confidence": round(confidence, 2),
        "embedding_magnitude": round(magnitude, 4),
    }
