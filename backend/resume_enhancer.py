"""
Resume Enhancer — AI-Powered Resume Improvement using Groq LLM
Rewrites bullet points, suggests improvements, and optimizes for ATS.
"""

import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL = "llama-3.3-70b-versatile"

_client = None


def _get_client():
    """Get or initialize the Groq client."""
    global _client
    if _client is None:
        if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
            return None
        from groq import Groq

        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def _is_available() -> bool:
    return GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here"


async def enhance_bullets(bullets: list[str], target_role: str = None) -> list[dict]:
    """
    Rewrite weak resume bullet points with quantified impact.
    STRICT industry-standard improvements.
    Returns list of {original, improved, reasoning}.
    """
    client = _get_client()
    if client is None:
        return [
            {
                "original": b,
                "improved": _improve_bullet_locally(b),
                "reasoning": "Local improvement",
            }
            for b in bullets
        ]

    role_context = f" for a {target_role} role" if target_role else ""

    prompt = f"""You are an expert executive resume writer. Your job is to DRAMATICALLY improve each bullet point{role_context}.

STRICT RULES:
1. Must start with a POWERFUL action verb (Developed, Led, Transformed, Spearheaded, Achieved, etc.)
2. MUST include quantified metrics (%, $, numbers, timeframes)
3. Emphasize IMPACT and RESULTS, not just responsibilities
4. Keep each bullet 15-20 words (NO exceptions - crisp and punchy)
5. No first-person pronouns (I, me, my)
6. Format: [Verb] [What] [Metrics] [Business Impact]
7. Be specific, NOT generic. Avoid fluff like "collaborated" without context

Example transformations:
❌ "Worked on website improvements"
✅ "Redesigned user dashboard, increasing daily active users by 34% (2.1M → 2.8M)"

❌ "Managed team and projects"  
✅ "Led cross-functional team of 8 engineers, delivering 12 features ahead of schedule"

Respond ONLY in this JSON format (EXACTLY):
[
  {{"original": "...", "improved": "...", "reasoning": "Why this is stronger"}},
  ...
]

Bullet points to transform:
{chr(10).join(f'{i+1}. {b}' for i, b in enumerate(bullets[:8]))}"""

    try:

        def call_groq():
            return client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.6,  # Lower for consistency
                max_tokens=1200,
            )

        response = await asyncio.to_thread(call_groq)
        content = response.choices[0].message.content.strip()

        # Parse JSON response
        import json

        # Clean potential markdown fences
        content = content.replace("```json", "").replace("```", "").strip()
        results = json.loads(content)

        # Validate results
        validated = []
        for r in results:
            if isinstance(r, dict) and "improved" in r:
                improved = r.get("improved", "").strip()
                # Ensure improved version is actually improved
                if improved and len(improved) > 5:
                    validated.append(
                        {
                            "original": r.get("original", ""),
                            "improved": improved,
                            "reasoning": r.get("reasoning", ""),
                        }
                    )
        return (
            validated
            if validated
            else [
                {
                    "original": b,
                    "improved": _improve_bullet_locally(b),
                    "reasoning": "Fallback improvement",
                }
                for b in bullets
            ]
        )
    except Exception as e:
        print(f"⚠️  Bullet enhancement failed: {e}")
        return [
            {
                "original": b,
                "improved": _improve_bullet_locally(b),
                "reasoning": "Fallback improvement",
            }
            for b in bullets
        ]


def _improve_bullet_locally(bullet: str) -> str:
    """
    Local improvement when LLM is unavailable.
    Applies heuristic rules to improve bullet points.
    """
    import re

    action_verbs = [
        "Developed",
        "Led",
        "Transformed",
        "Spearheaded",
        "Achieved",
        "Optimized",
        "Accelerated",
        "Delivered",
        "Enhanced",
        "Scaled",
        "Architected",
        "Pioneered",
        "Orchestrated",
        "Executed",
        "Implemented",
    ]

    bullet = bullet.strip().lstrip("•-–→* ")

    # Check if already starts with action verb
    verb_found = any(bullet.lower().startswith(v.lower()) for v in action_verbs)

    # Check for metrics
    has_metrics = bool(
        re.search(r"\d+%|\$\d+|increased|decreased|reduced", bullet, re.I)
    )

    if not verb_found:
        # Add an action verb
        suggested_verb = action_verbs[hash(bullet) % len(action_verbs)]
        bullet = f"{suggested_verb} {bullet.lower()}"

    if not has_metrics and len(bullet) < 100:
        # Suggest adding metrics
        bullet = (
            bullet.rstrip(".") + " (add metrics: % improvement, $impact, or team size)"
        )

    return bullet


async def generate_professional_summary(
    parsed_resume: dict, target_role: str = None
) -> dict:
    """Generate an AI-powered professional summary with industry-standard quality."""
    client = _get_client()
    if client is None:
        return {
            "summary": _generate_summary_locally(parsed_resume, target_role),
            "improved": False,
        }

    skills = ", ".join(parsed_resume.get("skills", [])[:15])
    experience = "; ".join(parsed_resume.get("experience", [])[:5])
    education = "; ".join(parsed_resume.get("education", [])[:3])
    role_context = f" targeting a {target_role} position" if target_role else ""

    prompt = f"""Write a modern, highly compelling professional resume summary{role_context}.

Candidate Profile:
- Skills: {skills}
- Experience: {experience[:300]}
- Education: {education[:150]}

RULES (STRICT):
1. Exactly 3 sentences, maximum 50 words altogether.
2. NO first-person pronouns ("I", "me", "my") or third-person ("He", "She"). 
3. Start with an impactful Professional Title (e.g., "Results-driven Software Engineer" or "Dynamic Data Scientist") and years of experience.
4. Second sentence: Highlight 2-3 specific technical or domain strengths.
5. Third sentence: State a clear value proposition or track record of impact.
6. Tone: Professional, direct, confident. Avoid overly generic buzzwords.

Example:
"Results-driven Full Stack Developer with 4 years of experience building scalable applications. Expertise in Python, React, and cloud architecture (AWS), successfully delivering complex features ahead of schedule. Proven track record of optimizing system performance and leading cross-functional engineering teams to drive business innovation."

Output ONLY the summary text, nothing else. No markdown."""

    try:

        def call_groq():
            return client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,  # Lower for consistency
                max_tokens=200,
            )

        response = await asyncio.to_thread(call_groq)
        summary = response.choices[0].message.content.strip()

        # Validate summary quality
        if len(summary) > 20 and len(summary) < 250:
            return {"summary": summary, "improved": True}
        else:
            return {
                "summary": _generate_summary_locally(parsed_resume, target_role),
                "improved": False,
            }
    except Exception as e:
        print(f"⚠️  Summary generation failed: {e}")
        return {
            "summary": _generate_summary_locally(parsed_resume, target_role),
            "improved": False,
        }


def _generate_summary_locally(parsed_resume: dict, target_role: str = None) -> str:
    """Local summary generation using heuristics."""
    skills = parsed_resume.get("skills", [])
    experience = parsed_resume.get("experience", [])
    education = parsed_resume.get("education", [])

    years = min(len(experience) * 2, 15)  # Rough estimate
    skills_str = ", ".join(skills[:3]) if skills else "Various"

    if target_role:
        return f"{years}+ years of experience in {target_role}. Proficient in {skills_str}. Deliver results-driven solutions."
    else:
        title = "Professional" if not skills else f"{skills[0]} Specialist"
        return f"{years}+ years as skilled {title}. Expert in {skills_str}. Track record of driving value."


async def suggest_missing_skills(parsed_resume: dict, target_role: str = None) -> dict:
    """Suggest skills the candidate should add based on target role."""
    client = _get_client()
    if client is None:
        return {"suggestions": [], "available": False}

    current_skills = ", ".join(parsed_resume.get("skills", []))
    role_context = target_role or "a general professional role"

    prompt = f"""Given a candidate with these skills: {current_skills}

And targeting: {role_context}

List exactly 8 critical, high-value skills they should ADD to their resume to improve their chances for this specific role. Focus on hard technical skills or highly sought-after methodologies.
Format as a JSON array of objects:
[
  {{"skill": "Skill Name", "reason": "Why this helps (short 1 line)", "priority": "high|medium|low"}}
]

Return ONLY the JSON array, no markdown fences or extra text."""

    try:

        def call_groq():
            return client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
                max_tokens=400,
            )

        response = await asyncio.to_thread(call_groq)
        content = response.choices[0].message.content.strip()
        import json

        content = content.replace("```json", "").replace("```", "").strip()
        suggestions = json.loads(content)
        return {"suggestions": suggestions, "available": True}
    except Exception as e:
        print(f"⚠️  Skill suggestion failed: {e}")
        return {"suggestions": [], "available": False}


async def get_improvement_guide(raw_text: str, target_role: str = None) -> dict:
    """Get global standard recommendations on what to add to improve the score."""
    client = _get_client()
    if client is None:
        return {"guide": [], "available": False}

    role_context = target_role if target_role else "general professional"

    prompt = f"""Act as an elite ATS system and Executive Recruiter. Based on the resume text below and the target role '{role_context}', tell the candidate EXACTLY what they need to add to match GLOBAL INDUSTRY STANDARDS and improve their ATS score.

Break it down into these four exact categories: Keywords, Experience, Projects, and Achievements.

Resume text:
{raw_text[:1500]}

Return STRICTLY as a JSON array of objects with 'category' and 'what_to_add' (a short 1-2 sentence specific instruction).
Example format:
[
  {{"category": "Keywords", "what_to_add": "Add AWS, Kubernetes, and CI/CD pipelines to match strict modern DevOps standards."}},
  {{"category": "Experience", "what_to_add": "Include cross-functional team collaborations and quantify your deployment scaling."}},
  {{"category": "Projects", "what_to_add": "Link to a live architecture implementation or open-source infrastructure module."}},
  {{"category": "Achievements", "what_to_add": "Add metrics showing cloud cost reduction or deployment speed percentage increases."}}
]
Return ONLY the JSON array, no markdown or extra text.
"""

    try:

        def call_groq():
            return client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_tokens=600,
            )

        response = await asyncio.to_thread(call_groq)
        content = response.choices[0].message.content.strip()
        import json

        content = content.replace("```json", "").replace("```", "").strip()
        guide = json.loads(content)
        return {"guide": guide, "available": True}
    except Exception as e:
        print(f"⚠️  Improvement guide failed: {e}")
        return {"guide": [], "available": False}


async def optimize_for_ats(raw_text: str, target_role: str = None) -> dict:
    """Get ATS optimization suggestions."""
    client = _get_client()
    if client is None:
        return {"suggestions": [], "available": False}

    role_context = f" for a {target_role} role" if target_role else ""

    prompt = f"""Analyze this resume text{role_context} and provide exactly 5 specific ATS optimization tips.

Resume (first 1500 chars):
{raw_text[:1500]}

Return as JSON array:
[
  {{"tip": "specific actionable suggestion", "impact": "high|medium|low", "category": "keywords|formatting|content|structure"}}
]

Return ONLY the JSON array, no markdown."""

    try:

        def call_groq():
            return client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
                max_tokens=500,
            )

        response = await asyncio.to_thread(call_groq)
        content = response.choices[0].message.content.strip()
        import json

        content = content.replace("```json", "").replace("```", "").strip()
        tips = json.loads(content)
        return {"suggestions": tips, "available": True}
    except Exception as e:
        print(f"⚠️  ATS optimization failed: {e}")
        return {"suggestions": [], "available": False}
