"""
Resume Parser - Extracts text and structured info from PDF resumes.
"""
import re
from PyPDF2 import PdfReader
import io


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract raw text from a PDF file."""
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()


def parse_resume(file_bytes: bytes) -> dict:
    """Parse resume PDF and extract structured information."""
    raw_text = extract_text_from_pdf(file_bytes)

    if not raw_text:
        return {
            "raw_text": "",
            "skills": [],
            "experience": [],
            "education": [],
            "summary": "",
            "name": "",
            "email": "",
            "phone": "",
        }

    return {
        "raw_text": raw_text,
        "skills": extract_skills(raw_text),
        "experience": extract_experience(raw_text),
        "education": extract_education(raw_text),
        "summary": extract_summary(raw_text),
        "name": extract_name(raw_text),
        "email": extract_email(raw_text),
        "phone": extract_phone(raw_text),
    }


def extract_skills(text: str) -> list[str]:
    """Extract skills from resume text."""
    # Common technical & professional skills
    skill_keywords = [
        # Programming Languages
        "python", "java", "javascript", "typescript", "c\\+\\+", "c#", "ruby", "go",
        "rust", "php", "swift", "kotlin", "scala", "r", "matlab", "sql", "html", "css",
        # Frameworks & Libraries
        "react", "angular", "vue", "django", "flask", "fastapi", "spring", "node.js",
        "express", "nextjs", "next.js", "tensorflow", "pytorch", "keras", "scikit-learn",
        "pandas", "numpy", "opencv", "selenium",
        # Cloud & DevOps
        "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "terraform",
        "ci/cd", "git", "github", "gitlab", "linux", "nginx",
        # Data & ML
        "machine learning", "deep learning", "nlp", "natural language processing",
        "computer vision", "data science", "data analysis", "data engineering",
        "big data", "hadoop", "spark", "kafka", "airflow", "etl",
        "neural network", "random forest", "regression", "classification",
        # Databases
        "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
        "dynamodb", "cassandra", "sqlite", "oracle",
        # Tools & Concepts
        "rest api", "graphql", "microservices", "agile", "scrum",
        "jira", "confluence", "figma", "photoshop",
        "power bi", "tableau", "excel", "api",
    ]

    found_skills = []
    text_lower = text.lower()

    for skill in skill_keywords:
        pattern = r"\b" + skill + r"\b"
        if re.search(pattern, text_lower):
            # Normalize the skill name
            clean_skill = skill.replace("\\+\\+", "++").replace("\\", "")
            found_skills.append(clean_skill.title() if len(clean_skill) > 3 else clean_skill.upper())

    return list(set(found_skills))


def extract_experience(text: str) -> list[str]:
    """Extract work experience entries."""
    experience = []
    lines = text.split("\n")

    in_experience_section = False
    current_entry = []

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            if current_entry and in_experience_section:
                experience.append(" ".join(current_entry))
                current_entry = []
            continue

        # Detect experience section headers
        if re.match(r"^(work\s+)?experience|professional\s+experience|employment", line_stripped, re.IGNORECASE):
            in_experience_section = True
            continue

        # Detect other section headers (end of experience)
        if in_experience_section and re.match(
            r"^(education|skills|certifications?|projects?|awards?|publications?|references?|summary|objective)",
            line_stripped, re.IGNORECASE
        ):
            if current_entry:
                experience.append(" ".join(current_entry))
            in_experience_section = False
            continue

        if in_experience_section:
            current_entry.append(line_stripped)

    if current_entry and in_experience_section:
        experience.append(" ".join(current_entry))

    return experience[:10]  # Limit to 10 entries


def extract_education(text: str) -> list[str]:
    """Extract education entries."""
    education = []
    lines = text.split("\n")

    in_education_section = False
    current_entry = []

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            if current_entry and in_education_section:
                education.append(" ".join(current_entry))
                current_entry = []
            continue

        if re.match(r"^education", line_stripped, re.IGNORECASE):
            in_education_section = True
            continue

        if in_education_section and re.match(
            r"^(experience|skills|certifications?|projects?|awards?|publications?|references?|summary|objective|work)",
            line_stripped, re.IGNORECASE
        ):
            if current_entry:
                education.append(" ".join(current_entry))
            in_education_section = False
            continue

        if in_education_section:
            current_entry.append(line_stripped)

    if current_entry and in_education_section:
        education.append(" ".join(current_entry))

    return education[:5]


def extract_summary(text: str) -> str:
    """Extract professional summary/objective."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if re.match(r"^(summary|objective|profile|about)", line.strip(), re.IGNORECASE):
            summary_lines = []
            for j in range(i + 1, min(i + 6, len(lines))):
                if lines[j].strip() and not re.match(
                    r"^(education|experience|skills|certifications?|projects?)",
                    lines[j].strip(), re.IGNORECASE
                ):
                    summary_lines.append(lines[j].strip())
                else:
                    break
            return " ".join(summary_lines)
    # Fallback: return first 200 chars
    return text[:200]


def extract_email(text: str) -> str:
    """Extract email address."""
    match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    """Extract phone number."""
    match = re.search(r"[\+]?[\d\s\-\(\)]{10,15}", text)
    return match.group(0).strip() if match else ""


def extract_name(text: str) -> str:
    """Extract name (usually first line of resume)."""
    lines = text.split("\n")
    for line in lines:
        line = line.strip()
        if line and len(line) < 50 and not re.search(r"@|http|www|\d{5,}", line):
            return line
    return ""
