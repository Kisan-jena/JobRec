"""
PDF Generator — Uses ReportLab to generate modern ATS-friendly PDFs directly.
No pdflatex or external dependencies required.
"""

import os
import re
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable,
    ListFlowable,
    ListItem,
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "uploads"
)

TEMPLATES = {
    "template1": {
        "name": "Modern ATS Clean",
        "description": "Clean, single column ATS Friendly layout",
    },
    "template2": {
        "name": "Executive Standard",
        "description": "Classic and authoritative layout.",
    },
}


def get_available_templates() -> list[dict]:
    """Return list of available resume templates."""
    return [
        {"id": tid, "name": t["name"], "description": t["description"]}
        for tid, t in TEMPLATES.items()
    ]


def _clean_text_for_pdf(text: str) -> str:
    """Clean text to ensure reportlab can render it."""
    if not isinstance(text, str):
        return ""
    # Basic replacements
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")
    # Strip some control characters
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text)
    return text


def generate_resume_pdf(resume_data: dict, template_id: str = "template1"):
    """
    Generate a modern resume PDF using ReportLab.
    Returns (filepath, media_type, download_filename).
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base_name = f"resume_modern_{template_id}"
    pdf_path = os.path.join(OUTPUT_DIR, f"{base_name}.pdf")

    # Layout Setup
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()

    # Custom Styles
    styles.add(
        ParagraphStyle(
            name="ResumeName",
            fontSize=22,
            leading=26,
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResumeContact",
            fontSize=10,
            alignment=TA_CENTER,
            fontName="Helvetica",
            spaceAfter=12,
            textColor=colors.HexColor("#444444"),
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionHeader",
            fontSize=14,
            leading=16,
            fontName="Helvetica-Bold",
            spaceAfter=6,
            spaceBefore=12,
            textColor=colors.HexColor("#1f3864"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyText", fontSize=10, leading=14, fontName="Helvetica", spaceAfter=6
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletItem",
            fontSize=10,
            leading=14,
            fontName="Helvetica",
            spaceAfter=4,
        )
    )

    Story = []

    # 1. Header (Name & Contact)
    name = _clean_text_for_pdf(
        resume_data.get("name", "Professional Name") or "Professional Name"
    )
    phone = _clean_text_for_pdf(resume_data.get("phone", ""))
    email = _clean_text_for_pdf(resume_data.get("email", ""))

    contact_parts = []
    if phone:
        contact_parts.append(phone)
    if email:
        contact_parts.append(email)
    contact_str = " | ".join(contact_parts)

    Story.append(Paragraph(name, styles["ResumeName"]))
    if contact_str:
        Story.append(Paragraph(contact_str, styles["ResumeContact"]))

    Story.append(
        HRFlowable(
            width="100%", thickness=1, color=colors.HexColor("#dddddd"), spaceAfter=15
        )
    )

    # 2. Professional Summary
    summary = resume_data.get("summary", "")
    if summary:
        Story.append(Paragraph("PROFESSIONAL SUMMARY", styles["SectionHeader"]))
        Story.append(Paragraph(_clean_text_for_pdf(summary), styles["BodyText"]))

    # 3. Skills
    skills = resume_data.get("skills", [])
    if skills:
        Story.append(Paragraph("CORE COMPETENCIES", styles["SectionHeader"]))
        skills_text = ", ".join([_clean_text_for_pdf(s) for s in skills])
        Story.append(Paragraph(skills_text, styles["BodyText"]))

    # 4. Experience
    experience = resume_data.get("experience", [])
    if experience:
        Story.append(Paragraph("PROFESSIONAL EXPERIENCE", styles["SectionHeader"]))

        for exp in experience:
            # Check if this looks like a bullet or just a block of text
            exp_text = _clean_text_for_pdf(exp).strip()

            # Very basic text splitting to simulate bullets if text has newlines
            lines = [l.strip("-•* ") for l in exp_text.split("\n") if l.strip()]

            if len(lines) == 1:
                Story.append(Paragraph(lines[0], styles["BodyText"]))
            else:
                Story.append(
                    Paragraph(f"<b>{lines[0]}</b>", styles["BodyText"])
                )  # assume first line is title/role
                list_items = []
                for line in lines[1:]:
                    list_items.append(ListItem(Paragraph(line, styles["BulletItem"])))
                Story.append(
                    ListFlowable(list_items, bulletType="bullet", start="bulletchar")
                )
            Story.append(Spacer(1, 6))

    # 5. Education
    education = resume_data.get("education", [])
    if education:
        Story.append(Paragraph("EDUCATION", styles["SectionHeader"]))
        for edu in education:
            Story.append(Paragraph(f"• {_clean_text_for_pdf(edu)}", styles["BodyText"]))

    # Generate PDF
    try:
        doc.build(Story)
        return pdf_path, "application/pdf", f"{base_name}.pdf"
    except Exception as e:
        print(f"ReportLab PDF generation failed: {e}")
        # Return none or fallback
        return None, None, None
