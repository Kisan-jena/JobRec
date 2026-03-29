"""
Data Loader - Loads and preprocesses job postings (CSV or Live from APIs).
Supports both static datasets and real-time job scraping.
"""

import pandas as pd
import os
import re

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)


def load_jobs(csv_path: str = None, max_rows: int = None) -> pd.DataFrame:
    """Load and preprocess job postings from CSV.
    Uses postings.csv by default. Returns empty DataFrame if CSV not found."""
    if csv_path is None:
        csv_path = os.path.join(DATA_DIR, "postings.csv")

    # If CSV exists, load it
    if os.path.exists(csv_path):
        print(f"📂 Loading jobs from {csv_path}...")
        df = pd.read_csv(csv_path, nrows=max_rows)
        print(f"✅ Loaded {len(df)} jobs from CSV")
    else:
        # Return empty DataFrame if CV not available
        print(f"⚠️  CSV not found at {csv_path}")
        df = create_empty_jobs_dataframe()
        return df

    # Select relevant columns - handle different naming conventions
    required_cols = [
        "job_id",
        "title",
        "description",
        "location",
        "work_type",
        "remote_allowed",
        "application_url",
    ]

    # Map possible column names (handles both raw and preprocessed data)
    column_mapping = {
        "company_name": "company",
        "company": "company",
        "formatted_work_type": "work_type",
    }

    # Rename columns if needed
    df = df.rename(columns=column_mapping)

    # Ensure all required columns exist
    for col in required_cols:
        if col not in df.columns:
            print(f"⚠ Warning: Missing column '{col}', filling with defaults")
            if col == "work_type":
                df[col] = "Not Specified"
            elif col == "remote_allowed":
                df[col] = False
            else:
                df[col] = ""

    # Clean description
    df["description"] = df["description"].fillna("").apply(clean_html)

    # Fill missing values
    df["title"] = df["title"].fillna("Unknown Title")
    df["company"] = (
        df["company"].fillna("Unknown") if "company" in df.columns else "Unknown"
    )
    df["location"] = df["location"].fillna("Not Specified")
    df["work_type"] = df["work_type"].fillna("Not Specified")

    # Create salary range string only if not already present
    if "salary_range" not in df.columns:
        df["salary_range"] = df.apply(_format_salary, axis=1)

    # Create combined text for embeddings only if not already present
    if "combined_text" not in df.columns:
        df["combined_text"] = df.apply(
            lambda row: f"{row['title']}. {row['description'][:500]}. Location: {row['location']}. Type: {row['work_type']}",
            axis=1,
        )

    # Drop rows with empty descriptions
    df = df[df["description"].str.len() > 20].reset_index(drop=True)

    return df


def create_empty_jobs_dataframe() -> pd.DataFrame:
    """Create an empty DataFrame with the correct schema for live jobs."""
    return pd.DataFrame(
        columns=[
            "job_id",
            "title",
            "description",
            "company",
            "location",
            "min_salary",
            "max_salary",
            "pay_period",
            "work_type",
            "remote_allowed",
            "application_url",
            "salary_range",
            "combined_text",
        ]
    )


def clean_html(text: str) -> str:
    """Remove HTML tags and extra whitespace from text."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _format_salary(row) -> str:
    """Format salary range into readable string."""
    min_sal = row.get("min_salary")
    max_sal = row.get("max_salary")
    period = row.get("pay_period", "")

    if pd.isna(min_sal) and pd.isna(max_sal):
        return "Not Specified"

    period_str = f"/{period.lower()}" if isinstance(period, str) and period else ""

    if pd.notna(min_sal) and pd.notna(max_sal):
        return f"${int(min_sal):,} - ${int(max_sal):,}{period_str}"
    elif pd.notna(max_sal):
        return f"Up to ${int(max_sal):,}{period_str}"
    else:
        return f"From ${int(min_sal):,}{period_str}"


def get_jobs_dict(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame to list of job dictionaries."""
    safe_cols = [
        "job_id",
        "title",
        "company",
        "description",
        "location",
        "work_type",
        "salary_range",
        "remote_allowed",
        "application_url",
        "date_posted_str",
        "days_ago",
    ]
    available = [c for c in safe_cols if c in df.columns]
    records = df[available].to_dict(orient="records")

    # Clean NaN values
    for r in records:
        for k, v in r.items():
            if pd.isna(v):
                r[k] = None
    return records


def append_new_jobs(
    current_df: pd.DataFrame, new_jobs: list[dict]
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Append list of new scraped jobs to the current DataFrame.
    Returns (updated_df, actually_added_jobs).
    """
    if not new_jobs:
        return current_df, []

    new_df = pd.DataFrame(new_jobs)

    # Deduplicate based on job_id
    existing_ids = set(current_df["job_id"].astype(str))
    new_df["job_id"] = new_df["job_id"].astype(str)

    # Filter out jobs we already have
    actually_new = new_df[~new_df["job_id"].isin(existing_ids)].copy()

    if actually_new.empty:
        return current_df, []

    # Generate combined text for embeddings for the new jobs
    actually_new["combined_text"] = actually_new.apply(
        lambda row: f"{row['title']}. {str(row.get('description', ''))[:500]}. Location: {row.get('location', '')}. Type: {row.get('work_type', '')}",
        axis=1,
    )

    # Append to current config
    updated_df = pd.concat([current_df, actually_new], ignore_index=True)

    # Convert appended items back to dict for vector processing
    added_records = actually_new.to_dict(orient="records")
    return updated_df, added_records
