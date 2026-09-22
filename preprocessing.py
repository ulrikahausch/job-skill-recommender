import pandas as pd
import re

from paths import PROJECT_ROOT

SKILLS_PATH = PROJECT_ROOT / "data" / "job_skills.csv"
JOB_POSTINGS_PATH = PROJECT_ROOT / "data" / "linkedin_job_postings.csv"
CLEANED_JOBS_PATH = PROJECT_ROOT / "data" / "cleaned_jobs.csv"


def load_and_merge_jobs():
    skills = pd.read_csv(SKILLS_PATH)
    jobs = pd.read_csv(JOB_POSTINGS_PATH)

    jobs = jobs.drop(columns=["last_processed_time", "got_summary", "got_ner", "is_being_worked"])

    return skills.merge(jobs, on="job_link", how="inner")


def clean_jobs_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna(subset=["job_link", "job_title", "company", "job_skills"])

    text_columns = [
        "job_title",
        "company",
        "job_location",
        "search_city",
        "search_country",
        "search_position",
        "job_level",
        "job_type",
        "job_skills",
    ]

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip().str.lower() # Normalize text

    df["first_seen"] = pd.to_datetime(df["first_seen"], errors="coerce")
    df = df.dropna(subset=["first_seen"])

    return df.reset_index(drop=True)

def filter_for_tech_jobs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    tech_job_titles = [
        "developer",
        "software",
        "programmer",
        "data",
        "machine learning",
        "deep learning",
        "artificial intelligence",
        "ai",
        "cloud",
        "devops",
        "database",
        "cyber",
        "security engineer",
        "network engineer",
        "systems engineer",
        "data engineer",
        "ai engineer",
        "systems administrator",
        "it",
        "information technology",
        "web",
        "frontend",
        "backend",
        "android",
        "ios",
        "full stack",
        "solutions architect",
        "it security"
    ]

    pattern = r"\b(?:{})\b".format("|".join(re.escape(term) for term in tech_job_titles))
    df = df[df["job_title"].fillna("").str.contains(pattern, case=False, regex=True)].copy()
    print(df.shape)

    return df


def main():
    merged = load_and_merge_jobs()
    cleaned = clean_jobs_dataset(merged)
    final = filter_for_tech_jobs(cleaned)
    final.to_csv(CLEANED_JOBS_PATH, index=False)


if __name__ == "__main__":
    main()
