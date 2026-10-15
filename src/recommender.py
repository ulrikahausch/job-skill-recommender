"""Combine job matching and skill suggestions for the terminal or dashboard."""

import numpy as np

from src.jobs.job_recommender import METHOD as JOB_METHOD, recommend_jobs
from src.skills.skill_recommender import MODEL_PATH, TOP_N, SkillRecommender, train_model

SHORTLIST_SIZE = 10


def recommend_with_jobs(model, user_skills, n=TOP_N, job_limit=SHORTLIST_SIZE,
                        method=None, job_method=JOB_METHOD):
    """Retrieve jobs, rank their missing skills, and add supporting job counts."""
    # 1. Retrieve matching jobs; their index identifies rows in the saved model
    jobs = recommend_jobs(model, user_skills, n=job_limit, method=job_method)
    indices = jobs.index.tolist()

    # 2. Score missing requirements before selecting the top skills
    skills = model.recommend_skills(user_skills, n, method, job_indices=indices)

    # 3. Explain each suggestion using those exact jobs
    counts = np.asarray(model.binary[indices].sum(axis=0)).ravel()
    skills["shortlist_jobs"] = [int(counts[model.lookup[skill]]) for skill in skills.skill]
    skills["shortlist_size"] = len(jobs)
    skills["shortlist_percentage"] = 100 * skills.shortlist_jobs / max(1, len(jobs))
    skills["explanation"] = [
        f"{row.skill} appears in {row.shortlist_jobs} of {len(jobs)} matching job postings. {row.explanation}"
        for row in skills.itertuples()
    ]
    return jobs, skills


def main():
    # 1. Load the shared model or train it on the first run
    model = SkillRecommender.load() if (MODEL_PATH / "model.json").exists() else train_model()

    # 2. Read the input and run both recommendation branches
    user_skills = input("Enter your skills, separated by commas: ")
    jobs, skills = recommend_with_jobs(model, user_skills)

    # 3. Display matching jobs and contextual skill suggestions
    print("\nMatching jobs:")
    if jobs.empty:
        print("No matching jobs found.")
    else:
        print(jobs.drop(columns=["job_link", "company", "job_location", "job_type"],
                        errors="ignore").to_string(index=False, max_colwidth=60))
    print("\nSuggested skills:")
    if skills.empty:
        print("No matching skills found.")
    else:
        print(skills[["skill", "score", "shortlist_jobs", "shortlist_size"]].to_string(index=False))


if __name__ == "__main__":
    main()
