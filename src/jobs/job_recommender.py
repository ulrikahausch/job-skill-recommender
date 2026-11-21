"""Recommend job postings using the same saved model as the skill recommender."""

import pandas as pd

from src.skills.skill_recommender import SkillRecommender, parse_user_skills, rank_scores

METHOD = "tfidf"  # Best method from evaluation
TOP_N = 10


def recommend_jobs(model, user_skills, n=TOP_N, method=METHOD):
    """Ranks postings and keeps their training row indices for linked skill scoring."""
    skills = set(parse_user_skills(user_skills))
    scores = model.job_similarities(skills, method)
    columns = [column for column in ("job_link", "job_title", "company", "job_location", "job_level", "job_type")
               if column in model.jobs]
    rows, indices, seen = [], [], set()
    for index in rank_scores(scores, len(model.jobs) if n > 0 else 0):
        job = model.jobs.iloc[index]
        key = tuple(str(job.get(column, "")) for column in ("job_title", "company", "job_location"))
        if key in seen:
            continue
        seen.add(key)
        indices.append(index)
        required = set(job.job_skills.split(", "))
        rows.append({**{column: job[column] for column in columns}, "score": float(scores[index]),
                     "matched_skills": sorted(skills & required), "missing_skills": sorted(required - skills),
                     "skill_coverage": len(skills & required) / len(required)})
        if len(rows) == n:
            break
    return pd.DataFrame(rows, index=pd.Index(indices, name="job_index"),
                        columns=columns + ["score", "matched_skills", "missing_skills", "skill_coverage"])


def main():
    model = SkillRecommender.load()
    skills = input("Enter your skills, separated by commas: ")
    jobs = recommend_jobs(model, skills)
    if jobs.empty:
        print("No matching jobs found.")
    else:
        jobs = jobs.drop(columns=["job_link", "company", "job_location", "job_type"],
                         errors="ignore")
        print(jobs.to_string(index=False, max_colwidth=60,
                             float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
