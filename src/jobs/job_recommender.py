"""Recommend job postings using the same saved model as the skill recommender."""

from src.skills.skill_recommender import SkillRecommender

METHOD = "tfidf"  # Alternative: "svd".
TOP_N = 10


def main():
    model = SkillRecommender.load()
    skills = input("Enter your skills, separated by commas: ")
    jobs = model.recommend_jobs(skills, n=TOP_N, method=METHOD)
    if jobs.empty:
        print("No matching jobs found.")
    else:
        jobs = jobs.drop(columns=["job_link", "company", "job_location", "job_type"],
                         errors="ignore")
        print(jobs.to_string(index=False, max_colwidth=60,
                             float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
