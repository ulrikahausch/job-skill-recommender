"""Copy the shared model code and saved results into the standalone dashboard."""

import csv
from pathlib import Path
from shutil import copy2

from scripts.prepare_vercel_model import JOB_COLUMNS, MODEL_FILES

DASHBOARD = Path(__file__).resolve().parent
PROJECT = DASHBOARD.parent
MODULES = (
    "paths.py",
    "src/preprocessing.py",
    "src/jobs/job_analysis.py",
    "src/jobs/job_clustering_analysis.py",
    "src/skills/skill_analysis.py",
    "src/skills/skill_graph_analysis.py",
    "src/skills/skill_recommendation_experiment.py",
    "src/skills/skill_recommender.py",
)
RESULTS = (
    "skill_recommender/evaluation_metrics.csv", "skill_recommender/evaluation_summary.json",
    "skill_analysis/frequent_itemsets.csv", "skill_analysis/top_pair_rules.csv",
    "graph_analysis/graph_summary.json", "graph_analysis/community_summary.csv",
    "job_clustering/k_selection_validation.csv", "job_clustering/method_comparison.csv",
    "job_clustering/dbscan.csv", "job_clustering/title_recommender_evaluation.csv",
    "job_analysis/lsh_evaluation.csv",
)


def copy_job_columns(source, target):
    with source.open(newline="", encoding="utf-8") as src, target.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=JOB_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(csv.DictReader(src))


def prepare():
    files = [Path(name) for name in MODULES]
    files.extend(Path("results") / name for name in RESULTS)
    model_dir = Path("data/skill_model")
    files.extend(model_dir / name for name in MODEL_FILES)

    role_model = model_dir / "job_titles.joblib"
    if not (PROJECT / role_model).is_file():
        files.remove(role_model)

    for path in files:
        if not (PROJECT / path).is_file():
            raise SystemExit(f"Missing {path}. Run the project setup in {PROJECT} first.")

    for path in files:
        source, target = PROJECT / path, DASHBOARD / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.name == "jobs.csv":
            copy_job_columns(source, target)
        else:
            copy2(source, target)

    if not (DASHBOARD / role_model).is_file():
        from role_model import build_dashboard_job_titles

        build_dashboard_job_titles(
            PROJECT / "data/train_jobs.csv",
            DASHBOARD / "results/job_clustering/k_selection_validation.csv",
            DASHBOARD / role_model,
        )


if __name__ == "__main__":
    prepare()
