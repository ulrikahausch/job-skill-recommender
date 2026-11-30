import json
from pathlib import Path

import numpy as np
import pandas as pd

from paths import PROJECT_ROOT
from src.skills.skill_recommender import METHODS, SkillRecommender

TEST_DATA_PATH = PROJECT_ROOT / "data" / "test_jobs.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "skill_recommender"
TOP_N = 10
SVD_BATCH_SIZE = 100  # Bound memory used by the batch-by-training-jobs similarity matrix.
APPROACHES = {"rules": "Association", "tfidf": "Similarity",
              "svd": "Similarity", "kmeans": "Clustering", "louvain": "Graph"}


def ranking_metrics(predicted, target, k):
    hits = sum(skill in target for skill in predicted[:k])
    return {"precision_at_k": hits / k,
            "recall_at_k": hits / len(target),
            "hit_rate_at_k": float(hits > 0)}


def prepare_evaluation_jobs(model, test_jobs):
    if "job_link" in model.jobs and "job_link" in test_jobs:
        if set(model.jobs.job_link) & set(test_jobs.job_link):
            raise ValueError("Training and test postings must be separate.")
    test_jobs = test_jobs.copy()
    test_jobs["skills_list"] = test_jobs["job_skills"].fillna("").str.split(", ")
    train_profiles = set(model.jobs["job_skills"].str.split(", ").map(tuple))
    copied = test_jobs["skills_list"].map(tuple).isin(train_profiles)
    eligible = test_jobs[~copied].drop_duplicates("job_skills")
    eligible = eligible[eligible["skills_list"].map(len) >= 2]
    return eligible, int(copied.sum())


def mask_skills(skills, rng):
    hidden_count = max(1, int(np.floor(len(skills) * 0.3)))
    indices = set(rng.choice(len(skills), hidden_count, replace=False))
    return ([skill for index, skill in enumerate(skills) if index not in indices],
            {skill for index, skill in enumerate(skills) if index in indices})


def evaluate(model, test_jobs, folder=OUTPUT_PATH, k=TOP_N, batch_size=SVD_BATCH_SIZE):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    eligible, excluded = prepare_evaluation_jobs(model, test_jobs)
    rng = np.random.default_rng(1)
    rows, queries = [], []
    catalog = {method: set() for method in METHODS}
    for start in range(0, len(eligible), batch_size):
        batch = eligible.iloc[start:start + batch_size]
        masked = [mask_skills(skills, rng) for skills in batch.skills_list]
        svd_similarities = (model.svd_similarities_batch([visible for visible, _ in masked])
                            if "svd" in METHODS else None)
        for offset, ((_, job), (visible, hidden)) in enumerate(zip(batch.iterrows(), masked)):
            query_id = start + offset
            recoverable = {skill for skill in hidden if skill in model.lookup and model.candidates[model.lookup[skill]]}
            queries.append({"query_id": query_id, "job_link": job.get("job_link", ""),
                            "visible_skills": json.dumps(visible), "hidden_skills": json.dumps(sorted(hidden)),
                            "recoverable_targets": len(recoverable), "targets": len(hidden),
                            "recognized_input": sum(skill in model.lookup for skill in visible)})
            for method in METHODS:
                similarities = svd_similarities[offset] if method == "svd" else None
                predicted = model.recommend_skills(visible, k, method, similarities=similarities).skill.tolist()
                catalog[method].update(predicted)
                rows.append({"query_id": query_id, "method": method, **ranking_metrics(predicted, hidden, k),
                             "returned": len(predicted), "recoverable_recall_at_k":
                             len(set(predicted) & recoverable) / len(recoverable) if recoverable else np.nan})
    details = pd.DataFrame(rows)
    details.to_csv(folder / "evaluation_details.csv", index=False)
    pd.DataFrame(queries).to_csv(folder / "evaluation_queries.csv", index=False)
    metrics = details.drop(columns="query_id").groupby("method", sort=False).mean()
    metrics["catalog_coverage"] = [len(catalog[method]) / model.candidates.sum() for method in metrics.index]
    metrics["query_coverage"] = details.returned.gt(0).groupby(details.method).mean()
    metrics = metrics.reset_index()
    metrics.insert(1, "approach", metrics.method.map(APPROACHES))
    metrics.to_csv(folder / "evaluation_metrics.csv", index=False)
    target_recoverability = sum(row["recoverable_targets"] for row in queries) / sum(row["targets"] for row in queries)
    summary = {"queries": len(eligible), "k": k, "mask_fraction": 0.3,
               "seed": 1, "model_config": model.config,
               "best_test_method_for_reporting": metrics.loc[metrics.recall_at_k.idxmax(), "method"],
               "duplicate_train_profiles_excluded": excluded,
               "target_recoverability": target_recoverability,
               "metrics": metrics.to_dict("records")}
    (folder / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_evaluation(metrics, folder, k)
    return summary


def plot_evaluation(metrics, folder, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4))
    plt.bar(metrics.method, metrics.recall_at_k)
    plt.ylabel(f"Mean hidden-skill Recall@{k}")
    plt.tight_layout()
    plt.savefig(folder / "recommendation_evaluation.pdf", bbox_inches="tight")
    plt.close()


def main():
    model = SkillRecommender.load()
    test_jobs = pd.read_csv(TEST_DATA_PATH).drop_duplicates("job_link")
    summary = evaluate(model, test_jobs, k=TOP_N)
    columns = ["method", "approach", "precision_at_k", "recall_at_k", "hit_rate_at_k"]
    print(pd.DataFrame(summary["metrics"])[columns].to_string(index=False))


if __name__ == "__main__":
    main()
