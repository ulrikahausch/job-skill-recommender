import joblib
import pandas as pd
from sklearn.cluster import KMeans

from src.jobs.job_clustering_analysis import (
    SEED, ClusterSkillRecommender, JobTitleRecommender, build_features, load_jobs,
)


def select_cluster_count(table):
    best = table.loc[table["recall"].idxmax()]
    cutoff = best["recall"] - best["recall_sem"]
    return int(table.loc[table["recall"] >= cutoff, "k"].min())


def build_dashboard_job_titles(train_path, selection_path, output_path):
    k = select_cluster_count(pd.read_csv(selection_path))
    jobs, tfidf, vectorizer, svd, vectors = build_features(load_jobs(train_path))
    labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(vectors)
    skill_model = ClusterSkillRecommender(jobs, vectorizer, svd, tfidf, labels)
    # Keep the saved model readable without PyArrow.
    with pd.option_context("mode.string_storage", "python"):
        model = JobTitleRecommender(skill_model, jobs.assign(family=jobs["family"].astype(object)), labels)
    joblib.dump(model, output_path, compress=3)
