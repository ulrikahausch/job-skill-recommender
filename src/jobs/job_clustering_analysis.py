"""Job clustering: group job postings into skill-based "job families" and judge how good the groups are."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score, homogeneity_completeness_v_measure,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import Normalizer

from paths import PROJECT_ROOT
from preprocessing import build_skill_matrix
from src.skills.skill_analysis import save_figure
from src.skills.skill_recommendation_experiment import mask_skills, ranking_metrics

TRAIN_PATH = PROJECT_ROOT / "data" / "train_jobs.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test_jobs.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "job_clustering"
SEED = 1
SVD_COMPONENTS = 100          # TF-IDF is ~1,800 dimensions; SVD squeezes it to 100 so distances are meaningful
K_VALUES = range(8, 49, 4)    # candidate numbers of clusters for k-means
SCORE_SAMPLE = 5000           # silhouette is O(n^2), so it is computed on a sample
HIER_SAMPLE = 6000            # hierarchical clustering is O(n^2) memory, so it runs on a sample
DBSCAN_SAMPLE = 8000
DBSCAN_MIN_SAMPLES = 10
DBSCAN_QUANTILES = (0.5, 0.7, 0.8, 0.9, 0.95)
MAP_SAMPLE = 1500
TOP_SKILLS = 8
RECOMMEND_K = 10

# Reference labels: "title family". First matching rule wins, so order matters.
# This is NOT used for clustering, only to check afterwards whether the clusters make sense.
FAMILY_RULES = [
    ("other", r"\b(sales|recruit\w*|staffing|volunteer|marketing|nurse|medical|teacher|data entry)\b"),
    ("data scientist / ml", r"data scien|machine learning|\bml\b|\bai\b|nlp|deep learning|research scientist"),
    ("data engineer", r"data engineer|etl|big data|data architect|data warehouse|analytics engineer|dba|database"),
    ("data / bi analyst", r"data analy|business analy|\bbi\b|business intelligence|reporting|analytics|insight"),
    ("devops / cloud / sre", r"devops|\bsre\b|reliability|cloud|infrastructure|platform engineer|site engineer"),
    ("security", r"secur|cyber|infosec|penetration|\bsoc\b"),
    ("qa / test", r"\bqa\b|quality assurance|test|sdet"),
    ("mobile", r"android|\bios\b|mobile|swift"),
    ("front end", r"front[ -]?end|\bui\b|\bux\b|web develop|react|angular"),
    ("back end / full stack", r"back[ -]?end|full[ -]?stack|java\b|python|\.net|golang|node"),
    ("software engineer", r"software|developer|programmer|engineer|program (?:manager|director|lead)"),
    ("it support / sysadmin", r"support|help ?desk|desktop|technician|system admin|sysadmin|network|\bit\b"),
    ("management / product", r"manager|director|product|scrum|project|lead"),
]

# Parse family title and check if is matching
def title_family(title):
    title = re.sub(r"(?:security )?clearance", "", str(title).lower())  # "TS/SCI security clearance" is not a security job
    for family, pattern in FAMILY_RULES:
        if re.search(pattern, title):
            return family
    return "other"

# Make a "data frame" from the jobs matching family
def load_jobs(path):
    jobs = pd.read_csv(path).dropna(subset=["job_skills", "job_title"]).reset_index(drop=True)
    jobs["family"] = jobs["job_title"].map(title_family)
    return jobs

# Job -> TF-IDF vector over skills -> SVD (100 dims) -> unit length
def build_features(jobs):
    tfidf, vectorizer = build_skill_matrix(jobs)

    # jobs with no skill in the vocabulary have an all-zero vector
    keep = np.asarray(tfidf.getnnz(axis=1)) > 0
    jobs, tfidf = jobs[keep].reset_index(drop=True), tfidf[keep]
    svd = TruncatedSVD(SVD_COMPONENTS, random_state=SEED)

    # unit length -> Euclidean distance behaves like cosine
    Z = Normalizer().fit_transform(svd.fit_transform(tfidf))
    print(f"Jobs: {len(jobs):,} (dropped {(~keep).sum()} without known skills); "
          f"vocabulary: {tfidf.shape[1]:,}; SVD keeps {svd.explained_variance_ratio_.sum():.1%} of the variance")
    return jobs, tfidf, vectorizer, svd, Z

# wWat share of jobs sit in the "majority family" of their cluster?
def purity(labels, truth):
    table = pd.crosstab(labels, truth)
    return table.max(axis=1).sum() / table.values.sum()

# Get all the scores for one clustering
def evaluate_partition(Z, labels, families, rng):
    """Internal scores (no labels needed) + agreement with the title families (only jobs with a real family)."""
    sample = rng.choice(len(Z), min(SCORE_SAMPLE, len(Z)), replace=False)
    known = (families != "other").to_numpy()
    homogeneity, completeness, _ = homogeneity_completeness_v_measure(families[known], labels[known])
    return {
        "k": len(set(labels)),
        "davies_bouldin": davies_bouldin_score(Z, labels),
        "silhouette": silhouette_score(Z[sample], labels[sample], metric="cosine"),
        "ARI": adjusted_rand_score(families[known], labels[known]),
        "NMI": normalized_mutual_info_score(families[known], labels[known]),
        "homogeneity": homogeneity, "completeness": completeness,
        "purity": purity(labels[known], families[known]),
    }

# Pick k (the point farthest from the flat line)
def elbow_k(sweep):
    """Take the point farthest from the straight line first to last."""
    x = (sweep["k"] - sweep["k"].min()) / (sweep["k"].max() - sweep["k"].min())
    y = (sweep["davies_bouldin"] - sweep["davies_bouldin"].min()) / np.ptp(sweep["davies_bouldin"])
    return int(sweep["k"].iloc[np.argmax(np.abs(y - (y.iloc[0] + (y.iloc[-1] - y.iloc[0]) * x)))])