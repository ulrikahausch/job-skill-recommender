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
SCORE_SAMPLE = 5000           # silhouette is O(n^2), so we compute it on a sample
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

# 1st culstering methods: try k = 8,12,...,48 and score each
def sweep_kmeans(Z, families, rng):
    rows = []
    for k in K_VALUES:
        labels = KMeans(k, n_init=5, random_state=SEED).fit_predict(Z)
        rows.append(evaluate_partition(Z, labels, families, rng))
    return pd.DataFrame(rows)

# A second method to compare against k-means
def hierarchical_comparison(Z, families, kmeans_labels, k, rng):
    sample = rng.choice(len(Z), min(HIER_SAMPLE, len(Z)), replace=False)
    hier = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(Z[sample])
    scores = evaluate_partition(Z[sample], hier, families.iloc[sample].reset_index(drop=True), rng)

    # how much the two methods agree with each other
    scores["ARI_vs_kmeans"] = adjusted_rand_score(kmeans_labels[sample], hier)
    scores["NMI_vs_kmeans"] = normalized_mutual_info_score(kmeans_labels[sample], hier)
    return scores

# A third method (DBSCAN)
def run_dbscan(Z, families, rng):
    """DBSCAN needs eps - a threshold distance to consider a 'core' point."""
    sample = rng.choice(len(Z), min(DBSCAN_SAMPLE, len(Z)), replace=False)
    X, fam = Z[sample], families.iloc[sample].reset_index(drop=True)

    # measure each job’s distance to its 10th nearest neighbour
    distances = NearestNeighbors(n_neighbors=DBSCAN_MIN_SAMPLES).fit(X).kneighbors(X)[0][:, -1]
    rows = []

    # try eps at several quantiles of those distances (50%,70%,...,95%)
    for q in DBSCAN_QUANTILES:
        eps = float(np.quantile(distances, q))
        labels = DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(X)
        sizes = pd.Series(labels[labels >= 0]).value_counts()
        rows.append({"eps_quantile": q, "eps": eps, "clusters": len(sizes),
                     "noise_share": float((labels < 0).mean()),
                     "largest_cluster_share": float(sizes.iloc[0] / len(labels)) if len(sizes) else 0.0,
                     "NMI": normalized_mutual_info_score(fam, labels)})
    return pd.DataFrame(rows), np.sort(distances)

# Make clusters readable 
def cluster_summary(jobs, tfidf, vectorizer, labels):
    skills = np.array(vectorizer.get_feature_names_out())
    rows = []
    for c in sorted(set(labels)):
        members = labels == c

        # average skill profile of the cluster (TF-IDF)
        centroid = np.asarray(tfidf[members].mean(axis=0)).ravel()
        fams = jobs.loc[members, "family"].value_counts()

        rows.append({"cluster": c, "size": int(members.sum()),
                     "top_skills": ", ".join(skills[np.argsort(centroid)[::-1][:TOP_SKILLS]]),          # skill names at the 8 highest centroid values
                     "dominant_family": fams.index[0], "family_purity": fams.iloc[0] / members.sum(),   # most common family and its share
                     "top_titles": "; ".join(jobs.loc[members, "job_title"].value_counts().index[:3])}) # the 3 most common job titles
    return pd.DataFrame(rows).sort_values("size", ascending=False)


# Precompute everything the recommender needs
class ClusterSkillRecommender:
    """Given a skill list: find the closest cluster, recommend that cluster's most common missing skills."""

    def __init__(self, jobs, vectorizer, svd, tfidf, labels):
        self.skills = list(vectorizer.get_feature_names_out())
        self.index = {s: i for i, s in enumerate(self.skills)}
        self.vectorizer, self.svd = vectorizer, svd
        k = labels.max() + 1

        # job x skill, 1 if the job lists the skill
        binary = (tfidf > 0).astype(float).tocsr()

        # share[c, s] = fraction of jobs in cluster c that ask for skill s
        self.share = np.vstack([np.asarray(binary[labels == c].mean(axis=0)).ravel() for c in range(k)])

        # global popularity of skill s
        self.overall = np.asarray(binary.mean(axis=0)).ravel()

        # average TF-IDF
        centers = np.vstack([np.asarray(tfidf[labels == c].mean(axis=0)) for c in range(k)])
        self.centers = Normalizer().fit_transform(svd.transform(centers))

    # Turn a user's skill list into a vector in that same space
    def project(self, known):
        return Normalizer().fit_transform(self.svd.transform(self.vectorizer.transform([", ".join(known)]))).ravel()

    # Return the top-k skills to learn next
    def recommend(self, visible, mode="share", k=RECOMMEND_K):
        known = [s for s in visible if s in self.index]
        if mode == "popularity" or not known:
            scores = self.overall.copy()
        else:
            # cosine similarity to each cluster centre
            closeness = self.centers @ self.project(known)
            scores = self.share[np.argmax(closeness)].copy()
        for s in known:
            # never recommend what the user already has
            scores[self.index[s]] = -1
        return [self.skills[i] for i in np.argsort(scores)[::-1][:k]]

# Measure whether it works on jobs the model has never seen
def evaluate_recommender(model, test_jobs, k=RECOMMEND_K):
    rng = np.random.default_rng(SEED)
    test_jobs = test_jobs.dropna(subset=["job_skills"]).drop_duplicates("job_skills")
    results = {"cluster_share": [], "popularity": []}
    for listed in test_jobs["job_skills"].str.split(", "):
        if len(listed) < 2:
            continue
        visible, hidden = mask_skills(listed, rng)
        for name, mode in (("cluster_share", "share"), ("popularity", "popularity")):
            results[name].append(ranking_metrics(model.recommend(visible, mode, k), hidden, k))
    return pd.DataFrame({name: pd.DataFrame(rows).mean() for name, rows in results.items()}).T