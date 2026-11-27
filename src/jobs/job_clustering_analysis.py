"""Job clustering: group job postings into skill-based "job families" and judge how good the groups are."""

import itertools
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
VALIDATION_PATH = PROJECT_ROOT / "data" / "validation_jobs.csv"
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
STABILITY_SEEDS = range(10)   # k-means is run once per seed to see how much the result depends on luck
BOOTSTRAP_RESAMPLES = 2000    # number of resampled test sets used for the confidence intervals

# Reference labels: "title family". First matching rule wins, so order matters.
# This is NOT used for clustering, only to check afterwards whether the clusters make sense.
FAMILY_RULES = [
    ("other", r"\b(sales|recruit\w*|staffing|volunteer|nurse|medical|teacher|data entry)\b"),
    ("data scientist / ml", r"data scien|machine learning|\bml\b|\bai\b|nlp|deep learning|research scientist"),
    ("data engineer", r"data engineer|\betl\b|big data|data architect|data warehouse|analytics engineer|\bdba\b|database"
                      r"|data model|data steward|data govern|master data|data manag"),
    ("data / bi analyst", r"data analy|business analy|\bbi\b|business intelligence|reporting|analytics|insight"
                          r"|data/\w+ analy|web analyst"),
    ("devops / cloud / sre", r"devops|\bsre\b|reliability|cloud|infrastructure|platform engineer|site engineer"),
    ("security", r"secur|cyber|infosec|penetration|\bsoc\b"),
    ("qa / test", r"\bqa\b|quality assurance|test|sdet"),
    ("mobile", r"android|\bios\b|mobile|swift"),
    ("front end", r"front[ -]?end|\bui\b|\bux\b|web develop|react|angular"),
    ("back end / full stack", r"back[ -]?end|full[ -]?stack|java\b|python|\.net|golang|node"),
    ("management / product", r"manager|director|product owner|product|scrum|project|head of"),
    ("software engineer", r"software|developer|programmer|program (?:manager|director|lead)"),
    ("it support / sysadmin", r"support|help ?desk|desktop|technician|system admin|sysadmin|systems? administrator"
                              r"|network|systems? engineer|\bit\b|information technology"),
    ("software engineer", r"engineer"),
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
def query_metrics(model, jobs_df, modes=("share", "popularity"), k=RECOMMEND_K):
    """Hides 30% of each job's skills, asks the model for k skills, returns one row of scores PER JOB and mode."""
    rng = np.random.default_rng(SEED)
    jobs_df = jobs_df.dropna(subset=["job_skills"]).drop_duplicates("job_skills")
    results = {mode: [] for mode in modes}
    for listed in jobs_df["job_skills"].str.split(", "):
        if len(listed) < 2:
            continue
        visible, hidden = mask_skills(listed, rng)            # same hidden skills for every mode => fair comparison
        for mode in modes:
            results[mode].append(ranking_metrics(model.recommend(visible, mode, k), hidden, k))
    return {mode: pd.DataFrame(rows) for mode, rows in results.items()}


def evaluate_recommender(model, test_jobs, k=RECOMMEND_K):
    """Average scores over all jobs"""
    names = {"share": "cluster_share", "popularity": "popularity"}
    per_query = query_metrics(model, test_jobs, k=k)
    return pd.DataFrame({names[mode]: scores.mean() for mode, scores in per_query.items()}).T


def select_k_on_validation(Z, tfidf, vectorizer, svd, jobs, validation_jobs):
    """Chooses k by how well the cluster recommender works on VALIDATION jobs."""
    rows = []
    for k in K_VALUES:
        labels = KMeans(k, n_init=5, random_state=SEED).fit_predict(Z)
        model = ClusterSkillRecommender(jobs, vectorizer, svd, tfidf, labels)
        per_query = query_metrics(model, validation_jobs)
        recall = per_query["share"]["recall_at_k"]            # one recall value per validation job
        rows.append({"k": k,
                     "recall": recall.mean(), "recall_sem": recall.sem(),   # sem = standard error of the mean
                     "hit_rate": per_query["share"]["hit_rate_at_k"].mean(),
                     "precision": per_query["share"]["precision_at_k"].mean(),
                     "popularity_recall": per_query["popularity"]["recall_at_k"].mean()})
        print(f"  validation k={k}: recall@10 = {rows[-1]['recall']:.4f}")
    table = pd.DataFrame(rows)
    best = table["recall"].idxmax()
    cutoff = table.at[best, "recall"] - table.at[best, "recall_sem"]           # one-standard-error rule
    chosen = int(table.loc[table["recall"] >= cutoff, "k"].min())              # smallest k that is not clearly worse
    return table, chosen


def kmeans_stability(Z, families, k, jobs, tfidf, vectorizer, svd, test_jobs):
    """Runs k-means with several random seeds."""
    known = (families != "other").to_numpy()
    truth = families.to_numpy()[known]
    runs, rows = [], []
    for seed in STABILITY_SEEDS:
        labels = KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
        runs.append(labels)
        model = ClusterSkillRecommender(jobs, vectorizer, svd, tfidf, labels)
        scores = query_metrics(model, test_jobs, modes=("share",))["share"]
        rows.append({"seed": seed,
                     "NMI_vs_families": normalized_mutual_info_score(truth, labels[known]),
                     "purity": purity(labels[known], truth),
                     "test_hit_rate": scores["hit_rate_at_k"].mean(),
                     "test_recall": scores["recall_at_k"].mean()})
    # How similar are two runs? ARI = 1 means the same grouping (cluster numbers may differ), ~0 means unrelated.
    pairs = [{"seed_a": a, "seed_b": b,
              "ARI": adjusted_rand_score(runs[i], runs[j]), "NMI": normalized_mutual_info_score(runs[i], runs[j])}
             for (i, a), (j, b) in itertools.combinations(enumerate(STABILITY_SEEDS), 2)]
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def bootstrap_ci(values, rng, resamples=BOOTSTRAP_RESAMPLES):
    """95% interval for the mean."""
    values = np.asarray(values, dtype=float)
    means = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(resamples)])
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)

# Calculate confidence intervals based on running k-means with several random seeds
def recommender_confidence_intervals(model, test_jobs):
    rng = np.random.default_rng(SEED)
    per_query = query_metrics(model, test_jobs)
    rows = []
    for metric in ("hit_rate_at_k", "recall_at_k", "precision_at_k"):
        cluster = per_query["share"][metric].to_numpy()
        popularity = per_query["popularity"][metric].to_numpy()
        # "difference" is computed per job BEFORE resampling, so the comparison with popularity is paired
        for name, values in (("cluster_share", cluster), ("popularity", popularity), ("difference", cluster - popularity)):
            mean, low, high = bootstrap_ci(values, rng)
            rows.append({"metric": metric, "method": name, "mean": mean, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)

# --------------------------------------- Plots ------------------------------------
# L: Davies-Bouldin and 1-silhouette against k
# R: NMI and purity against k
def plot_sweep(sweep, best_k, folder):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(sweep["k"], sweep["davies_bouldin"], marker="o", label="Davies-Bouldin (lower = better)")
    ax[0].plot(sweep["k"], 1 - sweep["silhouette"], marker="s", label="1 - silhouette")
    ax[0].axvline(best_k, color="gray", linestyle="--", label=f"elbow k={best_k}")
    ax[0].set_xlabel("k"); ax[0].legend()
    ax[1].plot(sweep["k"], sweep["NMI"], marker="o", label="NMI")
    ax[1].plot(sweep["k"], sweep["purity"], marker="s", label="purity")
    ax[1].axvline(best_k, color="gray", linestyle="--")
    ax[1].set_xlabel("k"); ax[1].set_title("Agreement with title families"); ax[1].legend()
    save_figure(folder, "kmeans_sweep.pdf")

# Plot k selection on validation
def plot_k_selection(selection, elbow, chosen, folder):
    plt.figure(figsize=(7, 4))
    plt.errorbar(selection["k"], selection["recall"], yerr=selection["recall_sem"], marker="o", capsize=3,
                 label="cluster recommender (validation)")
    plt.axhline(selection["popularity_recall"].iloc[0], color="gray", linestyle=":", label="popularity baseline")
    plt.axvline(elbow, color="C1", linestyle="--", label=f"Davies-Bouldin elbow k={elbow}")
    plt.axvline(chosen, color="C2", linestyle="--", label=f"chosen k={chosen}")
    plt.xlabel("k"); plt.ylabel("Recall@10 on validation jobs"); plt.legend()
    save_figure(folder, "k_selection_validation.pdf")

# Cluster heatmap
def plot_cluster_family_heatmap(jobs, labels, folder):
    table = pd.crosstab(labels, jobs["family"], normalize="index")
    plt.figure(figsize=(9, 7))
    plt.imshow(table.values, aspect="auto", cmap="viridis")
    plt.xticks(range(table.shape[1]), table.columns, rotation=60, ha="right")
    plt.yticks(range(table.shape[0]), table.index)
    plt.xlabel("title family"); plt.ylabel("cluster"); plt.colorbar(label="share of cluster")
    save_figure(folder, "cluster_family_heatmap.pdf")

# Squeeze 100 dimensions into 2D, note: t-SNE distorts distances
def plot_job_map(Z, labels, folder):
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Z), min(MAP_SAMPLE, len(Z)), replace=False)
    xy = TSNE(2, random_state=SEED, init="pca").fit_transform(Z[idx])
    plt.figure(figsize=(7, 6))
    plt.scatter(xy[:, 0], xy[:, 1], c=labels[idx], cmap="tab20", s=6)
    plt.title("t-SNE map of jobs (colour = k-means cluster)")
    save_figure(folder, "job_map.pdf")

# Sorted 10th-neighbour distances
def plot_k_distance(distances, folder):
    plt.figure(figsize=(6, 4))
    plt.plot(distances)
    plt.xlabel("jobs, sorted"); plt.ylabel(f"distance to {DBSCAN_MIN_SAMPLES}th neighbour")
    save_figure(folder, "dbscan_k_distance.pdf")

# ----------------------------------------------------------------------------------

# Run every step in order
def run_job_clustering(train_path=TRAIN_PATH, test_path=TEST_PATH, validation_path=VALIDATION_PATH,
                       output_dir=OUTPUT_PATH):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    jobs, tfidf, vectorizer, svd, Z = build_features(load_jobs(train_path))
    families = jobs["family"]

    sweep = sweep_kmeans(Z, families, rng)

    elbow = elbow_k(sweep)                                  # kept for comparison only
    sweep.to_csv(output_dir / "kmeans_sweep.csv", index=False)

    selection, best_k = select_k_on_validation(Z, tfidf, vectorizer, svd, jobs, pd.read_csv(validation_path))
    selection.to_csv(output_dir / "k_selection_validation.csv", index=False)
    plot_sweep(sweep, elbow, output_dir)
    plot_k_selection(selection, elbow, best_k, output_dir)

    labels = KMeans(best_k, n_init=10, random_state=SEED).fit_predict(Z)
    kmeans_scores = evaluate_partition(Z, labels, families, rng)
    hier_scores = hierarchical_comparison(Z, families, labels, best_k, rng)
    pd.DataFrame([{"method": "kmeans", **kmeans_scores}, {"method": "hierarchical (sample)", **hier_scores}]) \
        .to_csv(output_dir / "method_comparison.csv", index=False)

    summary = cluster_summary(jobs, tfidf, vectorizer, labels)
    summary.to_csv(output_dir / "cluster_summary.csv", index=False)
    jobs.assign(cluster=labels)[["job_link", "job_title", "family", "cluster"]].to_csv(
        output_dir / "job_clusters.csv", index=False)
    plot_cluster_family_heatmap(jobs, labels, output_dir)
    plot_job_map(Z, labels, output_dir)

    dbscan, distances = run_dbscan(Z, families, rng)
    dbscan.to_csv(output_dir / "dbscan.csv", index=False)
    plot_k_distance(distances, output_dir)

    test_jobs = pd.read_csv(test_path)
    recommender = ClusterSkillRecommender(jobs, vectorizer, svd, tfidf, labels)
    rec = evaluate_recommender(recommender, test_jobs)
    rec.to_csv(output_dir / "recommender_evaluation.csv")

    intervals = recommender_confidence_intervals(recommender, test_jobs)
    intervals.to_csv(output_dir / "recommender_confidence_intervals.csv", index=False)
    stability, pair_scores = kmeans_stability(Z, families, best_k, jobs, tfidf, vectorizer, svd, test_jobs)
    stability.to_csv(output_dir / "kmeans_stability_runs.csv", index=False)
    pair_scores.to_csv(output_dir / "kmeans_stability_pairs.csv", index=False)

    pd.set_option("display.width", 200, "display.max_colwidth", 70)
    print(f"\nDavies-Bouldin elbow k = {elbow}; k chosen on validation recall = {best_k}")
    print("\nValidation sweep\n", selection.round(4).to_string(index=False))
    print("\nk-means:", {k: round(float(v), 3) for k, v in kmeans_scores.items()})
    print("hierarchical:", {k: round(float(v), 3) for k, v in hier_scores.items()})
    known = families[families != "other"]
    print(f"Purity if everything were one cluster: {known.value_counts(normalize=True).iloc[0]:.3f}")
    print("\nDBSCAN\n", dbscan.round(3).to_string(index=False))
    print("\nCluster summary\n", summary[["cluster", "size", "dominant_family", "family_purity", "top_skills"]].head(12).to_string(index=False))
    print("\nSkill recommender (top 10)\n", rec.round(3))
    print("\nRecommender, 95% bootstrap intervals over test jobs\n", intervals.round(3).to_string(index=False))
    print(f"\nk-means stability over {len(stability)} seeds at k={best_k}: "
          f"pairwise ARI mean {pair_scores['ARI'].mean():.3f} (min {pair_scores['ARI'].min():.3f}, "
          f"max {pair_scores['ARI'].max():.3f}); pairwise NMI mean {pair_scores['NMI'].mean():.3f}")
    print(stability.drop(columns="seed").agg(["mean", "std", "min", "max"]).round(4).to_string())
    print(f"\nSaved in {output_dir}")


if __name__ == "__main__":
    run_job_clustering()