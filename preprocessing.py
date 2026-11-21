import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.model_selection import train_test_split

from paths import PROJECT_ROOT

SKILLS_PATH = PROJECT_ROOT / "data" / "job_skills.csv"
JOB_POSTINGS_PATH = PROJECT_ROOT / "data" / "linkedin_job_postings.csv"

TRAIN_PATH = PROJECT_ROOT / "data" / "train_jobs.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "validation_jobs.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test_jobs.csv"
CLEANED_JOBS_PATH = PROJECT_ROOT / "data" / "cleaned_jobs.csv"
FIGURES_PATH = PROJECT_ROOT / "figures"
SEED = 1
TEXT_COLUMNS = [
    "job_title", "company", "job_location", "search_city", "search_country",
    "search_position", "job_level", "job_type", "job_skills",
]
TECH_JOB_TITLES = [
    "developer", "software", "programmer", "data", "machine learning",
    "deep learning", "artificial intelligence", "ai", "cloud", "devops",
    "database", "cyber", "security engineer", "network engineer",
    "systems engineer", "data engineer", "ai engineer",
    "systems administrator", "it", "information technology", "web",
    "frontend", "backend", "android", "ios", "python", "java",
    "full stack", "solutions architect", "it security", "encryption",
]
# Non-tech roles that pass the title filter because of words like "data", "it" or "programmer"
MANUAL_FILTERS = [
    "data entry", "data collector", "clerk", "volunteer", "tutor",
    "recruiter", "staffing", "business developer", "business development", "sales",
    "account executive", "account manager", "underwriter",
    "cnc", "computer numerical control", "machinist", "cmm", "fire and security", "fire & security",
    "fire alarm", "mechanical engineer", "mechanical systems", "electrical", "construction",
    "attorney", "counsel", "nurse", "bookkeeper", "accountant",
    "copywriter", "content writer", "content editor", "web editor", "job fair",
]


def load_and_merge_jobs():
    skills = pd.read_csv(SKILLS_PATH)
    jobs = pd.read_csv(JOB_POSTINGS_PATH)
    jobs = jobs.drop(columns=["last_processed_time", "got_summary", "got_ner", "is_being_worked"])

    return skills.merge(jobs, on="job_link", how="inner")


def clean_jobs_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates(subset=["job_link"])
    df = df.dropna(subset=["job_link", "job_title", "company", "job_skills"])

    for column in TEXT_COLUMNS:
        df[column] = df[column].astype("string").str.strip().str.lower()

    # Save unique, normalized skills so later scripts do not clean them again.
    df["job_skills"] = df["job_skills"].map(
        lambda text: ", ".join(skill_tokenizer(text))
    )
    df = df[df["job_skills"] != ""].copy()

    df["first_seen"] = pd.to_datetime(df["first_seen"], errors="coerce")
    df = df.dropna(subset=["first_seen"])

    return df.reset_index(drop=True)

# Narrow the 1.2mio jobs to tech related jobs using common technical job descriptions
def filter_for_tech_jobs(df: pd.DataFrame) -> pd.DataFrame:
    pattern = r"\b(?:{})\b".format("|".join(map(re.escape, TECH_JOB_TITLES)))
    df = df[df["job_title"].fillna("").str.contains(pattern, case=False, regex=True)].copy()
    if MANUAL_FILTERS:
        pattern = r"\b(?:{})\b".format("|".join(map(re.escape, MANUAL_FILTERS)))
        df = df[~df["job_title"].fillna("").str.contains(pattern, case=False, regex=True)].copy()
    print("Df size after job title filtering:", df.shape)
    return df


def skill_tokenizer(text):
    """Normalize raw skill labels and keep each skill once per job."""
    return sorted({
        " ".join(skill.casefold().split())
        for skill in text.split(",")
        if skill.strip()
    })


def build_skill_matrix(df: pd.DataFrame):
    vectorizer = TfidfVectorizer(
        tokenizer=skill_tokenizer,
        token_pattern=None,
        lowercase=False,
        min_df=50,   # Ignore skills that appear in less than 50 jobs
        max_df=0.8,  # Drop skills that are in at least 80% of the jobs
    )
    return vectorizer.fit_transform(df["job_skills"]), vectorizer


def assert_disjoint_splits(*splits):
    """Reject leakage through repeated links or identical skill profiles."""
    for first_index, first in enumerate(splits):
        for second in splits[first_index + 1:]:
            if set(first["job_link"]) & set(second["job_link"]):
                raise ValueError("Dataset splits contain overlapping job links.")
            if set(first["job_skills"]) & set(second["job_skills"]):
                raise ValueError("Dataset splits contain identical skill profiles.")


def plot_cluster_evaluation(ks, db_scores, silhouette_scores, best_k):
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()

    db_line = ax1.plot(
        ks,
        db_scores,
        marker="o",
        color="tab:blue",
        label="Davies-Bouldin index"
    )
    sil_line = ax2.plot(
        ks,
        silhouette_scores,
        marker="o",
        color="tab:orange",
        label="Silhouette score"
    )
    threshold_line = ax1.axvline(
        best_k,
        color="black",
        linestyle="--",
        label=f"Elbow k={best_k}"
    )

    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Davies-Bouldin index")
    ax2.set_ylabel("Silhouette score")

    lines = db_line + sil_line + [threshold_line]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="lower center", bbox_to_anchor=(0.5, 1.05), ncol=3)

    plt.tight_layout()
    FIGURES_PATH.mkdir(exist_ok=True)
    plt.savefig(FIGURES_PATH / "cluster_evaluation.pdf", bbox_inches="tight")
    plt.show()


# Select number of k clusters using Davies-Bouldin, silhouette score, and an elbow criterion (lecture)
def choose_cluster_count(X, k_values=range(9, 51)) -> int:
    sample_size = min(5000, X.shape[0])
    rng = np.random.default_rng(SEED)
    sample_index = rng.choice(X.shape[0], size=sample_size, replace=False)
    X_sample = X[sample_index].toarray()

    scores = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(X)
        sample_labels = labels[sample_index]
        db_score = davies_bouldin_score(X_sample, sample_labels)
        sil_score = silhouette_score(X_sample, sample_labels, metric="cosine")
        scores.append((k, db_score, sil_score))

    ks = np.array([k for k, _, _ in scores])
    db_scores = np.array([score for _, score, _ in scores])
    silhouette_scores = np.array([score for _, _, score in scores])
    x = (ks - ks.min()) / (ks.max() - ks.min())
    y = (db_scores - db_scores.min()) / (db_scores.max() - db_scores.min())
    line = y[0] + (y[-1] - y[0]) * x
    best_k = ks[np.argmax(line - y)]
    best_silhouette_k = ks[np.argmax(silhouette_scores)]

    print(f"\nSelected elbow k={best_k}")
    print(f"Best silhouette k={best_silhouette_k}")

    plot_cluster_evaluation(ks, db_scores, silhouette_scores, best_k)

    return int(best_k)

# Vectorize job skills with TF-IDF, cluster with K-Means (lecture) and remove outlier clusters
def filter_outlier_clusters(df: pd.DataFrame) -> pd.DataFrame:
    X, vectorizer = build_skill_matrix(df)
    k = choose_cluster_count(X)

    model = KMeans(n_clusters=k, n_init=10, random_state=SEED)

    df = df.copy()
    df["skill_cluster"] = model.fit_predict(X)
    cluster_sizes = df["skill_cluster"].value_counts().sort_index()

    skills = vectorizer.get_feature_names_out()
    global_center = np.asarray(X.mean(axis=0))
    distances = cosine_distances(model.cluster_centers_, global_center).ravel()
    q1, q3 = np.percentile(distances, [25, 75])
    threshold = q3 + 1.5 * (q3 - q1)
    kept_clusters = set(np.where(distances <= threshold)[0])

    # print("\nTop skills per cluster:")
    # for cluster, top in enumerate(model.cluster_centers_.argsort()[:, -10:][:, ::-1]):
    #     top_skills = [skills[i] for i in top]
    #     label = "kept" if cluster in kept_clusters else "outlier"
    #     print(
    #         f"{cluster} ({label}, n={cluster_sizes[cluster]:,}, "
    #         f"distance={distances[cluster]:.3f}): "
    #         f"{', '.join(top_skills)}"
    #     )

    before = len(df)
    df = df[df["skill_cluster"].isin(kept_clusters)].copy()
    print(f"\nDropped outlier clusters: {before - len(df):,}")
    print("Final df size: ", df.shape)
    return df


def main():
    merged = load_and_merge_jobs()
    cleaned = clean_jobs_dataset(merged)
    tech_jobs = filter_for_tech_jobs(cleaned)
    tech_jobs.to_csv(CLEANED_JOBS_PATH, index=False)

    development_df, test_df = train_test_split(
        tech_jobs,
        test_size=0.2,
        random_state=SEED
    )
    train_df, validation_df = train_test_split(
        development_df,
        test_size=0.2,
        random_state=SEED,
    )

    train_df = filter_outlier_clusters(train_df)

    # Repeated skill profiles are unsuitable for a strict held-out evaluation.
    train_profiles = set(train_df["job_skills"])
    validation_df = validation_df[~validation_df["job_skills"].isin(train_profiles)].copy()
    seen_profiles = train_profiles | set(validation_df["job_skills"])
    test_df = test_df[~test_df["job_skills"].isin(seen_profiles)].copy()
    assert_disjoint_splits(train_df, validation_df, test_df)

    train_df.to_csv(TRAIN_PATH, index=False)
    validation_df.to_csv(VALIDATION_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)


if __name__ == "__main__":
    main()
