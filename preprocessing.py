import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics.pairwise import cosine_distances

from paths import PROJECT_ROOT

SKILLS_PATH = PROJECT_ROOT / "data" / "job_skills.csv"
JOB_POSTINGS_PATH = PROJECT_ROOT / "data" / "linkedin_job_postings.csv"
CLEANED_JOBS_PATH = PROJECT_ROOT / "data" / "cleaned_jobs.csv"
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


def load_and_merge_jobs():
    skills = pd.read_csv(SKILLS_PATH)
    jobs = pd.read_csv(JOB_POSTINGS_PATH)
    jobs = jobs.drop(columns=["last_processed_time", "got_summary", "got_ner", "is_being_worked"])

    return skills.merge(jobs, on="job_link", how="inner")


def clean_jobs_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna(subset=["job_link", "job_title", "company", "job_skills"])

    for column in TEXT_COLUMNS:
        df[column] = df[column].astype("string").str.strip().str.lower()

    df["first_seen"] = pd.to_datetime(df["first_seen"], errors="coerce")
    df = df.dropna(subset=["first_seen"])

    return df.reset_index(drop=True)

# Narrow the 1.2mio jobs to tech related jobs using common technical job descriptions
def filter_for_tech_jobs(df: pd.DataFrame) -> pd.DataFrame:
    pattern = r"\b(?:{})\b".format("|".join(map(re.escape, TECH_JOB_TITLES)))
    df = df[df["job_title"].fillna("").str.contains(pattern, case=False, regex=True)].copy()
    print("Df size after job title filtering: ", df.shape)
    return df


def skill_tokenizer(text):
    return sorted({skill.strip() for skill in text.split(",") if skill.strip()})


def build_skill_matrix(df: pd.DataFrame):
    vectorizer = TfidfVectorizer(
        tokenizer=skill_tokenizer,
        token_pattern=None,
        lowercase=False,
        min_df=50,   # Ignore skills that appear in less than 50 jobs
        max_df=0.8,  # Drop skills that are in at least 80% of the jobs
    )
    return vectorizer.fit_transform(df["job_skills"]), vectorizer


# Select number of k clusters using the Davies Bouldin scores and the elbow criterion (lecture)
def choose_cluster_count(X, k_values=range(9, 51)) -> int:
    sample_size = min(5000, X.shape[0])
    rng = np.random.default_rng(SEED)
    sample_index = rng.choice(X.shape[0], size=sample_size, replace=False)
    X_sample = X[sample_index].toarray()

    scores = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(X)
        score = davies_bouldin_score(X_sample, labels[sample_index])
        scores.append((k, score))

    ks = np.array([k for k, _ in scores])
    db_scores = np.array([score for _, score in scores])
    x = (ks - ks.min()) / (ks.max() - ks.min())
    y = (db_scores - db_scores.min()) / (db_scores.max() - db_scores.min())
    line = y[0] + (y[-1] - y[0]) * x
    best_k = ks[np.argmax(line - y)]

    print(f"\nSelected elbow k={best_k}")

    plt.plot(ks, db_scores, marker="o")
    plt.axvline(best_k, linestyle="--", label=f"Elbow: k={best_k}")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Davies-Bouldin index")
    plt.title("Davies-Bouldin Index by Number of Clusters")
    plt.legend()
    plt.show()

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

    print("\nTop skills per cluster:")
    for cluster, top in enumerate(model.cluster_centers_.argsort()[:, -10:][:, ::-1]):
        top_skills = [skills[i] for i in top]
        label = "kept" if cluster in kept_clusters else "outlier"
        print(
            f"{cluster} ({label}, n={cluster_sizes[cluster]:,}, "
            f"distance={distances[cluster]:.3f}): "
            f"{', '.join(top_skills)}"
        )

    before = len(df)
    df = df[df["skill_cluster"].isin(kept_clusters)].copy()
    print(f"\nDropped outlier cluster jobs: {before - len(df):,}")
    print("Final df size: ", df.shape)
    return df


def main():
    merged = load_and_merge_jobs()
    cleaned = clean_jobs_dataset(merged)
    final = filter_for_tech_jobs(cleaned)
    final = filter_outlier_clusters(final)
    final.to_csv(CLEANED_JOBS_PATH, index=False)


if __name__ == "__main__":
    main()
