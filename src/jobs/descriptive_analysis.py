import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from paths import PROJECT_ROOT


DATA_PATH = PROJECT_ROOT / "data" / "cleaned_jobs.csv"
MIN_SKILL_FREQUENCY = 20
RANDOM_STATE = 42


def load_data():
    return pd.read_csv(DATA_PATH)


def prepare_skills(df):
    df["skills_list"] = df["job_skills"].str.split(",").apply(
        lambda x: [skill.strip() for skill in x if skill.strip()]
    )

    skills = (
        df[["job_link", "skills_list"]]
        .explode("skills_list")
        .rename(columns={"skills_list": "skill"})
        .drop_duplicates(subset=["job_link", "skill"])
        .reset_index(drop=True)
    )

    counts = skills["skill"].value_counts()
    valid = counts[counts >= MIN_SKILL_FREQUENCY].index

    return (
        skills[skills["skill"].isin(valid)].reset_index(drop=True),
        counts
    )


def create_skill_matrix(skills):
    matrix = pd.crosstab(skills["job_link"], skills["skill"])
    matrix = (matrix > 0).astype("uint8")

    X = csr_matrix(matrix.values)

    print(f"Jobs: {X.shape[0]:,}")
    print(f"Skills: {X.shape[1]:,}")
    print(f"Sparsity: {1 - X.nnz / (X.shape[0] * X.shape[1]):.2%}")

    return X, matrix.index.to_numpy(), matrix.columns.to_numpy()


def plot_skill_distribution(counts):
    counts.head(30).sort_values().plot(kind="barh")
    plt.title("Most Common Skills")
    plt.xlabel("Number of Jobs")
    plt.tight_layout()
    plt.show()


def apply_tfidf(X):
    return TfidfTransformer().fit_transform(X)


def reduce_dimensions(X, n_components=100):
    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    X_reduced = svd.fit_transform(X)

    print(f"Explained variance ({n_components} components): "
          f"{svd.explained_variance_ratio_.sum():.2%}")

    return normalize(X_reduced), svd


def test_svd_dimensions(X):
    components = [50, 100, 200, 300, 500, 750]
    results = []

    for n in components:
        svd = TruncatedSVD(n_components=n, random_state=RANDOM_STATE)
        svd.fit(X)

        variance = svd.explained_variance_ratio_.sum()
        results.append((n, variance))

        print(f"{n}: {variance:.2%}")

    results = pd.DataFrame(results, columns=["components", "variance"])

    plt.plot(results["components"], results["variance"], marker="o")
    plt.xlabel("SVD Components")
    plt.ylabel("Explained Variance")
    plt.show()

    return results


def test_clusters(X):
    results = []

    for k in range(3, 13):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)

        score = silhouette_score(
            X,
            labels,
            sample_size=min(10_000, len(X)),
            random_state=RANDOM_STATE
        )

        results.append((k, score))
        print(f"k={k}: silhouette={score:.3f}")

    results = pd.DataFrame(results, columns=["k", "silhouette"])

    plt.plot(results["k"], results["silhouette"], marker="o")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.title("K-Means Evaluation")
    plt.show()

    return results


def main():
    df = load_data()

    skills, skill_counts = prepare_skills(df)
    plot_skill_distribution(skill_counts)

    X, job_ids, skill_names = create_skill_matrix(skills)

    X_tfidf = apply_tfidf(X)

    test_svd_dimensions(X_tfidf)

    X_model, svd = reduce_dimensions(X_tfidf, n_components=300)

    test_clusters(X_model)


if __name__ == "__main__":
    main()
