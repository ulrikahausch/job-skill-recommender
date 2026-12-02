import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import PROJECT_ROOT
from src.skills.skill_analysis import save_figure, skill_matrix


DATA_PATH = PROJECT_ROOT / "data" / "cleaned_jobs.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "job_analysis"
NUM_HASHES = 100
BANDS = 20  # 20 bands of 5 rows, candidates from a Jaccard of about (1/20)^(1/5) = 0.55
BAND_SETTINGS = (5, 10, 20, 25)  # Bands compared in the parameter study, rows = NUM_HASHES // bands
SIMILARITY_THRESHOLD = 0.8
SAMPLE_SIZE = 3000
EXAMPLE_TITLES = ("data scientist", "software engineer", "devops engineer")
PRIME = 2_147_483_647  # prime larger than the number of skills, used by the hash functions
CHUNK_SIZE = 100_000
EXACT_CHUNK_SIZE = 1000
SEED = 1


def minhash_signatures(matrix, num_hashes=NUM_HASHES, seed=SEED):
    """Compresses the skill set of each job into a MinHash signature."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=num_hashes)
    b = rng.integers(0, PRIME, size=num_hashes)
    skill_ids = np.arange(matrix.shape[1])
    starts = matrix.indptr[:-1]
    signatures = np.empty((matrix.shape[0], num_hashes), dtype=np.int64)

    for i in range(num_hashes):
        # h(x) = (a * x + b) mod p simulates a random permutation of the skills
        hashes = (a[i] * skill_ids + b[i]) % PRIME
        # each signature value is the smallest hash among the skills of a job
        signatures[:, i] = np.minimum.reduceat(hashes[matrix.indices], starts)
    return signatures


def lsh_candidate_pairs(signatures, bands=BANDS):
    """Splits signatures into bands, jobs sharing a bucket in any band become candidates."""
    rows = signatures.shape[1] // bands
    candidates = set()

    for band in range(bands):
        buckets = {}
        for job, values in enumerate(signatures[:, band * rows:(band + 1) * rows]):
            buckets.setdefault(values.tobytes(), []).append(job)
        for jobs in buckets.values():
            for position, first in enumerate(jobs):
                for second in jobs[position + 1:]:
                    candidates.add((first, second))
    return np.array(sorted(candidates), dtype=np.int64).reshape(-1, 2)


def jaccard_similarities(matrix, pairs):
    """Calculates the exact Jaccard similarity of each job pair."""
    sizes = matrix.getnnz(axis=1)
    shared = np.zeros(len(pairs))

    # chunks keep the row selections small when there are many pairs
    for start in range(0, len(pairs), CHUNK_SIZE):
        first = pairs[start:start + CHUNK_SIZE, 0]
        second = pairs[start:start + CHUNK_SIZE, 1]
        shared[start:start + CHUNK_SIZE] = np.asarray(
            matrix[first].multiply(matrix[second]).sum(axis=1)).ravel()

    return shared / (sizes[pairs[:, 0]] + sizes[pairs[:, 1]] - shared)


def exact_similar_pairs(matrix, threshold=SIMILARITY_THRESHOLD, chunk_size=EXACT_CHUNK_SIZE):
    """Compares every pair of jobs (brute force) in row chunks and keeps the similar ones."""
    sizes = matrix.getnnz(axis=1)
    found = []

    for start in range(0, matrix.shape[0], chunk_size):
        # matrix multiplication counts the shared skills of each job pair
        shared = (matrix[start:start + chunk_size] @ matrix.T).tocoo()
        first = shared.row + start
        once = first < shared.col  # Keep each pair only once
        first, second, counts = first[once], shared.col[once], shared.data[once]
        similar = counts / (sizes[first] + sizes[second] - counts) >= threshold
        found.append(np.column_stack([first[similar], second[similar]]))
    return np.concatenate(found).astype(np.int64)


def all_pair_similarities(matrix):
    """Calculates the Jaccard similarity of all pairs, which is only feasible for a sample."""
    shared = (matrix @ matrix.T).toarray()
    sizes = matrix.getnnz(axis=1)
    similarity = shared / (sizes[:, None] + sizes[None, :] - shared)
    first, second = np.triu_indices(matrix.shape[0], k=1)
    return np.column_stack([first, second]), similarity[first, second]


def is_in(pairs, other, n):
    """Checks which pairs also appear in other, encoding each pair as one number."""
    return np.isin(pairs[:, 0] * n + pairs[:, 1], other[:, 0] * n + other[:, 1])


def evaluate_lsh(n, pairs, similarities, exact, lsh_time, exact_time, folder):
    """Compares the LSH result with the brute force search on all jobs."""
    found = pairs[similarities >= SIMILARITY_THRESHOLD]
    evaluation = pd.DataFrame([{
        "jobs": n,
        "all_pairs": n * (n - 1) // 2,
        "candidate_pairs": len(pairs),
        "similar_pairs_exact": len(exact),
        "similar_pairs_lsh": len(found),
        "recall": is_in(exact, found, n).mean(),
        "candidate_precision": len(found) / len(pairs),
        "exact_seconds": exact_time,
        "lsh_seconds": lsh_time,
    }])
    evaluation.to_csv(folder / "lsh_evaluation.csv", index=False)
    return evaluation


def analyze_band_settings(matrix, signatures, exact, folder):
    """Compares candidates, recall and runtime for different splits of the same signatures."""
    n = matrix.shape[0]
    results = []

    for bands in BAND_SETTINGS:
        rows = NUM_HASHES // bands
        start = time.perf_counter()
        pairs = lsh_candidate_pairs(signatures, bands)
        found = pairs[jaccard_similarities(matrix, pairs) >= SIMILARITY_THRESHOLD]
        results.append({
            "bands": bands,
            "rows": rows,
            "threshold": (1 / bands) ** (1 / rows),
            "candidate_pairs": len(pairs),
            "recall": is_in(exact, found, n).mean() if len(exact) else np.nan,
            "seconds": time.perf_counter() - start,
        })

    results = pd.DataFrame(results)
    results.to_csv(folder / "band_settings.csv", index=False)

    labels = [f"{row.bands}*{row.rows}" for row in results.itertuples()]
    _, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.bar(labels, results["candidate_pairs"])
    left.set_yscale("log")
    left.set_xlabel("Bands * rows")
    left.set_ylabel("Candidate pairs")
    right.bar(labels, results["recall"])
    right.set_xlabel("Bands * rows")
    right.set_ylabel(f"Recall of pairs with Jaccard >= {SIMILARITY_THRESHOLD}")
    save_figure(folder, "band_settings.pdf")
    return results


def analyze_lsh_sample(matrix, folder, sample_size=SAMPLE_SIZE):
    """Uses a random sample, where all pairs fit in memory, to plot the LSH and MinHash behavior."""
    rng = np.random.default_rng(SEED)
    rows = rng.choice(matrix.shape[0], size=min(sample_size, matrix.shape[0]), replace=False)
    sample = matrix[rows]

    pairs, similarities = all_pair_similarities(sample)
    signatures = minhash_signatures(sample)
    is_candidate = is_in(pairs, lsh_candidate_pairs(signatures), sample.shape[0])

    plot_lsh_curve(similarities, is_candidate, folder)
    plot_minhash_estimates(pairs, similarities, signatures, folder)


def plot_lsh_curve(similarities, is_candidate, folder):
    """Compares the observed candidate rate with the theoretical S-curve."""
    rows = NUM_HASHES // BANDS
    edges = np.linspace(0, 1, 21)
    bins = np.clip(np.digitize(similarities, edges) - 1, 0, len(edges) - 2)
    observed = pd.DataFrame({"bin": bins, "candidate": is_candidate}).groupby("bin")["candidate"].mean()
    centers = (edges[:-1] + edges[1:]) / 2
    curve = np.linspace(0, 1, 200)

    plt.figure(figsize=(6, 4))
    plt.plot(curve, 1 - (1 - curve ** rows) ** BANDS, label=f"Theory (b={BANDS}, r={rows})")
    plt.scatter(centers[observed.index], observed.values, color="C1", zorder=3, label="Sample pairs")
    plt.axvline(SIMILARITY_THRESHOLD, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("Jaccard similarity of the skill sets")
    plt.ylabel("Probability of becoming a candidate")
    plt.legend()
    save_figure(folder, "lsh_s_curve.pdf")


def plot_minhash_estimates(pairs, similarities, signatures, folder, max_points=5000):
    """Shows how close the MinHash estimate is to the exact Jaccard similarity."""
    overlapping = np.flatnonzero(similarities > 0)
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(overlapping, size=min(max_points, len(overlapping)), replace=False)
    first, second = pairs[chosen, 0], pairs[chosen, 1]
    estimates = (signatures[first] == signatures[second]).mean(axis=1)

    plt.figure(figsize=(5, 5))
    plt.scatter(similarities[chosen], estimates, s=4, alpha=0.4)
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    plt.xlabel("Exact Jaccard similarity")
    plt.ylabel(f"MinHash estimate ({NUM_HASHES} hashes)")
    save_figure(folder, "minhash_estimates.pdf")


def plot_candidate_similarity(similarities, folder):
    """Plots the distribution of the exact Jaccard similarity of the candidate pairs."""
    plt.figure(figsize=(7, 4))
    plt.hist(similarities, bins=40)
    plt.axvline(SIMILARITY_THRESHOLD, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("Exact Jaccard similarity of LSH candidate pairs")
    plt.ylabel("Job pairs")
    save_figure(folder, "candidate_similarity.pdf")


def pair_table(jobs, pairs, similarities):
    """Adds title and company of both jobs to each pair."""
    first = jobs.iloc[pairs[:, 0]].reset_index(drop=True)
    second = jobs.iloc[pairs[:, 1]].reset_index(drop=True)
    return pd.DataFrame({
        "first_index": pairs[:, 0], "second_index": pairs[:, 1],
        "first_title": first["job_title"], "first_company": first["company"],
        "second_title": second["job_title"], "second_company": second["company"],
        "jaccard": similarities,
    })


def summarize_near_duplicates(jobs, table, folder):
    """Counts how many jobs have a near-duplicate and how often these are reposts."""
    similar = table[table["jaccard"] >= SIMILARITY_THRESHOLD]
    jobs_with_duplicate = len(set(similar["first_index"]) | set(similar["second_index"]))
    summary = pd.DataFrame([{
        "jobs": len(jobs),
        "similar_pairs": len(similar),
        "identical_skill_sets": int((similar["jaccard"] == 1).sum()),
        "jobs_with_near_duplicate": jobs_with_duplicate,
        "share_jobs_with_near_duplicate": jobs_with_duplicate / len(jobs),
        "share_pairs_same_company": (similar["first_company"] == similar["second_company"]).mean(),
        "share_pairs_same_title": (similar["first_title"] == similar["second_title"]).mean(),
    }])
    summary.to_csv(folder / "near_duplicate_summary.csv", index=False)

    # pairs from different companies are the interesting ones, reposts mostly share a company
    examples = similar[similar["first_company"] != similar["second_company"]]
    examples = examples.sort_values("jaccard", ascending=False).head(50)
    examples.drop(columns=["first_index", "second_index"]).to_csv(folder / "near_duplicate_examples.csv", index=False)
    return summary


def find_similar_jobs(jobs, matrix, folder, n=5):
    """Lists the most similar postings for one example job per title with the exact Jaccard similarity."""
    sizes = matrix.getnnz(axis=1)
    rows = []

    for title in EXAMPLE_TITLES:
        matching = np.flatnonzero(jobs["job_title"] == title)
        query = matching[0] # example is the same in every run
        shared = (matrix[query] @ matrix.T).toarray().ravel()
        similarity = shared / (sizes[query] + sizes - shared)
        # skip the posting itself and its near-duplicates to show different jobs
        similarity[similarity >= SIMILARITY_THRESHOLD] = 0
        for neighbour in np.argsort(-similarity, kind="stable")[:n]:
            rows.append({
                "query_title": title, "query_company": jobs.at[query, "company"],
                "neighbour_title": jobs.at[neighbour, "job_title"],
                "neighbour_company": jobs.at[neighbour, "company"],
                "jaccard": similarity[neighbour],
            })

    similar_jobs = pd.DataFrame(rows)
    similar_jobs.to_csv(folder / "similar_jobs.csv", index=False)
    return similar_jobs


def run_analysis(data_path: Path, output_dir: Path):
    """Finds similar and near-duplicate jobs with MinHash and LSH, saves tables and figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(data_path).reset_index(drop=True)
    jobs["skills_list"] = jobs["job_skills"].str.split(", ")
    matrix, skills, _ = skill_matrix(jobs)

    # run LSH on all jobs and verify the candidates with the exact Jaccard similarity
    start = time.perf_counter()
    signatures = minhash_signatures(matrix)
    pairs = lsh_candidate_pairs(signatures)
    similarities = jaccard_similarities(matrix, pairs)
    lsh_time = time.perf_counter() - start

    # check LSH against the brute force search over all pairs
    start = time.perf_counter()
    exact = exact_similar_pairs(matrix)
    exact_time = time.perf_counter() - start
    evaluation = evaluate_lsh(matrix.shape[0], pairs, similarities, exact, lsh_time, exact_time, output_dir)
    band_settings = analyze_band_settings(matrix, signatures, exact, output_dir)
    analyze_lsh_sample(matrix, output_dir)

    table = pair_table(jobs, pairs, similarities)
    plot_candidate_similarity(similarities, output_dir)
    summary = summarize_near_duplicates(jobs, table, output_dir)
    find_similar_jobs(jobs, matrix, output_dir)

    print(f"Tech jobs: {len(jobs):,}; distinct skills: {len(skills):,}")
    print(band_settings.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Recall: {evaluation.at[0, 'recall']:.1%}; exact {evaluation.at[0, 'exact_seconds']:.1f}s vs LSH {lsh_time:.1f}s")
    print(f"Candidate pairs: {len(pairs):,}; near-duplicate pairs: {summary.at[0, 'similar_pairs']:,}")
    print(f"Jobs with a near-duplicate: {summary.at[0, 'share_jobs_with_near_duplicate']:.1%}")
    print(f"Analysis saved in {output_dir}")


def sample_evaluation(data_path=DATA_PATH, output_dir=OUTPUT_PATH):
    """Check MinHash/LSH against exact matches on the reproducible training sample."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(data_path, usecols=["job_skills"]).dropna()
    jobs = jobs.sample(n=min(SAMPLE_SIZE, len(jobs)), random_state=SEED)
    jobs["skills_list"] = jobs["job_skills"].str.split(", ")
    matrix, _, _ = skill_matrix(jobs)
    start = time.perf_counter()
    pairs = lsh_candidate_pairs(minhash_signatures(matrix))
    similarities = jaccard_similarities(matrix, pairs)
    return evaluate_lsh(matrix, pairs, similarities, time.perf_counter() - start, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-evaluation", action="store_true", help="Evaluate on the training sample only.")
    if parser.parse_args().sample_evaluation:
        print(sample_evaluation(output_dir=OUTPUT_PATH / "sample").to_string(index=False))
    else:
        run_analysis(DATA_PATH, OUTPUT_PATH)
