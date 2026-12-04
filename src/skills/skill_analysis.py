import json
from pathlib import Path
from paths import PROJECT_ROOT

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori
from scipy import sparse

DATA_PATH = PROJECT_ROOT / "data" / "train_jobs.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "skill_analysis"
MIN_SUPPORT = 0.01
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.5
MAX_ITEMSET_SIZE = 5


def skill_matrix(jobs):
    """Builds a binary job–skill matrix from the skill lists."""
    skills = np.array(sorted({skill for job_skills in jobs["skills_list"] for skill in job_skills}))
    column_index = {skill: index for index, skill in enumerate(skills)}
    rows = []
    columns = []

    for row, job_skills in enumerate(jobs["skills_list"]):
        # Treat a skill as present or absent. This also protects downstream
        # co-occurrence counts if an alternative input has duplicate labels.
        for skill in set(job_skills):
            rows.append(row)
            columns.append(column_index[skill])

    matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.uint32), (rows, columns)),
        shape=(len(jobs), len(skills)),
    )
    counts = np.asarray(matrix.sum(axis=0)).ravel().astype(int)
    return matrix, skills, counts


def frequent_itemsets(matrix, skills, min_support=MIN_SUPPORT, max_len=MAX_ITEMSET_SIZE):
    """Mine Apriori itemsets after removing infrequent skill columns."""
    counts = np.asarray(matrix.sum(axis=0)).ravel()
    frequent = counts >= np.ceil(min_support * matrix.shape[0])
    if not frequent.any():
        return pd.DataFrame(columns=["support", "itemsets", "length"])

    transactions = pd.DataFrame(
        matrix[:, frequent].toarray().astype(bool),
        columns=skills[frequent],
    )
    itemsets = apriori(
        transactions,
        min_support=min_support,
        max_len=max_len,
        use_colnames=True,
        low_memory=True,
    )
    itemsets["length"] = itemsets["itemsets"].map(len)
    return itemsets


def find_association_rules(itemsets):
    """Generates single skill rules and calculates confidence and lift."""
    columns = ["antecedents", "consequents", "support", "confidence", "lift"]
    supports = dict(zip(itemsets["itemsets"], itemsets["support"]))
    rows = []

    for skill_set, joint_support in supports.items():
        if len(skill_set) < 2:
            continue
        for skill in sorted(skill_set):
            consequent = frozenset({skill})
            antecedent = skill_set - consequent
            confidence = joint_support / supports[antecedent]
            lift = confidence / supports[consequent]
            if confidence >= MIN_CONFIDENCE and lift >= MIN_LIFT:
                rows.append({
                    "antecedents": antecedent,
                    "consequents": consequent,
                    "support": joint_support,
                    "confidence": confidence,
                    "lift": lift,
                })

    rules = pd.DataFrame(rows, columns=columns)
    return rules.sort_values(["confidence", "lift", "support"], ascending=False)


def save_figure(folder, filename):
    plt.tight_layout()
    plt.savefig(folder / filename, bbox_inches="tight")
    plt.close()


def plot_skill_frequency(jobs, skills, counts, folder):
    frequency = pd.DataFrame({
        "skill": skills,
        "jobs_count": counts,
        "support": counts / len(jobs),
    }).sort_values("jobs_count", ascending=False)
    frequency.to_csv(folder / "skill_frequency.csv", index=False)

    top = frequency.head(10).sort_values("jobs_count")
    plt.figure(figsize=(8, 7))
    plt.barh(top["skill"], top["jobs_count"])
    plt.xlabel("Training jobs mentioning the skill")
    save_figure(folder, "top_skills.pdf")
    return frequency


def plot_skills_per_job(jobs, folder):
    plt.figure(figsize=(7, 4))
    plt.hist(jobs["skills_list"].map(len), bins=40)
    plt.xlabel("Distinct skills per job")
    plt.ylabel("Training jobs")
    save_figure(folder, "skills_per_job.pdf")


def plot_frequent_itemsets(itemsets, folder):
    top = itemsets[itemsets["length"] >= 2].nlargest(10, "support")
    top = top.sort_values("support")
    if top.empty:
        return
    labels = top["itemsets"].map(lambda values: ", ".join(sorted(values)))
    plt.figure(figsize=(9, 6))
    plt.barh(labels, top["support"])
    plt.xlabel("Training support")
    save_figure(folder, "frequent_skill_itemsets.pdf")


def plot_rule_quality(rules, folder):
    if rules.empty:
        return
    plt.figure(figsize=(7, 4))
    points = plt.scatter(rules["support"], rules["confidence"], c=rules["lift"], s=15)
    plt.xlabel("Joint support")
    plt.ylabel("Confidence")
    plt.colorbar(points, label="Lift")
    save_figure(folder, "association_rule_quality.pdf")


def plot_top_rules(rules, folder):
    """Save the ten pair rules with the highest confidence as a CSV and PDF table."""
    top = rules[rules["antecedents"].map(len) == 1].nlargest(10, "confidence").copy()
    if top.empty:
        return top
    for column in ("antecedents", "consequents"):
        top[column] = top[column].map(lambda values: ", ".join(sorted(values)))
    top[["support", "confidence"]] *= 100
    top = top.rename(columns={
        "antecedents": "Known skill", "consequents": "Suggested skill",
        "support": "Support (%)", "confidence": "Confidence (%)", "lift": "Lift",
    }).round(2)
    top.to_csv(folder / "top_pair_rules.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis("off")
    ax.set_title("Top 10 pair rules by confidence (after threshold filtering)")
    table = ax.table(cellText=top.values, colLabels=top.columns, loc="center",
                     colWidths=[0.28, 0.28, 0.14, 0.18, 0.12])
    save_figure(folder, "top_pair_rules.pdf")
    return top


def analyze_support_sensitivity(matrix, skills, folder):
    """Compare skill and pair counts at different support thresholds (max_len=2)."""
    rows = []
    for support in (0.005, 0.01, 0.02, 0.03, 0.05):
        itemsets = frequent_itemsets(matrix, skills, support, max_len=2)
        rows.append({
            "min_support": support,
            "singletons": int((itemsets["length"] == 1).sum()),
            "pairs": int((itemsets["length"] == 2).sum()),
        })
    results = pd.DataFrame(rows)
    results.to_csv(folder / "support_sensitivity.csv", index=False)

    plt.figure(figsize=(6, 4))
    plt.plot(results["min_support"], results["singletons"], marker="o", label="Frequent skills")
    plt.plot(results["min_support"], results["pairs"], marker="o", label="Frequent pairs")
    plt.xlabel("Minimum support")
    plt.ylabel("Count")
    plt.legend()
    save_figure(folder, "support_sensitivity.pdf")
    return results


def save_association_results(itemsets, rules, folder):
    for table, filename, columns in (
        (itemsets, "frequent_itemsets.csv", ["itemsets"]),
        (rules, "association_rules.csv", ["antecedents", "consequents"]),
    ):
        output = table.copy()
        for column in columns:
            output[column] = output[column].map(lambda values: json.dumps(sorted(values)))
        output.to_csv(folder / filename, index=False)


def run_analysis(data_path: Path, output_dir: Path):
    """Analyze training skills and return results while exporting tables and figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(data_path)
    jobs["skills_list"] = jobs["job_skills"].str.split(", ")
    matrix, skills, counts = skill_matrix(jobs)

    itemsets = frequent_itemsets(matrix, skills)
    rules = find_association_rules(itemsets)
    save_association_results(itemsets, rules, output_dir)

    # Plot
    frequency = plot_skill_frequency(jobs, skills, counts, output_dir)
    plot_skills_per_job(jobs, output_dir)
    plot_frequent_itemsets(itemsets, output_dir)
    plot_rule_quality(rules, output_dir)
    top_pair_rules = plot_top_rules(rules, output_dir)
    support_sensitivity = analyze_support_sensitivity(matrix, skills, output_dir)

    print(f"Training jobs: {len(jobs):,}; distinct skills: {len(skills):,}")
    print(f"Itemsets: {len(itemsets):,}; rules: {len(rules):,}")
    print(f"Analysis saved in {output_dir}")
    return {
        "skill_frequency": frequency,
        "association_rules": rules,
        "support_sensitivity": support_sensitivity,
        "top_pair_rules": top_pair_rules,
    }


if __name__ == "__main__":
    run_analysis(DATA_PATH, OUTPUT_PATH)
