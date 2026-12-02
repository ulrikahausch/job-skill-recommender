"""Web dashboard: run `python dashboard.py` and open http://localhost:8000."""

import json
import os
from functools import lru_cache
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from paths import PROJECT_ROOT
from src.jobs.job_analysis import SIMILARITY_THRESHOLD
from src.jobs.job_clustering_analysis import select_cluster_count
from src.skills.skill_recommender import (
    MODEL_PATH, TRAIN_DATA_PATH, TOP_N, SkillRecommender, parse_user_skills, rank_scores, train_model,
)

TFIDF_NEIGHBORS = 50  # Neighborhood used by the report’s skill recommendation experiment.

WEB_PATH = PROJECT_ROOT / "web"
EVALUATION_PATH = PROJECT_ROOT / "results" / "skill_recommender"
RESEARCH_PATH = EVALUATION_PATH.parent
JOB_TITLE_MODEL = MODEL_PATH / "job_titles.joblib"

# (label, report method names, Lecture or Outside as in the report, idea)
METHOD_INFO = {
    "rules": ("Association rules", "Association Rules, Apriori Algorithm", "Lecture",
              "Uses rules about which skills appear together in postings, ranked by confidence."),
    "tfidf": ("TF-IDF similarity", "TF-IDF, Cosine Similarity", "Outside",
              "Finds the most similar job postings and ranks the skills they ask for."),
    "svd": ("SVD similarity", "Truncated SVD, Cosine Similarity", "Outside",
            "Compares postings after reducing their skill vectors with Truncated SVD."),
    "kmeans": ("K-Means job clusters", "K-Means Clustering", "Lecture",
               "Ranks skills by how often they appear in the closest job cluster."),
    "louvain": ("Louvain communities", "Louvain Algorithm", "Lecture",
                "Groups skills by optimizing Modularity and ranks skills in the communities that match your profile."),
}
EXAMPLES = {
    "Data analyst": ["python", "sql", "pandas", "tableau"],
    "Web developer": ["javascript", "react", "html", "css"],
    "Cloud / DevOps": ["aws", "docker", "kubernetes", "linux"],
    "Java backend": ["java", "spring boot", "sql"],
}

SkillName = Annotated[str, Field(max_length=80)]


class SkillProfile(BaseModel):
    skills: list[SkillName] = Field(max_length=30)


class ComparisonQuery(SkillProfile):
    n: int = Field(8, ge=1, le=20)


def load_model():
    if (MODEL_PATH / "model.json").exists():
        return SkillRecommender.load()
    if TRAIN_DATA_PATH.exists():
        return train_model()
    raise SystemExit("No model found. Run `python -m src.preprocessing` and "
                     "`python -m src.skills.skill_analysis` first.")


def load_benchmark():
    metrics_file = EVALUATION_PATH / "evaluation_metrics.csv"
    summary_file = EVALUATION_PATH / "evaluation_summary.json"
    if not (metrics_file.exists() and summary_file.exists()):
        return {}, None
    summary = json.loads(summary_file.read_text())
    benchmark = {row.method: {"precision": row.precision_at_k, "recall": row.recall_at_k,
                              "hit_rate": row.hit_rate_at_k}
                 for row in pd.read_csv(metrics_file).itertuples() if row.method in METHOD_INFO}
    note = (f"We set aside {summary['queries']:,} job postings for testing. For each posting, "
            f"we hid about {summary['mask_fraction']:.0%} of its skills and checked the first "
            f"{summary['k']} suggestions for matches. We used random seed {summary['seed']}.")
    return benchmark, note


model = load_model()
BENCHMARK, BENCHMARK_NOTE = load_benchmark()
picker_skills = [model.skills[i] for i in np.argsort(-model.counts, kind="stable")
                 if len(model.skills[i]) <= 80]
app = FastAPI(title="Job and skill recommender")


def unknown_skills(skills):
    return [skill for skill in parse_user_skills(skills) if skill not in model.lookup]


@lru_cache(maxsize=1)
def load_job_title_model():
    if JOB_TITLE_MODEL.is_file():
        return joblib.load(JOB_TITLE_MODEL)
    return None


def related_roles(skills):
    recommender = load_job_title_model()
    if recommender is None:
        return []
    skill_model = recommender.skill_model
    roles = []
    for row in recommender.recommend(skills).itertuples():
        if row.fit <= 0:
            continue

        cluster_shares = skill_model.share[row.cluster]
        suggestions = []
        for skill in row.skills_to_learn.split(", "):
            if skill:
                share = float(cluster_shares[skill_model.index[skill]])
                if share > 0:
                    suggestions.append({"skill": skill, "share": share})

        roles.append({
            "name": row.family,
            "fit": row.fit,
            "size": row.jobs_in_cluster,
            "family_share": row.family_share,
            "titles": row.top_titles.split("; "),
            "learn": suggestions,
        })
    return roles


@app.get("/")
def index():
    return FileResponse(WEB_PATH / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/skills")
def search_skills(q: Annotated[str, Field(max_length=80)] = "", limit: Annotated[int, Field(ge=1, le=100)] = 30):
    q = " ".join(q.casefold().split())
    if not q:
        return picker_skills[:limit]
    matches = [q] if q in model.lookup else []
    for prefix in (True, False):
        for skill in picker_skills:
            if len(matches) == limit:
                return matches
            if skill != q and q in skill and skill.startswith(q) == prefix:
                matches.append(skill)
    return matches


@app.get("/api/examples")
def examples():
    return {name: [skill for skill in skills if skill in model.lookup] for name, skills in EXAMPLES.items()}


@app.get("/api/stats")
def stats():
    communities = model.groups["communities"]
    frequent = np.argsort(-model.counts)[:10]
    job_titles = load_job_title_model()
    return {"jobs": len(model.jobs), "roles": len(job_titles.sizes) if job_titles is not None else None,
            "communities": len(set(communities[communities >= 0].tolist())), "skills": int(model.candidates.sum()),
            "min_skill_count": int(model.config["min_skill_count"]),
            "frequent": [{"skill": model.skills[i], "jobs": int(model.counts[i])} for i in frequent]}


@app.get("/api/methods")
def methods():
    return [{"id": key, "label": label, "methods": names, "source": source, "idea": idea,
             "hit_rate": BENCHMARK.get(key, {}).get("hit_rate"), "default": key == model.default_method}
            for key, (label, names, source, idea) in METHOD_INFO.items()]


def research_table(file, columns):
    path = RESEARCH_PATH / file
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path, usecols=columns, keep_default_na=False)


def benchmark_payload():
    return {
        "benchmark": [{"method": method, "label": METHOD_INFO[method][0], **scores}
                      for method, scores in BENCHMARK.items()],
        "benchmark_note": BENCHMARK_NOTE,
    }


@app.get("/api/research")
@lru_cache(maxsize=1)
def research():
    itemsets = research_table("skill_analysis/frequent_itemsets.csv", ["support", "itemsets", "length"])
    pairs = itemsets.loc[itemsets["length"] == 2].nlargest(5, "support") if not itemsets.empty else itemsets
    rules = research_table("skill_analysis/top_pair_rules.csv",
                           ["Known skill", "Suggested skill", "Support (%)", "Confidence (%)", "Lift"])
    graph_path = RESEARCH_PATH / "graph_analysis/graph_summary.json"
    graph = json.loads(graph_path.read_text()) if graph_path.is_file() else {}
    communities = research_table("graph_analysis/community_summary.csv", ["skills", "representative_skills"])
    validation = research_table("job_clustering/k_selection_validation.csv", ["k", "recall", "recall_sem"])
    clustering = research_table("job_clustering/method_comparison.csv",
                                ["method", "k", "davies_bouldin", "silhouette", "purity"])
    dbscan = research_table("job_clustering/dbscan.csv", ["clusters"])
    titles = research_table("job_clustering/title_recommender_evaluation.csv",
                            ["method", "metric", "mean"])
    duplicates = research_table("job_analysis/lsh_evaluation.csv",
                                ["jobs", "all_pairs", "candidate_pairs", "similar_pairs_exact", "similar_pairs_lsh", "lsh_seconds", "exact_seconds"])
    return {
        "itemset_count": int(len(itemsets)),
        "pairs": [{"skills": json.loads(row.itemsets), "support": row.support} for row in pairs.itertuples()],
        "rules": rules.head(5).to_dict("records"),
        "graph": {key: graph[key] for key in ("nodes", "edges", "communities", "modularity") if key in graph},
        "communities": communities.sort_values("skills", ascending=False).head(3).to_dict("records"),
        "chosen_k": select_cluster_count(validation) if not validation.empty else None,
        "clustering": clustering.to_dict("records"),
        "dbscan_clusters": dbscan["clusters"].tolist(),
        "titles": titles.loc[titles["metric"] == "family_acc@1"].to_dict("records"),
        "duplicates": next(iter(duplicates.to_dict("records")), None),
        "duplicate_threshold": SIMILARITY_THRESHOLD,
        **benchmark_payload(),
    }


@app.post("/api/recommend")
def recommend(query: SkillProfile):
    skills = parse_user_skills(query.skills)
    similarities = model.job_similarities(skills, "tfidf")
    nearest = rank_scores(similarities, TFIDF_NEIGHBORS)
    ranked = model.recommend_skills(skills, n=TOP_N, method="tfidf", job_indices=nearest,
                                    similarities=similarities)
    counts = np.asarray(model.binary[nearest].sum(axis=0)).ravel()
    suggestions = [
        {"skill": row.skill, "score": row.score, "matched_postings": int(counts[model.lookup[row.skill]])}
        for row in ranked.itertuples()
    ]
    return {
        "matched_postings": len(nearest),
        "min_skill_count": int(model.config["min_skill_count"]),
        "skills": suggestions,
        "roles": related_roles(query.skills),
        "unknown": unknown_skills(query.skills),
        "roles_available": load_job_title_model() is not None,
    }


@app.post("/api/compare")
def compare(query: ComparisonQuery):
    ranks = {method: model.recommend_skills(query.skills, n=query.n, method=method).skill.tolist()
             for method in METHOD_INFO}
    return {
        "ranks": ranks,
        "benchmark": BENCHMARK,
        "note": BENCHMARK_NOTE,
        "evaluation": benchmark_payload(),
        "unknown": unknown_skills(query.skills),
    }


if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
