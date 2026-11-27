"""Web dashboard: run `python dashboard.py` and open http://localhost:8000."""

import json
import os
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from paths import PROJECT_ROOT
from src.skills.skill_recommender import (
    METHODS, MODEL_PATH, TRAIN_DATA_PATH, SkillRecommender, parse_user_skills, train_model,
)

WEB_PATH = PROJECT_ROOT / "web"
EVALUATION_PATH = PROJECT_ROOT / "results" / "skill_recommender"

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
    "graph_neighbors": ("Graph neighbours", "Skill co-occurrence graph (NPMI)", "Additional",
                        "Ranks skills directly connected to yours in the co-occurrence graph."),
    "pagerank": ("Personalized PageRank", "Personalized PageRank", "Additional",
                 "Ranks skills reached by following links from the skills you entered."),
}
EXAMPLES = {
    "Data analyst": ["python", "sql", "pandas", "tableau"],
    "Web developer": ["javascript", "react", "html", "css"],
    "Cloud / DevOps": ["aws", "docker", "kubernetes", "linux"],
    "Java backend": ["java", "spring boot", "sql"],
}

SkillName = Annotated[str, Field(max_length=80)]
Method = Literal["rules", "tfidf", "svd", "kmeans", "louvain", "graph_neighbors", "pagerank"]


class Query(BaseModel):
    skills: list[SkillName] = Field(max_length=30)
    n: int = Field(8, ge=1, le=20)
    method: Method | None = None


def load_model():
    if (MODEL_PATH / "model.json").exists():
        return SkillRecommender.load()
    if TRAIN_DATA_PATH.exists():
        return train_model()
    raise SystemExit("No model found. Run `python preprocessing.py` and "
                     "`python -m src.skills.skill_analysis` first.")


def load_benchmark():
    """Held-out evaluation results of skill_recommendation_experiment.py, if they exist."""
    metrics_file, summary_file = EVALUATION_PATH / "evaluation_metrics.csv", EVALUATION_PATH / "evaluation_summary.json"
    if not (metrics_file.exists() and summary_file.exists()):
        return {}, None
    summary = json.loads(summary_file.read_text())
    benchmark = {row.method: {"precision": row.precision_at_k, "recall": row.recall_at_k, "hit_rate": row.hit_rate_at_k}
                 for row in pd.read_csv(metrics_file).itertuples()}
    note = (f"We set aside {summary['queries']:,} job postings for testing. For each posting, "
            f"we hid about {summary['mask_fraction']:.0%} of its skills and checked the first "
            f"{summary['k']} suggestions for matches.")
    return benchmark, note


model = load_model()
BENCHMARK, BENCHMARK_NOTE = load_benchmark()
popular = [skill for skill in sorted(model.skills[model.candidates], key=lambda s: -model.counts[model.lookup[s]])]
app = FastAPI(title="Job and skill recommender")


def unknown_skills(skills):
    """Input skills absent from the training vocabulary."""
    return [skill for skill in parse_user_skills(skills) if skill not in model.lookup]


def describe(method, row):
    """Plain-language reason for one recommended skill."""
    if method == "rules":
        antecedent = row.explanation.split(" -> ")[0]
        return (f"{row.score:.0%} of postings that list {antecedent} also list {row.skill} "
                f"(association rule confidence).")
    if method in ("tfidf", "svd"):
        return f"Weighted share of similar postings that list this skill: {row.score:.1%}. Closer matches count more."
    if method == "kmeans":
        return f"Asked for in {row.score:.0%} of the postings in your K-Means job cluster."
    if method == "louvain":
        return "Central skill in a Louvain community that your skills belong to."
    linked = row.explanation.split(": ", 1)[1].rstrip(".") if ": " in row.explanation else ""
    if method == "graph_neighbors":
        return f"Often listed together with {linked} (skill co-occurrence graph)."
    if linked:
        return f"Directly connected to {linked} in the skill graph."
    return "Connected to your skills through other skills in the graph."


@app.get("/")
def index():
    return FileResponse(WEB_PATH / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/skills")
def search_skills(q: Annotated[str, Field(max_length=80)] = "", limit: int = 12):
    q = " ".join(q.casefold().split())
    if not q:
        return popular[:limit]
    starts = [skill for skill in popular if skill.startswith(q)]
    contains = [skill for skill in popular if q in skill and not skill.startswith(q)]
    return (starts + contains)[:limit]


@app.get("/api/examples")
def examples():
    return {name: [skill for skill in skills if skill in model.lookup] for name, skills in EXAMPLES.items()}


@app.get("/api/stats")
def stats():
    communities = model.groups["communities"]
    frequent = np.argsort(-model.counts)[:10]
    return {"jobs": len(model.jobs), "roles": len(model.groups["cluster_sizes"]),
            "communities": len(set(communities[communities >= 0].tolist())), "skills": int(model.candidates.sum()),
            "min_skill_count": int(model.config["min_skill_count"]),
            "frequent": [{"skill": model.skills[i], "jobs": int(model.counts[i])} for i in frequent]}


@app.get("/api/methods")
def methods():
    return [{"id": key, "label": label, "methods": names, "source": source, "idea": idea,
             "hit_rate": BENCHMARK.get(key, {}).get("hit_rate"), "default": key == model.default_method}
            for key, (label, names, source, idea) in METHOD_INFO.items()]


@app.post("/api/recommend")
def recommend(query: Query):
    method = query.method or model.default_method
    ranked = model.recommend_skills(query.skills, n=query.n, method=method)
    return {"method": method,
            "skills": [{"skill": row.skill, "score": row.score, "jobs": int(row.jobs_count), "why": describe(method, row)}
                       for row in ranked.itertuples()],
            "roles": model.role_matches(query.skills), "graph": model.graph_recommendations(query.skills),
            "unknown": unknown_skills(query.skills),
            "stats": {"jobs": len(model.jobs), "roles": len(model.groups["cluster_sizes"])}}


@app.post("/api/compare")
def compare(query: Query):
    ranks = {method: model.recommend_skills(query.skills, n=query.n, method=method).skill.tolist()
             for method in METHODS}
    return {"ranks": ranks, "benchmark": BENCHMARK, "note": BENCHMARK_NOTE, "unknown": unknown_skills(query.skills)}


if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
