"""Train and recommend skills using association rules, Jaccard, TF-IDF and SVD."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from paths import PROJECT_ROOT

TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "train_jobs.csv"
ANALYSIS_PATH = PROJECT_ROOT / "results" / "skill_analysis"
MODEL_PATH = PROJECT_ROOT / "data" / "skill_model"
METHODS = ("rules", "jaccard", "tfidf", "svd")
METHOD = "tfidf"
TOP_N = 10
SHOW_JOBS = False
MIN_SKILL_COUNT = 20
SVD_COMPONENTS = 50
SKILL_COLUMNS = ["skill", "score", "method", "jobs_count", "support", "explanation"]


def parse_user_skills(value):
    """Clean new user input; dataset skills are already cleaned by preprocessing."""
    if value is None:
        return []
    values = value.split(",") if isinstance(value, str) else value
    return sorted({" ".join(skill.casefold().split()) for skill in values if skill.strip()})


def rank_scores(scores, limit):
    indices = np.flatnonzero(scores > 0)
    return indices[np.argsort(-scores[indices], kind="stable")][:limit]


def load_rules(path):
    rules = pd.read_csv(path, keep_default_na=False)
    for column in ("antecedents", "consequents"):
        rules[column] = rules[column].map(lambda text: frozenset(json.loads(text)))
    return rules


class SkillRecommender:
    """Load once and call recommend_skills() for each terminal or dashboard user."""

    def __init__(self, jobs, skills, counts, binary, tfidf, idf, rules,
                 svd_components, svd_jobs, config=None):
        self.jobs = jobs.reset_index(drop=True)
        self.skills = np.asarray(skills)
        self.counts = np.asarray(counts)
        self.lookup = {skill: index for index, skill in enumerate(self.skills)}
        self.binary, self.tfidf, self.idf = binary, tfidf, idf
        self.rules = rules
        self.svd_components, self.svd_jobs = svd_components, svd_jobs
        self.config = config or {"min_skill_count": MIN_SKILL_COUNT}
        self.job_sizes = np.asarray(binary.sum(axis=1)).ravel()
        self.candidates = self.counts >= self.config["min_skill_count"]

    # 1. Training and storage: binary skills -> TF-IDF -> truncated SVD

    @classmethod
    def fit(cls, jobs, rules, min_skill_count=MIN_SKILL_COUNT, svd_components=SVD_COMPONENTS):
        encoder = MultiLabelBinarizer(sparse_output=True)
        binary = encoder.fit_transform(jobs["job_skills"].str.split(", ")).astype(float).tocsr()
        counts = np.asarray(binary.sum(axis=0)).ravel().astype(int)
        transformer = TfidfTransformer()
        tfidf = transformer.fit_transform(binary)
        dimensions = min(svd_components, tfidf.shape[0], tfidf.shape[1] - 1)
        svd = TruncatedSVD(n_components=dimensions, random_state=1)
        reduced_jobs = normalize(svd.fit_transform(tfidf))
        config = {"min_skill_count": min_skill_count, "svd_components": dimensions}
        return cls(jobs, encoder.classes_, counts, binary, tfidf, transformer.idf_,
                   rules, svd.components_, reduced_jobs, config)

    def save(self, model_dir=MODEL_PATH):
        folder = Path(model_dir)
        folder.mkdir(parents=True, exist_ok=True)
        self.jobs.drop(columns="skills_list", errors="ignore").to_csv(folder / "jobs.csv", index=False)
        frequency = pd.DataFrame({"skill": self.skills, "jobs_count": self.counts,
                                  "support": self.counts / len(self.jobs)})
        frequency.to_csv(folder / "skill_frequency.csv", index=False)
        rules = self.rules.copy()
        for column in ("antecedents", "consequents"):
            rules[column] = rules[column].map(lambda values: json.dumps(sorted(values)))
        rules.to_csv(folder / "rules.csv", index=False)
        sparse.save_npz(folder / "binary.npz", self.binary)
        sparse.save_npz(folder / "tfidf.npz", self.tfidf)
        np.save(folder / "idf.npy", self.idf, allow_pickle=False)
        np.save(folder / "svd_components.npy", self.svd_components, allow_pickle=False)
        np.save(folder / "svd_jobs.npy", self.svd_jobs, allow_pickle=False)
        metadata = {"schema_version": 2, "config": self.config}
        (folder / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")

    @classmethod
    def load(cls, model_dir=MODEL_PATH):
        folder = Path(model_dir)
        config = json.loads((folder / "model.json").read_text())["config"]
        frequency = pd.read_csv(folder / "skill_frequency.csv", keep_default_na=False)
        return cls(
            pd.read_csv(folder / "jobs.csv"), frequency.skill, frequency.jobs_count,
            sparse.load_npz(folder / "binary.npz"), sparse.load_npz(folder / "tfidf.npz"),
            np.load(folder / "idf.npy", allow_pickle=False), load_rules(folder / "rules.csv"),
            np.load(folder / "svd_components.npy", allow_pickle=False),
            np.load(folder / "svd_jobs.npy", allow_pickle=False), config,
        )

    # 2. Similarity methods: compare the user skills with the training postings

    def _job_scores(self, skills, method):
        indices = [self.lookup[skill] for skill in skills if skill in self.lookup]
        if not indices:
            return np.zeros(len(self.jobs))
        query = sparse.csr_matrix((np.ones(len(indices)), ([0] * len(indices), indices)),
                                  shape=(1, len(self.skills)))
        if method == "jaccard":
            intersections = (self.binary @ query.T).toarray().ravel()
            unions = self.job_sizes + len(skills) - intersections
            return intersections / unions
        weighted = normalize(query.multiply(self.idf))
        if method == "tfidf":
            return (self.tfidf @ weighted.T).toarray().ravel()
        if method == "svd":
            reduced_user = normalize(weighted @ self.svd_components.T)
            return (self.svd_jobs @ reduced_user.T).ravel()
        raise ValueError("Choose jaccard, tfidf or svd for job similarity.")

    def _row(self, skill, score, method, explanation):
        index = self.lookup[skill]
        return {"skill": skill, "score": float(score), "method": method,
                "jobs_count": int(self.counts[index]),
                "support": float(self.counts[index] / len(self.jobs)), "explanation": explanation}

    # 3. Association rules: match known skills and rank suggestions by confidence

    def _rule_results(self, skills, n):
        user = set(skills)
        matches = self.rules[self.rules.antecedents.map(lambda values: values <= user)].copy()
        matches["skill"] = matches.consequents.map(lambda values: next(iter(values)))
        matches = matches[~matches.skill.isin(user) & matches.skill.isin(self.skills[self.candidates])]
        matches = matches.sort_values(["confidence", "lift", "support", "skill"],
                                       ascending=[False, False, False, True]).drop_duplicates("skill").head(n)
        rows = []
        for rule in matches.itertuples():
            explanation = (f"{', '.join(sorted(rule.antecedents))} -> {rule.skill}; "
                           f"confidence={rule.confidence:.3f}, lift={rule.lift:.2f}, "
                           f"joint support={rule.support:.3f}")
            rows.append(self._row(rule.skill, rule.confidence, "rules", explanation))
        return pd.DataFrame(rows, columns=SKILL_COLUMNS)

    # 4. Skill recommendations: score missing skills and return the top results

    def recommend_skills(self, user_skills, n=TOP_N, method=METHOD, neighbors=50):
        skills = parse_user_skills(user_skills)
        if not any(skill in self.lookup for skill in skills):
            return pd.DataFrame(columns=SKILL_COLUMNS)
        if method == "rules":
            return self._rule_results(skills, n)
        similarities = self._job_scores(skills, method)
        nearest = rank_scores(similarities, neighbors)
        if not len(nearest):
            return pd.DataFrame(columns=SKILL_COLUMNS)
        weights = similarities[nearest]
        scores = np.asarray(self.binary[nearest].T @ weights).ravel() / weights.sum()
        scores[~self.candidates] = 0
        scores[[self.lookup[skill] for skill in skills if skill in self.lookup]] = 0
        explanation = f"Similarity-weighted demand among {len(nearest)} matching jobs ({method})."
        rows = [self._row(self.skills[index], scores[index], method, explanation)
                for index in rank_scores(scores, n)]
        return pd.DataFrame(rows, columns=SKILL_COLUMNS)

    def recommend_jobs(self, user_skills, n=10, method="svd"):
        """Return matching postings with their matched and missing skills."""
        skills = set(parse_user_skills(user_skills))
        scores = self._job_scores(skills, method)
        columns = [column for column in ("job_link", "job_title", "company", "job_location", "job_level", "job_type")
                   if column in self.jobs]
        rows, seen = [], set()
        for index in rank_scores(scores, len(self.jobs)):
            job = self.jobs.iloc[index]
            key = tuple(str(job.get(column, "")) for column in ("job_title", "company", "job_location"))
            if key in seen:
                continue
            seen.add(key)
            required = set(job.job_skills.split(", "))
            rows.append({**{column: job[column] for column in columns}, "score": float(scores[index]),
                         "matched_skills": sorted(skills & required), "missing_skills": sorted(required - skills),
                         "skill_coverage": len(skills & required) / len(required)})
            if len(rows) == n:
                break
        return pd.DataFrame(rows, columns=columns + ["score", "matched_skills", "missing_skills", "skill_coverage"])


def train_model(data_path=TRAIN_DATA_PATH, analysis_dir=ANALYSIS_PATH, model_dir=MODEL_PATH):
    jobs = pd.read_csv(data_path)
    rules = load_rules(Path(analysis_dir) / "association_rules.csv")
    model = SkillRecommender.fit(jobs, rules)
    model.save(model_dir)
    return model


# 5. Run in order: prepare the model, read user skills, then recommend.

def main():
    # 1. Reuse the saved model, or train it on the first run.
    if (MODEL_PATH / "model.json").exists():
        model = SkillRecommender.load()
    else:
        model = train_model()

    # 2. Ask for the user's skills.
    skills = input("Enter your skills, separated by commas: ")

    # 3. Recommend and display additional skills using the selected method.
    results = model.recommend_skills(skills, TOP_N, METHOD)
    if results.empty:
        print("No matching skills found.")
    else:
        print(results[["skill", "score", "jobs_count"]].to_string(index=False))
    if SHOW_JOBS:
        method = METHOD if METHOD != "rules" else "svd"
        print(model.recommend_jobs(skills, TOP_N, method).to_string(index=False))


if __name__ == "__main__":
    main()
