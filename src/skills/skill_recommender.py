import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import pairwise_distances_argmin
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from paths import PROJECT_ROOT
from src.skills.skill_graph_analysis import build_skill_graph, find_skill_communities

TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "train_jobs.csv"
ANALYSIS_PATH = PROJECT_ROOT / "results" / "skill_analysis"
MODEL_PATH = PROJECT_ROOT / "data" / "skill_model"
METHODS = (
    "rules", "tfidf", "svd", "kmeans", "louvain",
)
METHOD = "tfidf"  # Fallback before the first experiment
TOP_N = 10
MIN_SKILL_COUNT = 20
SVD_COMPONENTS = 50
KMEANS_CLUSTERS = 34
PAGERANK_DAMPING = 0.85
SKILL_COLUMNS = ["skill", "score", "method", "jobs_count", "support", "explanation"]
TITLE_NOISE = (r"\b(senior|snr|sr|jr|junior|lead|principal|staff|chief|head|associate|entry level|mid level|"
               r"level|remote|hybrid|contract|i{1,3}|iv|\w*\d\w*)\b")
ACRONYMS = {"it", "ai", "ml", "ddi", "qa", "ui", "ux", "sap", "bi", "sql", "php", "aws"}
SPELLING = {"devops": "DevOps", ".net": ".NET", "dotnet": ".NET", "c#/.net": "C#/.NET"}


def parse_user_skills(value):
    """Cleans the user input; dataset skills are already cleaned by preprocessing."""
    if value is None:
        return []
    values = value.split(",") if isinstance(value, str) else value
    return sorted({" ".join(skill.casefold().split()) for skill in values if skill.strip()})


def rank_scores(scores, limit):
    indices = np.flatnonzero(scores > 0)
    return indices[np.argsort(-scores[indices], kind="stable")][:max(0, limit)]


def clean_title(title):
    """Reduce a posting title to its role, e.g. 'Senior Data Analyst (Remote)' -> 'data analyst'."""
    title = re.sub(r"\(.*?\)|\[.*?\]|[*#]", " ", str(title).casefold())
    title = re.split(r"\s[-–|/,:]\s?|[-–]\s|,|\s@\s|\bat\b|\bwith\b|\bfor\b", title)[0]
    title = re.sub(r"^[.\-–:]+\s+", "", " ".join(re.sub(TITLE_NOISE, " ", title).split())).strip(" /")
    return title if len(title.split()) >= 2 else ""


def display_title(title):
    return " ".join(SPELLING.get(word, word.upper() if word in ACRONYMS else word[:1].upper() + word[1:])
                    for word in title.split())


def load_rules(path):
    rules = pd.read_csv(path, keep_default_na=False)
    for column in ("antecedents", "consequents"):
        rules[column] = rules[column].map(lambda text: frozenset(json.loads(text)))
    return rules


def fit_job_clusters(binary, tfidf, candidates, n_clusters):
    """Groups training jobs and calculate skill demand within each cluster."""
    profiles = normalize(tfidf[:, candidates])
    model = KMeans(n_clusters=min(n_clusters, profiles.shape[0]),
                   n_init=10, random_state=1)
    labels = model.fit_predict(profiles)
    sizes = np.bincount(labels, minlength=model.n_clusters)
    frequencies = np.zeros((model.n_clusters, candidates.sum()))
    for cluster, size in enumerate(sizes):
        if size:
            frequencies[cluster] = np.asarray(binary[labels == cluster][:, candidates].sum(axis=0)).ravel() / size
    return {"cluster_centers": model.cluster_centers_,
            "cluster_frequencies": frequencies, "cluster_sizes": sizes}


def fit_skill_communities(binary, skills, counts, min_skill_count):
    """Finds Louvain communities and normalized internal connection strengths."""
    graph = build_skill_graph(binary, skills, counts, min_skill_count=min_skill_count)
    membership, _ = find_skill_communities(graph)
    lookup = {skill: index for index, skill in enumerate(skills)}
    communities = np.full(len(skills), -1, dtype=int)
    strengths = np.zeros(len(skills))
    for community, rows in membership.groupby("community"):
        nodes = rows.skill.tolist()
        indices = [lookup[skill] for skill in nodes]
        degree = dict(graph.subgraph(nodes).degree(weight="weight"))
        weights = np.array([degree[skill] for skill in nodes])
        communities[indices] = community
        if weights.max() > 0:
            strengths[indices] = weights / weights.max()
    lookup = {skill: index for index, skill in enumerate(skills)}
    rows, columns, values = [], [], []
    for first, second, data in graph.edges(data=True):
        first_index, second_index = lookup[first], lookup[second]
        rows.extend((first_index, second_index))
        columns.extend((second_index, first_index))
        values.extend((data["weight"], data["weight"]))
    adjacency = sparse.csr_matrix(
        (values, (rows, columns)), shape=(len(skills), len(skills)),
    )
    groups = {"communities": communities, "community_strengths": strengths}
    return groups, adjacency


def graph_neighbor_scores(query, adjacency):
    """Score candidates by edge strength and coverage of known skills."""
    if not query.nnz or adjacency is None:
        return np.zeros(query.shape[1])
    strengths = (query @ adjacency).toarray().ravel()
    binary_adjacency = adjacency.copy()
    binary_adjacency.data = np.ones_like(binary_adjacency.data)
    connected_inputs = (query @ binary_adjacency).toarray().ravel()
    return strengths * connected_inputs / query.nnz


def personalized_pagerank(query, adjacency, damping=PAGERANK_DAMPING,
                          tolerance=1e-10, max_iterations=100):
    """Calculate sparse Personalized PageRank seeded at the query skills."""
    if not query.nnz or adjacency is None:
        return np.zeros(query.shape[1])
    seed = query.toarray().ravel().astype(float)
    seed /= seed.sum()
    row_sums = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse_sums = np.zeros_like(row_sums, dtype=float)
    connected = row_sums > 0
    inverse_sums[connected] = 1.0 / row_sums[connected]
    transition = sparse.diags(inverse_sums) @ adjacency

    rank = seed.copy()
    for _ in range(max_iterations):
        dangling_mass = rank[~connected].sum()
        propagated = np.asarray(rank @ transition).ravel()
        updated = (1 - damping) * seed + damping * (
            propagated + dangling_mass * seed
        )
        if np.abs(updated - rank).sum() < tolerance:
            return updated
        rank = updated
    return rank


def job_match_scores(similarities, binary, idf, input_indices, similarity_weight=0.7):
    """Blend job similarity with IDF-weighted coverage of required skills."""
    weighted_coverage = np.zeros(binary.shape[0])
    if input_indices:
        matched_weight = np.asarray(
            binary[:, input_indices] @ idf[input_indices],
        ).ravel()
        required_weight = np.asarray(binary @ idf).ravel()
        np.divide(
            matched_weight, required_weight, out=weighted_coverage,
            where=required_weight > 0,
        )
    scores = (
        similarity_weight * np.clip(similarities, 0, None)
        + (1 - similarity_weight) * weighted_coverage
    )
    return scores, weighted_coverage


def group_skill_scores(query, idf, candidates, groups, method):
    """Scores skills using the assigned job cluster or input skill communities."""
    scores = np.zeros(query.shape[1])
    if method == "kmeans":
        profile = normalize(query.multiply(idf).tocsr()[:, candidates])
        if not profile.nnz:
            return scores, "No eligible input skills for cluster matching."
        cluster = pairwise_distances_argmin(profile, groups["cluster_centers"])[0]
        scores[candidates] = groups["cluster_frequencies"][cluster]
        size = groups["cluster_sizes"][cluster]
        explanation = f"Skill demand in K-Means cluster {cluster} ({size:,} training jobs)."
    else:
        communities = groups["communities"]
        user_groups = communities[query.indices]
        user_groups = user_groups[user_groups >= 0]
        if not len(user_groups):
            return scores, "No graph communities for the input skills."
        weights = np.bincount(user_groups, minlength=communities.max() + 1) / len(user_groups)
        included = communities >= 0
        scores[included] = weights[communities[included]] * groups["community_strengths"][included]
        explanation = "Input community share × normalized internal connection strength (Louvain)."
    return scores, explanation


class SkillRecommender:
    """Stores training representations and scores additional skills."""

    def __init__(self, jobs, skills, counts, binary, tfidf, idf, rules,
                 svd_components, svd_jobs, config=None, groups=None, skill_graph=None):
        self.jobs = jobs.reset_index(drop=True)
        self.skills = np.asarray(skills)
        self.counts = np.asarray(counts)
        self.lookup = {skill: index for index, skill in enumerate(self.skills)}
        self.binary, self.tfidf, self.idf = binary, tfidf, idf
        self.rules = rules
        self.svd_components, self.svd_jobs = svd_components, svd_jobs
        self.config = config or {"min_skill_count": MIN_SKILL_COUNT}
        self.candidates = self.counts >= self.config["min_skill_count"]
        self.groups = groups or {}
        self.skill_graph = skill_graph
        self.default_method = METHOD
        self._cache = {}

    # 1. Training and storage: representations, job clusters and skill communities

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
        model = cls(jobs, encoder.classes_, counts, binary, tfidf, transformer.idf_,
                    rules, svd.components_, reduced_jobs, config)
        model.fit_groups()
        return model

    def fit_groups(self, n_clusters=KMEANS_CLUSTERS):
        self.groups = fit_job_clusters(self.binary, self.tfidf, self.candidates, n_clusters)
        skill_groups, self.skill_graph = fit_skill_communities(
            self.binary, self.skills, self.counts, self.config["min_skill_count"])
        self.groups.update(skill_groups)
        self.config["kmeans_clusters"] = len(self.groups["cluster_centers"])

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
        np.savez_compressed(folder / "groups.npz", **self.groups)
        sparse.save_npz(folder / "skill_graph.npz", self.skill_graph)
        metadata = {"schema_version": 4, "config": self.config}
        (folder / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")

    @classmethod
    def load(cls, model_dir=MODEL_PATH):
        folder = Path(model_dir)
        config = json.loads((folder / "model.json").read_text())["config"]
        frequency = pd.read_csv(folder / "skill_frequency.csv", keep_default_na=False)
        model = cls(
            pd.read_csv(folder / "jobs.csv"), frequency.skill, frequency.jobs_count,
            sparse.load_npz(folder / "binary.npz"), sparse.load_npz(folder / "tfidf.npz"),
            np.load(folder / "idf.npy", allow_pickle=False), load_rules(folder / "rules.csv"),
            np.load(folder / "svd_components.npy", allow_pickle=False),
            np.load(folder / "svd_jobs.npy", allow_pickle=False), config,
        )
        if (folder / "groups.npz").exists():
            with np.load(folder / "groups.npz", allow_pickle=False) as groups:
                model.groups = dict(groups)
            if (folder / "skill_graph.npz").exists():
                model.skill_graph = sparse.load_npz(folder / "skill_graph.npz")
            else:
                skill_groups, model.skill_graph = fit_skill_communities(
                    model.binary, model.skills, model.counts,
                    model.config["min_skill_count"],
                )
                model.groups.update(skill_groups)
                model.save(folder)
        else:
            # Add missing group models once, using the saved training jobs
            model.fit_groups()
            model.save(folder)
        return model

    # 2. Similarity methods: compare the user skills with the training postings

    def svd_similarities_batch(self, skill_profiles):
        """Compute SVD job similarities for a small batch of skill profiles."""
        if not skill_profiles:
            return np.empty((0, len(self.jobs)))
        rows, columns = [], []
        for row, profile in enumerate(skill_profiles):
            indices = [self.lookup[skill] for skill in parse_user_skills(profile)
                       if skill in self.lookup]
            rows.extend([row] * len(indices))
            columns.extend(indices)
        queries = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, columns)),
            shape=(len(skill_profiles), len(self.skills)),
        )
        weighted = normalize(queries.multiply(self.idf))
        reduced = normalize(weighted @ self.svd_components.T)
        return reduced @ self.svd_jobs.T

    def job_similarities(self, skills, method):
        """Shared cosine similarities for job matching and skill neighbor scoring."""
        indices = [self.lookup[skill] for skill in skills if skill in self.lookup]
        if not indices:
            return np.zeros(len(self.jobs))
        query = sparse.csr_matrix((np.ones(len(indices)), ([0] * len(indices), indices)),
                                  shape=(1, len(self.skills)))
        weighted = normalize(query.multiply(self.idf))
        if method == "tfidf":
            return (self.tfidf @ weighted.T).toarray().ravel()
        if method == "svd":
            reduced_user = normalize(weighted @ self.svd_components.T)
            return (self.svd_jobs @ reduced_user.T).ravel()
        raise ValueError("Choose tfidf or svd for job similarity.")

    def _row(self, skill, score, method, explanation):
        index = self.lookup[skill]
        return {"skill": skill, "score": float(score), "method": method,
                "jobs_count": int(self.counts[index]),
                "support": float(self.counts[index] / len(self.jobs)), "explanation": explanation}

    # 3. Association rules: match known skills and rank suggestions by confidence

    def _rule_results(self, skills, n, candidates):
        user = set(skills)
        matches = self.rules.loc[self.rules.antecedents.map(lambda values: values <= user)].copy()
        matches["skill"] = matches.consequents.map(lambda values: next(iter(values)))
        matches = matches[~matches.skill.isin(user) & matches.skill.isin(self.skills[candidates])]
        matches = matches.sort_values(["confidence", "lift", "support", "skill"],
                                       ascending=[False, False, False, True]).drop_duplicates("skill").head(n)
        rows = []
        for rule in matches.itertuples():
            explanation = (f"{', '.join(sorted(rule.antecedents))} -> {rule.skill}; "
                           f"confidence={rule.confidence:.3f}, lift={rule.lift:.2f}, "
                           f"joint support={rule.support:.3f}")
            rows.append(self._row(rule.skill, rule.confidence, "rules", explanation))
        return pd.DataFrame(rows, columns=SKILL_COLUMNS)

    def _graph_neighbor_results(self, skills, query, n, candidates):
        scores = graph_neighbor_scores(query, self.skill_graph)
        scores[~candidates] = 0
        input_indices = [self.lookup[skill] for skill in skills if skill in self.lookup]
        scores[input_indices] = 0
        rows = []
        for candidate in rank_scores(scores, n):
            related = sorted(
                ((self.skill_graph[index, candidate], self.skills[index])
                 for index in input_indices if self.skill_graph[index, candidate] > 0),
                reverse=True,
            )
            names = ", ".join(skill for _, skill in related[:3])
            explanation = f"Direct skill-graph connections to: {names}."
            rows.append(self._row(
                self.skills[candidate], scores[candidate], "graph_neighbors", explanation,
            ))
        return pd.DataFrame(rows, columns=SKILL_COLUMNS)

    def _pagerank_results(self, skills, query, n, candidates):
        scores = personalized_pagerank(query, self.skill_graph)
        scores[~candidates] = 0
        input_indices = [self.lookup[skill] for skill in skills if skill in self.lookup]
        scores[input_indices] = 0
        rows = []
        for candidate in rank_scores(scores, n):
            direct = sorted(
                ((self.skill_graph[index, candidate], self.skills[index])
                 for index in input_indices if self.skill_graph[index, candidate] > 0),
                reverse=True,
            )
            if direct:
                names = ", ".join(skill for _, skill in direct[:3])
                explanation = f"Personalized PageRank; direct connections to: {names}."
            else:
                explanation = "Personalized PageRank through multi-step skill connections."
            rows.append(self._row(
                self.skills[candidate], scores[candidate], "pagerank", explanation,
            ))
        return pd.DataFrame(rows, columns=SKILL_COLUMNS)

    # 3b. Dashboard views: K-Means clusters as named roles, graph roles of skills

    def _roles(self):
        """Name each K-Means cluster by its most distinctive job title and rank its skills."""
        if "roles" not in self._cache:
            labels = pairwise_distances_argmin(normalize(self.tfidf[:, self.candidates]),
                                               self.groups["cluster_centers"])
            titles = pd.DataFrame({"title": self.jobs.job_title.map(clean_title), "cluster": labels})
            titles = titles[titles.title != ""]
            counts = titles.groupby(["cluster", "title"]).size().rename("n").reset_index()
            # Frequent in the cluster and rare elsewhere
            counts["score"] = counts.n ** 2 / counts.title.map(titles.title.value_counts())
            counts = counts.sort_values("score", ascending=False)
            names = {cluster: [display_title(t) for t in rows.title[:2]] for cluster, rows in counts.groupby("cluster")}
            frequency = self.groups["cluster_frequencies"]
            overall = self.counts[self.candidates] / len(self.jobs)
            with np.errstate(divide="ignore", invalid="ignore"):
                distinct = np.where(frequency > 0, frequency * np.log(frequency / overall), 0)
            order = np.argsort(-distinct, axis=1)
            # Several clusters can share a title, so add their most distinctive skill
            repeated = pd.Series([title[0] for title in names.values()]).value_counts()
            columns = np.flatnonzero(self.candidates)
            for cluster, title in names.items():
                if repeated[title[0]] > 1:
                    title[0] = f"{title[0]} ({self.skills[columns[order[cluster, 0]]]})"
            self._cache["roles"] = (names, order)
        return self._cache["roles"]

    def role_matches(self, user_skills, k=3, n_core=10, n_learn=5):
        """Closest K-Means job clusters, named as roles, with their core and missing skills."""
        indices = [self.lookup[skill] for skill in parse_user_skills(user_skills) if skill in self.lookup]
        if not indices or "cluster_centers" not in self.groups:
            return []
        query = sparse.csr_matrix((np.ones(len(indices)), ([0] * len(indices), indices)),
                                  shape=(1, len(self.skills)))
        profile = normalize(query.multiply(self.idf).tocsr()[:, self.candidates])
        if not profile.nnz:
            return []
        fit = np.asarray(profile @ normalize(self.groups["cluster_centers"]).T).ravel()
        names, order = self._roles()
        columns = np.flatnonzero(self.candidates)
        position = {column: p for p, column in enumerate(columns)}
        have = set(indices)
        roles = []
        for cluster in np.argsort(-fit)[:k]:
            ranked, share = order[cluster], self.groups["cluster_frequencies"][cluster]
            core = [{"skill": self.skills[columns[p]], "share": float(share[p]), "have": columns[p] in have}
                    for p in ranked[:n_core]]
            missing = [p for p in ranked if columns[p] not in have][:n_learn]
            learn = [{"skill": self.skills[columns[p]], "share": float(share[p])}
                     for p in sorted(missing, key=lambda p: -share[p])]
            yours = sorted(({"skill": self.skills[i], "share": float(share[position[i]])}
                            for i in indices if i in position), key=lambda row: -row["share"])
            title = names.get(cluster, [f"Role {cluster}"])
            roles.append({"id": int(cluster), "name": title[0], "also": title[1:], "fit": float(fit[cluster]),
                          "size": int(self.groups["cluster_sizes"][cluster]),
                          "focus": [row["skill"] for row in core[:3]],
                          "core": core, "learn": learn, "yours": yours})
        return roles

    def _graph_properties(self):
        """Community names and participation coefficient of every skill in the graph."""
        if "graph" not in self._cache:
            communities = self.groups["communities"]
            included = np.flatnonzero(communities >= 0)
            membership = sparse.csr_matrix((np.ones(len(included)), (included, communities[included])),
                                           shape=(len(self.skills), communities.max() + 1))
            to_community = (self.skill_graph @ membership).toarray()
            degree = to_community.sum(axis=1)
            participation = np.zeros(len(self.skills))
            connected = degree > 0
            participation[connected] = 1 - ((to_community[connected] / degree[connected, None]) ** 2).sum(axis=1)
            names = {}
            for community in np.unique(communities[included]):
                members = np.flatnonzero(communities == community)
                top = members[np.argsort(-self.counts[members] * self.groups["community_strengths"][members])[:3]]
                names[int(community)] = {"name": " · ".join(self.skills[top]), "size": len(members)}
            self._cache["graph"] = (names, participation)
        return self._cache["graph"]

    def graph_recommendations(self, user_skills, per_role=3, pool=400, bridge_participation=0.6):
        """Personalized PageRank candidates sorted into core, bridge and branch-out skills."""
        indices = [self.lookup[skill] for skill in parse_user_skills(user_skills) if skill in self.lookup]
        if not indices or self.skill_graph is None:
            return {"nodes": [], "edges": [], "communities": {}}
        query = sparse.csr_matrix((np.ones(len(indices)), ([0] * len(indices), indices)),
                                  shape=(1, len(self.skills)))
        scores = personalized_pagerank(query, self.skill_graph)
        scores[~self.candidates] = 0
        scores[indices] = 0
        names, participation = self._graph_properties()
        communities = self.groups["communities"]
        mine = {int(c) for c in communities[indices] if c >= 0}
        top = rank_scores(scores, pool)
        links = self.skill_graph[indices][:, top].toarray()
        picks = {"core": [], "bridge": [], "branch": []}
        for column, candidate in enumerate(top):
            linked = np.flatnonzero(links[:, column] > 0)
            linked = linked[np.argsort(-links[linked, column])]
            linked_communities = {int(communities[indices[i]]) for i in linked} & mine
            community = int(communities[candidate])
            if community not in mine:
                role = "branch"
            elif len(linked_communities) >= 2 or participation[candidate] >= bridge_participation:
                role = "bridge"
            else:
                role = "core"
            if len(picks[role]) >= per_role:
                continue
            via = [self.skills[indices[i]] for i in linked[:3]]
            area = names.get(community, {}).get("name", "an unclustered")
            if role == "core":
                why = f"In the same skill community as some of your skills ({area})."
            elif role == "bridge" and len(linked_communities) >= 2:
                ends = {}
                for i in linked:
                    ends.setdefault(int(communities[indices[i]]), self.skills[indices[i]])
                why = f"Connects skills from different groups: {' and '.join(list(ends.values())[:2])}."
            elif role == "bridge":
                why = f"Its links are spread across several skill groups (participation coefficient {participation[candidate]:.2f})."
            else:
                why = f"From another skill group ({area})."
            if role != "bridge" and via:
                why += f" It often appears with {', '.join(via)}."
            picks[role].append({"index": int(candidate), "role": role, "score": float(scores[candidate]), "why": why})
            if all(len(rows) >= per_role for rows in picks.values()):
                break
        chosen = [row for rows in picks.values() for row in rows]
        nodes = [{"skill": self.skills[i], "kind": "have", "community": int(communities[i]),
                  "jobs": int(self.counts[i])} for i in indices]
        nodes += [{"skill": self.skills[row["index"]], "kind": "learn",
                   "community": int(communities[row["index"]]), "jobs": int(self.counts[row["index"]]),
                   "role": row["role"], "score": row["score"], "why": row["why"]} for row in chosen]
        node_indices = indices + [row["index"] for row in chosen]
        weights = sparse.triu(self.skill_graph[node_indices][:, node_indices], k=1).tocoo()
        edges = [{"source": int(a), "target": int(b), "weight": float(w)}
                 for a, b, w in zip(weights.row, weights.col, weights.data) if w > 0]
        used = {node["community"] for node in nodes}
        return {"nodes": nodes, "edges": edges,
                "communities": {c: names[c] for c in sorted(used) if c in names}}

    # 4. Skill recommendations: score missing skills and return the top results

    def recommend_skills(self, user_skills, n=TOP_N, method=None, neighbors=50, *, job_indices=None,
                         similarities=None):
        """Score missing skills, optionally reusing precomputed job similarities."""
        method = method or self.default_method
        skills = parse_user_skills(user_skills)
        if not any(skill in self.lookup for skill in skills):
            return pd.DataFrame(columns=SKILL_COLUMNS)
        candidates = self.candidates.copy()
        if job_indices is not None:
            candidates &= np.asarray(self.binary[job_indices].sum(axis=0)).ravel() > 0
        if method == "rules":
            return self._rule_results(skills, n, candidates)
        if method in ("kmeans", "louvain", "graph_neighbors", "pagerank"):
            indices = [self.lookup[skill] for skill in skills if skill in self.lookup]
            query = sparse.csr_matrix((np.ones(len(indices)), ([0] * len(indices), indices)),
                                     shape=(1, len(self.skills)))
            if method == "graph_neighbors":
                return self._graph_neighbor_results(skills, query, n, candidates)
            if method == "pagerank":
                return self._pagerank_results(skills, query, n, candidates)
            scores, explanation = group_skill_scores(
                query, self.idf, self.candidates, self.groups, method,
            )
        else:
            if similarities is None:
                similarities = self.job_similarities(skills, method)
            if job_indices is None:
                nearest = rank_scores(similarities, neighbors)
            else:
                nearest = np.asarray(job_indices, dtype=int)
                nearest = nearest[similarities[nearest] > 0]
            if not len(nearest):
                return pd.DataFrame(columns=SKILL_COLUMNS)
            weights = similarities[nearest]
            scores = np.asarray(self.binary[nearest].T @ weights).ravel() / weights.sum()
            explanation = f"Similarity-weighted demand among {len(nearest)} matching jobs ({method})."
        scores[~candidates] = 0
        scores[[self.lookup[skill] for skill in skills if skill in self.lookup]] = 0
        rows = [self._row(self.skills[index], scores[index], method, explanation)
                for index in rank_scores(scores, n)]
        return pd.DataFrame(rows, columns=SKILL_COLUMNS)

    def recommend_jobs(self, user_skills, n=10, method="svd", ranking="hybrid",
                       similarity_weight=0.7, filters=None):
        """Return explained job matches with optional metadata filters."""
        skills = set(parse_user_skills(user_skills))
        similarities = self.job_similarities(skills, method)
        input_indices = [self.lookup[skill] for skill in skills if skill in self.lookup]
        hybrid_scores, weighted_coverage = job_match_scores(
            similarities, self.binary, self.idf, input_indices, similarity_weight,
        )
        if ranking not in ("hybrid", "similarity"):
            raise ValueError("Choose hybrid or similarity for job ranking.")
        scores = hybrid_scores if ranking == "hybrid" else similarities.copy()
        for column, value in (filters or {}).items():
            if value and column in self.jobs:
                matches = self.jobs[column].fillna("").astype(str).str.contains(
                    str(value), case=False, regex=False,
                )
                scores[~matches.to_numpy()] = 0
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
            matched = sorted(skills & required)
            missing = sorted(required - skills)
            coverage = len(matched) / len(required)
            explanation = (
                f"Matched {len(matched)} of {len(required)} listed skills; "
                f"weighted coverage {weighted_coverage[index]:.1%}."
            )
            rows.append({
                **{column: job[column] for column in columns},
                "score": float(scores[index]),
                "similarity_score": float(similarities[index]),
                "skill_coverage": coverage,
                "weighted_skill_coverage": float(weighted_coverage[index]),
                "matched_skills": matched,
                "missing_skills": missing,
                "explanation": explanation,
            })
            if len(rows) == n:
                break
        result_columns = columns + [
            "score", "similarity_score", "skill_coverage", "weighted_skill_coverage",
            "matched_skills", "missing_skills", "explanation",
        ]
        return pd.DataFrame(rows, columns=result_columns)

def train_model(data_path=TRAIN_DATA_PATH, analysis_dir=ANALYSIS_PATH, model_dir=MODEL_PATH):
    jobs = pd.read_csv(data_path)
    rules = load_rules(Path(analysis_dir) / "association_rules.csv")
    model = SkillRecommender.fit(jobs, rules)
    model.save(model_dir)
    return model


def main():
    # 1. Reuse the saved model or train it on the first run
    if (MODEL_PATH / "model.json").exists():
        model = SkillRecommender.load()
    else:
        model = train_model()

    # 2. Ask for the user's skills
    skills = input("Enter your skills, separated by commas: ")

    # 3. Recommend skills independently; src/recommender.py combines jobs and skills
    results = model.recommend_skills(skills)
    if results.empty:
        print("No matching skills found.")
    else:
        print(results[["skill", "score", "jobs_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
