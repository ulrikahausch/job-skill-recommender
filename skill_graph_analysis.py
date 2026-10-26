from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from paths import PROJECT_ROOT
from skill_analysis import save_figure, skill_matrix


DATA_PATH = PROJECT_ROOT / "data" / "train_jobs.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "graph_analysis"
MIN_SKILL_COUNT = 20
MIN_PAIR_COUNT = 5
SEED = 1


def build_skill_graph(matrix, skills, counts, min_skill_count=MIN_SKILL_COUNT,
                      min_pair_count=MIN_PAIR_COUNT):
    """Connect frequent skills that co-occur more often than chance.

    ``weight`` and ``strength`` contain normalized positive PMI, while
    ``distance`` is its inverse for algorithms that interpret weights as costs.
    """
    frequent_columns = []
    for column, count in enumerate(counts):
        if count >= min_skill_count:
            frequent_columns.append(column)

    frequent_matrix = matrix[:, frequent_columns]
    # Matrix multiplication counts the jobs containing each pair of skills.
    pair_counts = frequent_matrix.T @ frequent_matrix
    # Use only the upper triangle so each pair is included once.
    pairs = sparse.triu(pair_counts, k=1).tocoo()

    graph = nx.Graph()
    for column in frequent_columns:
        graph.add_node(skills[column], jobs_count=int(counts[column]))

    number_of_jobs = matrix.shape[0]
    for pair_index in range(len(pairs.data)):
        row = pairs.row[pair_index]
        column = pairs.col[pair_index]
        pair_count = pairs.data[pair_index]
        if pair_count < min_pair_count:
            continue

        first = frequent_columns[row]
        second = frequent_columns[column]
        pair_count = int(pair_count)
        lift = pair_count * number_of_jobs / (counts[first] * counts[second])
        if lift > 1:
            pmi = float(np.log(lift))
            pair_support = pair_count / number_of_jobs
            npmi = float(pmi / -np.log(pair_support))
            graph.add_edge(
                skills[first],
                skills[second],
                weight=npmi,
                strength=npmi,
                distance=1.0 / npmi,
                pair_count=pair_count,
                support=pair_support,
                confidence_a_to_b=pair_count / counts[first],
                confidence_b_to_a=pair_count / counts[second],
                lift=float(lift),
                pmi=pmi,
                npmi=npmi,
            )
    return graph


def find_skill_communities(graph):
    """Finds Louvain communities, isolated skills form singleton communities."""
    if graph.number_of_edges():
        communities = nx.community.louvain_communities(graph, weight="weight", seed=SEED)
        modularity = nx.community.modularity(graph, communities, weight="weight")
    else:
        communities = []
        for skill in graph.nodes:
            communities.append({skill})
        modularity = 0.0

    communities = sorted(communities, key=lambda group: (-len(group), sorted(group)))
    rows = []
    for community_id, community in enumerate(communities):
        for skill in sorted(community):
            rows.append({
                "skill": skill,
                "community": community_id,
                "jobs_count": graph.nodes[skill]["jobs_count"],
            })
    membership = pd.DataFrame(rows, columns=["skill", "community", "jobs_count"])
    return membership, float(modularity)


def analyze_communities(graph, membership, folder):
    membership.to_csv(folder / "skill_communities.csv", index=False)
    edge_attributes = [
        "pair_count", "support", "confidence_a_to_b", "confidence_b_to_a",
        "lift", "pmi", "npmi", "distance",
    ]
    edges = [
        {"skill_a": first, "skill_b": second,
         **{attribute: data[attribute] for attribute in edge_attributes}}
        for first, second, data in graph.edges(data=True)
    ]
    pd.DataFrame(edges, columns=["skill_a", "skill_b", *edge_attributes]).to_csv(
        folder / "skill_graph_edges.csv", index=False,
    )

    # Draw only the most frequent skills; fit communities on the full graph.
    drawing = graph.subgraph(membership.nlargest(70, "jobs_count")["skill"])
    if not drawing.number_of_nodes():
        return
    community_lookup = dict(zip(membership["skill"], membership["community"]))
    colors = [community_lookup[skill] for skill in drawing.nodes]
    plt.figure(figsize=(12, 9))
    nx.draw_networkx(
        drawing,
        pos=nx.spring_layout(drawing, seed=SEED),
        node_color=colors,
        cmap="tab20",
        node_size=100,
        font_size=7,
        width=0.4,
        edge_color="#bbbbbb",
    )
    plt.title("Frequent skills, colored by full-graph Louvain community")
    plt.axis("off")
    save_figure(folder, "skill_louvain_communities.pdf")


def run_graph_analysis(data_path: Path, output_dir: Path):
    """Analyzes the graph and saves tables and plot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(data_path)
    jobs["skills_list"] = jobs["job_skills"].str.split(", ")
    matrix, skills, counts = skill_matrix(jobs)

    graph = build_skill_graph(matrix, skills, counts)
    communities, modularity = find_skill_communities(graph)
    analyze_communities(graph, communities, output_dir)

    print(f"Graph nodes: {graph.number_of_nodes():,}; edges: {graph.number_of_edges():,}")
    print(f"Modularity: {modularity:.3f}; isolated skills: {nx.number_of_isolates(graph):,}")
    print(f"Graph analysis saved in {output_dir}")


if __name__ == "__main__":
    run_graph_analysis(DATA_PATH, OUTPUT_PATH)
