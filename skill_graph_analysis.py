import json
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
BETWEENNESS_SAMPLES = 200
VISUALIZATION_NODES = 70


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


def select_visualization_subgraph(graph, limit=VISUALIZATION_NODES):
    """Select connected, structurally important nodes for a readable plot."""
    connected = [node for node, degree in graph.degree() if degree > 0]
    ranked = sorted(
        connected,
        key=lambda node: (-graph.degree(node, weight="weight"), node),
    )[:limit]
    drawing = graph.subgraph(ranked).copy()
    if drawing.number_of_edges():
        cutoff = np.quantile(
            [data["weight"] for _, _, data in drawing.edges(data=True)], 0.5,
        )
        weak_edges = [
            (first, second) for first, second, data in drawing.edges(data=True)
            if data["weight"] < cutoff
        ]
        drawing.remove_edges_from(weak_edges)
        drawing.remove_nodes_from(list(nx.isolates(drawing)))
    return drawing


def draw_skill_graph(graph, membership, folder):
    """Save a report-ready overview of important connected skills."""
    drawing = select_visualization_subgraph(graph)
    if not drawing.number_of_nodes():
        return
    community_lookup = dict(zip(membership["skill"], membership["community"]))
    visible_communities = sorted({community_lookup[skill] for skill in drawing})
    color_lookup = {community: index for index, community in enumerate(visible_communities)}
    colors = [color_lookup[community_lookup[skill]] for skill in drawing]
    frequencies = np.array([graph.nodes[skill]["jobs_count"] for skill in drawing])
    node_sizes = 100 + 700 * np.log1p(frequencies) / np.log1p(frequencies.max())
    weights = np.array([data["weight"] for _, _, data in drawing.edges(data=True)])
    widths = 0.4 + 2.2 * weights / weights.max()
    positions = nx.spring_layout(drawing, seed=SEED, weight="weight")
    important = sorted(
        drawing,
        key=lambda skill: (-drawing.degree(skill, weight="weight"), skill),
    )[:30]

    plt.figure(figsize=(13, 10))
    nx.draw_networkx_edges(
        drawing, positions, width=widths, alpha=0.28, edge_color="#667085",
    )
    nx.draw_networkx_nodes(
        drawing, positions, node_color=colors, cmap="tab20", node_size=node_sizes,
        alpha=0.9, edgecolors="white", linewidths=0.5,
    )
    nx.draw_networkx_labels(
        drawing, positions, labels={skill: skill for skill in important}, font_size=7,
    )
    plt.title("Structurally important skills, colored by Louvain community")
    plt.axis("off")
    save_figure(folder, "skill_louvain_communities.pdf")


def draw_skill_ego_graph(graph, membership, folder, center="python", neighbors=25):
    """Save an explanatory neighborhood centered on one recognizable skill."""
    if center not in graph or not graph.degree(center):
        return
    strongest = sorted(
        graph[center], key=lambda skill: (-graph[center][skill]["weight"], skill),
    )[:neighbors]
    drawing = graph.subgraph([center, *strongest]).copy()
    community_lookup = dict(zip(membership["skill"], membership["community"]))
    communities = sorted({community_lookup[skill] for skill in drawing})
    color_lookup = {community: index for index, community in enumerate(communities)}
    colors = [color_lookup[community_lookup[skill]] for skill in drawing]
    sizes = [900 if skill == center else 260 for skill in drawing]
    weights = np.array([data["weight"] for _, _, data in drawing.edges(data=True)])
    widths = 0.5 + 2.5 * weights / weights.max()

    plt.figure(figsize=(11, 8))
    positions = nx.spring_layout(drawing, seed=SEED, weight="weight")
    nx.draw_networkx(
        drawing, positions, node_color=colors, cmap="tab20", node_size=sizes,
        width=widths, edge_color="#98a2b3", alpha=0.85, font_size=8,
    )
    plt.title(f"Strongest skill associations around {center}")
    plt.axis("off")
    save_figure(folder, f"skill_ego_{center.replace(' ', '_')}.pdf")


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

    draw_skill_graph(graph, membership, folder)
    draw_skill_ego_graph(graph, membership, folder)


def summarize_graph(graph, membership, modularity, configuration):
    """Return report-ready structural metrics and graph configuration."""
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    if node_count:
        component_sizes = [len(component) for component in nx.connected_components(graph)]
        degrees = np.fromiter((degree for _, degree in graph.degree()), dtype=float)
        weighted_degrees = np.fromiter(
            (degree for _, degree in graph.degree(weight="weight")), dtype=float,
        )
        average_clustering = nx.average_clustering(graph, weight="weight")
    else:
        component_sizes = []
        degrees = np.array([], dtype=float)
        weighted_degrees = np.array([], dtype=float)
        average_clustering = 0.0

    return {
        "configuration": configuration,
        "nodes": node_count,
        "edges": edge_count,
        "density": nx.density(graph) if node_count > 1 else 0.0,
        "isolates": nx.number_of_isolates(graph),
        "isolate_fraction": nx.number_of_isolates(graph) / node_count if node_count else 0.0,
        "connected_components": len(component_sizes),
        "largest_component_nodes": max(component_sizes, default=0),
        "average_degree": float(degrees.mean()) if degrees.size else 0.0,
        "average_weighted_degree": (
            float(weighted_degrees.mean()) if weighted_degrees.size else 0.0
        ),
        "transitivity": float(nx.transitivity(graph)) if node_count else 0.0,
        "average_weighted_clustering": float(average_clustering),
        "communities": int(membership["community"].nunique()) if len(membership) else 0,
        "modularity": float(modularity),
    }


def analyze_skill_nodes(graph, membership, betweenness_samples=BETWEENNESS_SAMPLES):
    """Calculate interpretable node metrics for core and bridge skills."""
    community = dict(zip(membership["skill"], membership["community"]))
    node_count = graph.number_of_nodes()
    sample_count = min(betweenness_samples, node_count)
    betweenness = nx.betweenness_centrality(
        graph,
        k=sample_count if sample_count < node_count else None,
        normalized=True,
        weight="distance",
        seed=SEED,
    ) if node_count else {}
    clustering = nx.clustering(graph, weight="weight")

    rows = []
    for skill, data in graph.nodes(data=True):
        weights_by_community = {}
        for neighbor, edge in graph[skill].items():
            neighbor_community = community[neighbor]
            weights_by_community[neighbor_community] = (
                weights_by_community.get(neighbor_community, 0.0) + edge["weight"]
            )
        weighted_degree = sum(weights_by_community.values())
        own_community = community[skill]
        within_weight = weights_by_community.get(own_community, 0.0)
        participation = 0.0
        if weighted_degree:
            participation = 1.0 - sum(
                (weight / weighted_degree) ** 2
                for weight in weights_by_community.values()
            )
        rows.append({
            "skill": skill,
            "jobs_count": data["jobs_count"],
            "community": own_community,
            "degree": graph.degree(skill),
            "weighted_degree": weighted_degree,
            "within_community_weight": within_weight,
            "external_weight": weighted_degree - within_weight,
            "clustering_coefficient": clustering[skill],
            "participation_coefficient": participation,
            "betweenness_centrality": betweenness[skill],
        })
    return pd.DataFrame(rows)


def summarize_communities(graph, skill_metrics):
    """Summarize cohesion and representative skills for each community."""
    total_weight = graph.size(weight="weight")
    rows = []
    for community_id, members in skill_metrics.groupby("community", sort=True):
        nodes = set(members["skill"])
        subgraph = graph.subgraph(nodes)
        internal_weight = subgraph.size(weight="weight")
        external_weight = float(members["external_weight"].sum())
        volume = 2 * internal_weight + external_weight
        other_volume = 2 * total_weight - volume
        denominator = min(volume, other_volume)
        conductance = external_weight / denominator if denominator > 0 else 0.0
        representatives = members.nlargest(5, "within_community_weight")["skill"]
        bridges = members.nlargest(5, "external_weight")["skill"]
        rows.append({
            "community": int(community_id),
            "skills": len(nodes),
            "total_jobs_count": int(members["jobs_count"].sum()),
            "internal_weight": float(internal_weight),
            "external_weight": external_weight,
            "density": nx.density(subgraph) if len(nodes) > 1 else 0.0,
            "conductance": conductance,
            "representative_skills": "; ".join(representatives),
            "bridge_skills": "; ".join(bridges),
        })
    return pd.DataFrame(rows)


def run_graph_analysis(data_path: Path, output_dir: Path):
    """Analyzes the graph and saves tables and plot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(data_path)
    jobs["skills_list"] = jobs["job_skills"].str.split(", ")
    matrix, skills, counts = skill_matrix(jobs)

    graph = build_skill_graph(matrix, skills, counts)
    communities, modularity = find_skill_communities(graph)
    analyze_communities(graph, communities, output_dir)
    skill_metrics = analyze_skill_nodes(graph, communities)
    skill_metrics.to_csv(output_dir / "skill_graph_metrics.csv", index=False)
    community_summary = summarize_communities(graph, skill_metrics)
    community_summary.to_csv(output_dir / "community_summary.csv", index=False)

    configuration = {
        "min_skill_count": MIN_SKILL_COUNT,
        "min_pair_count": MIN_PAIR_COUNT,
        "edge_weight": "normalized_positive_pmi",
        "louvain_resolution": 1.0,
        "seed": SEED,
        "betweenness_samples": min(BETWEENNESS_SAMPLES, graph.number_of_nodes()),
    }
    summary = summarize_graph(graph, communities, modularity, configuration)
    (output_dir / "graph_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Graph nodes: {summary['nodes']:,}; edges: {summary['edges']:,}")
    print(f"Modularity: {modularity:.3f}; isolated skills: {summary['isolates']:,}")
    print(f"Graph analysis saved in {output_dir}")


if __name__ == "__main__":
    run_graph_analysis(DATA_PATH, OUTPUT_PATH)
