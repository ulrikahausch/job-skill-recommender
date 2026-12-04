import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

from paths import PROJECT_ROOT
from src.skills.skill_analysis import save_figure, skill_matrix


DATA_PATH = PROJECT_ROOT / "data" / "train_jobs.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "graph_analysis"
MIN_SKILL_COUNT = 20
MIN_PAIR_COUNT = 5
SEED = 1
BETWEENNESS_SAMPLES = 25
VISUALIZATION_NODES = 70
LOUVAIN_GAIN_EPSILON = 1e-12
PAIR_COUNT_THRESHOLDS = (3, 5, 10, 20)
LOUVAIN_RESOLUTIONS = (0.75, 1.0, 1.25)
LOUVAIN_SEEDS = (1, 2)


def build_skill_graph(matrix, skills, counts, min_skill_count=MIN_SKILL_COUNT,
                      min_pair_count=MIN_PAIR_COUNT):
    """Connects frequent skills that occur together more often than chance."""
    frequent_columns = []
    for column, count in enumerate(counts):
        if count >= min_skill_count:
            frequent_columns.append(column)

    frequent_matrix = matrix[:, frequent_columns]
    # Matrix multiplication counts the jobs containing each pair of skills.
    pair_counts = frequent_matrix.T @ frequent_matrix
    # Use only the upper triangle so each pair is included once (e.g. python and sql is the same as sql and python).
    # The main diagonal is excluded as it contains the count of each single skill (e.g. python and python)
    pairs = sparse.triu(pair_counts, k=1).tocoo()

    graph = nx.Graph()
    for column in frequent_columns:
        # We add all frequent skills as nodes in the graph, each with its own jobs_count attribute that
        # counts the occurences of that skill in the job postings. Note that some nodes may be isolated:
        # this happens if the skill is frequent but it doesn't occur in any frequent pair
        graph.add_node(skills[column], jobs_count=int(counts[column]))

    number_of_jobs = matrix.shape[0]
    for pair_index in range(len(pairs.data)):
        row = pairs.row[pair_index]
        column = pairs.col[pair_index]
        pair_count = pairs.data[pair_index]
        # First filter: does the skill pair occur enough times to be considered frequent? 
        # This filters out "noise" from very rare combinations
        if pair_count < min_pair_count:
            continue

        first = frequent_columns[row]
        second = frequent_columns[column]
        # Lift compares the observed co-occurrence of two skills with the co-occurence we would
        # expect if the two skills were statistically independent -> "How 'surprising' is it to see this many occurrences?"
        # (< 1 if they occur together less often, = 1 if they occur as often as if they were independent, > 1 if they occur more often than if they were independent)
        lift = pair_count * number_of_jobs / (counts[first] * counts[second])
        # We only add edges between pairs of skills who occur more often than we would expect if they were statistically independent
        if lift > 1:
            support = pair_count / number_of_jobs
            pmi = float(np.log(lift))
            npmi = pmi / -np.log(support)
            graph.add_edge(
                skills[first],
                skills[second],
                pair_count=int(pair_count),
                support=float(support),
                confidence_a_to_b=float(pair_count / counts[first]),
                confidence_b_to_a=float(pair_count / counts[second]),
                lift=float(lift),
                pmi=pmi,
                npmi=float(npmi),
                distance=float(1 / npmi),
                weight=float(npmi),
            )
    return graph


def _louvain_local_move(graph: nx.Graph, rng: random.Random, resolution=1.0):
    """Optimize a partition on one Louvain level using local node moves."""
    nodes = list(graph.nodes)
    degree = dict(graph.degree(weight="weight"))
    total_weight = graph.size(weight="weight")

    # Each node starts in its own community.
    community_of = {node: node for node in nodes}
    community_degree = {node: degree[node] for node in nodes}

    if total_weight <= 0:
        return [{node} for node in nodes]

    while True:
        moved_in_pass = False
        rng.shuffle(nodes)

        for node in nodes:
            old_community = community_of[node]
            node_degree = degree[node]

            # Remove node from its current community while considering moves.
            community_degree[old_community] -= node_degree

            # Sum weights from this node to each neighboring community.
            # Ignore self-loops here: after aggregation they stay with their
            # super-node regardless of its community, so they do not distinguish
            # between candidate destinations.
            weight_to_community = {}
            for neighbor, edge_data in graph[node].items():
                if neighbor == node:
                    continue
                candidate = community_of[neighbor]
                edge_weight = edge_data.get("weight", 1.0)
                weight_to_community[candidate] = (
                    weight_to_community.get(candidate, 0.0) + edge_weight
                )

            # Insertion gain, up to a common positive factor, for this node.
            # Include its old community so a move is made only if it improves
            # on leaving the node where it was.
            candidates = set(weight_to_community)
            candidates.add(old_community)
            best_community = old_community
            best_gain = (
                weight_to_community.get(old_community, 0.0) / total_weight
                - resolution * node_degree * community_degree.get(old_community, 0.0)
                / (2 * total_weight * total_weight)
            )

            for candidate in candidates:
                gain = (
                    weight_to_community.get(candidate, 0.0) / total_weight
                    - resolution * node_degree * community_degree.get(candidate, 0.0)
                    / (2 * total_weight * total_weight)
                )
                if gain > best_gain + LOUVAIN_GAIN_EPSILON:
                    best_community, best_gain = candidate, gain

            community_of[node] = best_community
            community_degree[best_community] = (
                community_degree.get(best_community, 0.0) + node_degree
            )

            if best_community != old_community:
                moved_in_pass = True

        if not moved_in_pass:
            break

    grouped = {}
    for node, community in community_of.items():
        grouped.setdefault(community, set()).add(node)
    return list(grouped.values())


def _aggregate_communities(graph: nx.Graph, communities):
    """Collapse each community to a super-node, summing parallel edge weights."""
    community_index = {
        node: community_id
        for community_id, community in enumerate(communities)
        for node in community
    }
    aggregated = nx.Graph()
    aggregated.add_nodes_from(range(len(communities)))

    for u, v, data in graph.edges(data=True):
        community_u = community_index[u]
        community_v = community_index[v]
        weight = data.get("weight", 1.0)
        if aggregated.has_edge(community_u, community_v):
            aggregated[community_u][community_v]["weight"] += weight
        else:
            aggregated.add_edge(community_u, community_v, weight=weight)

    return aggregated


def find_skill_communities(graph: nx.Graph, resolution=1.0, seed=SEED):
    """Run Louvain and return its partition and resolution-adjusted modularity."""
    nodes = list(graph.nodes)
    if not nodes:
        return pd.DataFrame(columns=["skill", "community", "jobs_count"]), 0.0

    total_weight = graph.size(weight="weight")
    if total_weight <= 0:
        communities = [{node} for node in nodes]
        modularity = 0.0
    else:
        rng = random.Random(seed)
        current_graph = graph.copy()
        # Each current node tracks the original graph nodes it represents.
        members = {node: {node} for node in current_graph.nodes}

        while True:
            level_communities = _louvain_local_move(
                current_graph, rng, resolution=resolution,
            )
            if len(level_communities) == current_graph.number_of_nodes():
                break

            next_graph = _aggregate_communities(current_graph, level_communities)
            next_members = {
                community_id: set().union(
                    *(members[node] for node in level_communities[community_id])
                )
                for community_id in range(len(level_communities))
            }

            # Aggregation preserves the partition's modularity. Continue only
            # when the graph was reduced to fewer super-nodes.
            if next_graph.number_of_nodes() >= current_graph.number_of_nodes():
                break

            current_graph = next_graph
            members = next_members

        # Local moves at the last level define the final partition of original nodes.
        communities = [
            set().union(*(members[node] for node in community))
            for community in level_communities
        ]
        modularity = nx.community.modularity(
            graph, communities, weight="weight", resolution=resolution,
        )

    communities = sorted(communities, key=lambda group: (-len(group), sorted(group)))
    rows = []
    for community_id, community in enumerate(communities):
        for skill in sorted(community):
            rows.append({
                "skill": skill,
                "community": community_id,
                "jobs_count": graph.nodes[skill].get("jobs_count", 0),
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


def graph_parameter_metrics(graph, membership, modularity, pair_count):
    """Return structural metrics for one graph threshold configuration."""
    summary = summarize_graph(
        graph,
        membership,
        modularity,
        {"min_skill_count": MIN_SKILL_COUNT, "min_pair_count": pair_count},
    )
    return {
        "min_pair_count": pair_count,
        "nodes": summary["nodes"],
        "edges": summary["edges"],
        "density": summary["density"],
        "isolates": summary["isolates"],
        "isolate_fraction": summary["isolate_fraction"],
        "connected_components": summary["connected_components"],
        "largest_component_nodes": summary["largest_component_nodes"],
        "average_degree": summary["average_degree"],
        "average_weighted_degree": summary["average_weighted_degree"],
        "transitivity": summary["transitivity"],
        "average_weighted_clustering": summary["average_weighted_clustering"],
        "communities": summary["communities"],
        "modularity": summary["modularity"],
    }


def _membership_labels(membership, skills):
    """Return community labels in a stable skill order for agreement scores."""
    lookup = dict(zip(membership["skill"], membership["community"]))
    return [lookup.get(skill, -1) for skill in skills]


def run_graph_sensitivity_experiment(
    matrix,
    skills,
    counts,
    output_dir=OUTPUT_PATH,
    pair_count_thresholds=PAIR_COUNT_THRESHOLDS,
    resolutions=LOUVAIN_RESOLUTIONS,
    seeds=LOUVAIN_SEEDS,
):
    """Run graph-threshold and Louvain sensitivity experiments and save results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    threshold_rows = []
    graphs_by_pair_count = {}
    for pair_count in pair_count_thresholds:
        graph = build_skill_graph(
            matrix, skills, counts, min_pair_count=pair_count,
        )
        graphs_by_pair_count[pair_count] = graph
        membership, modularity = find_skill_communities(
            graph, resolution=1.0, seed=SEED,
        )
        threshold_rows.append(
            graph_parameter_metrics(graph, membership, modularity, pair_count),
        )
    threshold_results = pd.DataFrame(threshold_rows)
    threshold_results.to_csv(
        output_dir / "graph_parameter_sensitivity.csv", index=False,
    )

    graph = graphs_by_pair_count.get(MIN_PAIR_COUNT)
    if graph is None:
        graph = build_skill_graph(
            matrix, skills, counts, min_pair_count=MIN_PAIR_COUNT,
        )
    louvain_rows = []
    partitions = {}
    for resolution in resolutions:
        for seed in seeds:
            membership, modularity = find_skill_communities(
                graph, resolution=resolution, seed=seed,
            )
            labels = _membership_labels(membership, list(skills))
            partitions[(resolution, seed)] = labels
            row = graph_parameter_metrics(
                graph, membership, modularity, MIN_PAIR_COUNT,
            )
            row.update({
                "resolution": resolution,
                "seed": seed,
            })
            louvain_rows.append(row)
            pd.DataFrame(louvain_rows).to_csv(
                output_dir / "louvain_sensitivity.csv", index=False,
            )

    louvain_results = pd.DataFrame(louvain_rows)
    louvain_results["mean_pairwise_ari"] = np.nan
    for resolution in resolutions:
        resolution_partitions = [
            partitions[(resolution, seed)] for seed in seeds
        ]
        scores = [
            adjusted_rand_score(first, second)
            for index, first in enumerate(resolution_partitions)
            for second in resolution_partitions[index + 1:]
        ]
        louvain_results.loc[
            louvain_results["resolution"] == resolution, "mean_pairwise_ari"
        ] = np.mean(scores) if scores else 1.0
    louvain_results.to_csv(output_dir / "louvain_sensitivity.csv", index=False)
    plot_graph_sensitivity(threshold_results, louvain_results, output_dir)
    return threshold_results, louvain_results


def plot_graph_sensitivity(threshold_results, louvain_results, output_dir):
    """Save report-ready plots for graph thresholds and Louvain parameters."""
    plt.figure(figsize=(8, 4))
    plt.plot(
        threshold_results["min_pair_count"],
        threshold_results["modularity"],
        marker="o",
        label="Modularity",
    )
    plt.plot(
        threshold_results["min_pair_count"],
        threshold_results["isolate_fraction"],
        marker="o",
        label="Isolate fraction",
    )
    plt.plot(
        threshold_results["min_pair_count"],
        threshold_results["communities"] / threshold_results["nodes"],
        marker="o",
        label="Community-to-node ratio",
    )
    plt.xlabel("Minimum pair count")
    plt.ylabel("Metric value")
    plt.legend()
    save_figure(output_dir, "graph_parameter_sensitivity.pdf")

    louvain_summary = (
        louvain_results.groupby("resolution", as_index=False)
        .agg(
            modularity=("modularity", "mean"),
            communities=("communities", "mean"),
            stability=("mean_pairwise_ari", "mean"),
        )
    )
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(
        louvain_summary["resolution"],
        louvain_summary["modularity"],
        marker="o",
        label="Modularity",
    )
    axes[0].plot(
        louvain_summary["resolution"],
        louvain_summary["stability"],
        marker="o",
        label="Mean ARI",
    )
    axes[0].set_xlabel("Louvain resolution")
    axes[0].set_ylabel("Metric value")
    axes[0].legend()
    axes[1].plot(
        louvain_summary["resolution"],
        louvain_summary["communities"],
        marker="o",
    )
    axes[1].set_xlabel("Louvain resolution")
    axes[1].set_ylabel("Mean number of communities")
    figure.tight_layout()
    figure.savefig(
        output_dir / "louvain_sensitivity.pdf", bbox_inches="tight",
    )
    plt.close(figure)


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
    """Analyze the graph and return its summaries while exporting tables and plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(data_path)
    jobs["skills_list"] = jobs["job_skills"].str.split(", ")
    matrix, skills, counts = skill_matrix(jobs)
    graph_sensitivity, louvain_sensitivity = run_graph_sensitivity_experiment(
        matrix, skills, counts, output_dir,
    )
    graph = build_skill_graph(matrix, skills, counts)
    communities, modularity = find_skill_communities(
        graph, resolution=1.0, seed=SEED,
    )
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
        "pair_count_thresholds": list(PAIR_COUNT_THRESHOLDS),
        "louvain_resolutions": list(LOUVAIN_RESOLUTIONS),
        "louvain_seeds": list(LOUVAIN_SEEDS),
    }
    summary = summarize_graph(graph, communities, modularity, configuration)
    (output_dir / "graph_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Graph nodes: {summary['nodes']:,}; edges: {summary['edges']:,}")
    print(f"Modularity: {modularity:.3f}; isolated skills: {summary['isolates']:,}")
    print(f"Graph analysis saved in {output_dir}")
    return {
        "graph_summary": summary,
        "community_summary": community_summary,
        "graph_parameter_sensitivity": graph_sensitivity,
        "louvain_sensitivity": louvain_sensitivity,
    }

if __name__ == "__main__":
    run_graph_analysis(DATA_PATH, OUTPUT_PATH)
