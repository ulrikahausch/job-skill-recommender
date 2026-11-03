import random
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
MIN_PAIR_COUNT = 20
SEED = 1
LOUVAIN_GAIN_EPSILON = 1e-12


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
            weight = float(np.log(lift))  # Positive PMI (Positive pointwise mutual information)
            graph.add_edge(skills[first], skills[second], weight=weight) # Add the edge with the log(lift) as weight (strength of the connection)
    return graph


def _louvain_local_move(graph: nx.Graph, rng: random.Random):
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
                - node_degree * community_degree.get(old_community, 0.0)
                / (2 * total_weight * total_weight)
            )

            for candidate in candidates:
                gain = (
                    weight_to_community.get(candidate, 0.0) / total_weight
                    - node_degree * community_degree.get(candidate, 0.0)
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


def find_skill_communities(graph: nx.Graph):
    """Run the full multilevel Louvain algorithm and return partition and modularity."""
    nodes = list(graph.nodes)
    if not nodes:
        return pd.DataFrame(columns=["skill", "community", "jobs_count"]), 0.0

    total_weight = graph.size(weight="weight")
    if total_weight <= 0:
        communities = [{node} for node in nodes]
        modularity = 0.0
    else:
        rng = random.Random(SEED)
        current_graph = graph.copy()
        # Each current node tracks the original graph nodes it represents.
        members = {node: {node} for node in current_graph.nodes}

        while True:
            level_communities = _louvain_local_move(current_graph, rng)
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
        modularity = nx.community.modularity(graph, communities, weight="weight")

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

def analyze_communities(graph, membership, folder):
    '''
        Save the communities dataframe into a csv file and draw the corresponding graph
    '''
    membership.to_csv(folder / "skill_communities.csv", index=False)
    edges = [
        {"skill_a": first, "skill_b": second, "positive_pmi": data["weight"]}
        for first, second, data in graph.edges(data=True)
    ]
    pd.DataFrame(edges, columns=["skill_a", "skill_b", "positive_pmi"]).to_csv(
        folder / "skill_graph_edges.csv", index=False,
    )

    # Draw only the (70) most frequent skills; fit communities on the full graph.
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
