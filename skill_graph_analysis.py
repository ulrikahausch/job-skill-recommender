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

# TODO:
# Use normalized PMI
# 


def find_skill_communities(graph):
    """Finds Louvain communities, isolated skills form singleton communities."""
    # A community is a group of nodes that are more strongly connected to one another than would be expected under a suitable graph model
    if graph.number_of_edges():
        '''
        Louvain (heuristic optimization algorithm):
            Starts from an initial partition of the graph.
            Considers moving nodes between communities.
            Prefers moves that increase modularity.
            Aggregates communities into larger graph units.
            Repeats the process on the aggregated graph.
        '''
        communities = nx.community.louvain_communities(graph, weight="weight", seed=SEED)
        # Modularity measures how strongly a partition separates a graph into communities relative to a null model
        modularity = nx.community.modularity(graph, communities, weight="weight")
        # A higher modularity generally indicates that the partition captures stronger community structure relative to that null model
    else:
        # The graph has no edges, manually assign each node to its own singleton community
        communities = []
        for skill in graph.nodes:
            communities.append({skill})
        modularity = 0.0

    # We detected the communities, now we sort them by descending community size
    communities = sorted(communities, key=lambda group: (-len(group), sorted(group)))
    rows = []
    for community_id, community in enumerate(communities):
        for skill in sorted(community):
            rows.append({
                "skill": skill,
                "community": community_id,
                "jobs_count": graph.nodes[skill]["jobs_count"],
            })
    # For every skill, record the skill name, its community (id) and the number of job postings it appears in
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
