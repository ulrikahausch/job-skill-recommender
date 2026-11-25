import unittest
from tempfile import TemporaryDirectory

import networkx as nx
import pandas as pd
import numpy as np
from scipy import sparse

from skill_analysis import skill_matrix
from skill_graph_analysis import (
    analyze_skill_nodes,
    build_skill_graph,
    find_skill_communities,
    run_graph_sensitivity_experiment,
    select_visualization_subgraph,
    summarize_communities,
    summarize_graph,
)
from skill_recommender import (
    graph_neighbor_scores,
    job_match_scores,
    personalized_pagerank,
)
from preprocessing import assert_disjoint_splits


class SkillMatrixTests(unittest.TestCase):
    def test_matrix_is_binary_when_a_job_repeats_a_skill(self):
        jobs = pd.DataFrame({
            "skills_list": [
                ["python", "sql", "python"],
                ["python"],
                ["sql"],
            ],
        })

        matrix, skills, counts = skill_matrix(jobs)
        lookup = {skill: index for index, skill in enumerate(skills)}

        self.assertEqual(matrix.max(), 1)
        self.assertEqual(counts[lookup["python"]], 2)
        self.assertEqual(counts[lookup["sql"]], 2)
        self.assertEqual(matrix[0, lookup["python"]], 1)

    def test_graph_edges_preserve_counts_and_normalized_pmi(self):
        jobs = pd.DataFrame({
            "skills_list": [
                ["python", "sql"],
                ["python", "sql"],
                ["python"],
                ["excel"],
            ],
        })
        matrix, skills, counts = skill_matrix(jobs)

        graph = build_skill_graph(
            matrix, skills, counts, min_skill_count=1, min_pair_count=2,
        )
        edge = graph["python"]["sql"]

        self.assertEqual(edge["pair_count"], 2)
        self.assertAlmostEqual(edge["support"], 0.5)
        self.assertAlmostEqual(edge["confidence_a_to_b"], 2 / 3)
        self.assertAlmostEqual(edge["confidence_b_to_a"], 1.0)
        self.assertAlmostEqual(edge["lift"], 4 / 3)
        self.assertGreater(edge["pmi"], 0)
        self.assertGreater(edge["npmi"], 0)
        self.assertLessEqual(edge["npmi"], 1)
        self.assertAlmostEqual(edge["weight"], edge["npmi"])
        self.assertAlmostEqual(edge["distance"], 1 / edge["npmi"])

        membership, modularity = find_skill_communities(graph)
        summary = summarize_graph(graph, membership, modularity, {"test": True})
        self.assertEqual(summary["configuration"], {"test": True})
        self.assertEqual(summary["nodes"], 3)
        self.assertEqual(summary["edges"], 1)
        self.assertEqual(summary["isolates"], 1)
        self.assertEqual(summary["connected_components"], 2)
        self.assertEqual(summary["largest_component_nodes"], 2)
        self.assertAlmostEqual(summary["isolate_fraction"], 1 / 3)

        metrics = analyze_skill_nodes(graph, membership, betweenness_samples=3)
        python = metrics.set_index("skill").loc["python"]
        self.assertEqual(python["degree"], 1)
        self.assertGreater(python["weighted_degree"], 0)
        self.assertEqual(python["external_weight"], 0)

        communities = summarize_communities(graph, metrics)
        self.assertEqual(communities["skills"].sum(), 3)
        self.assertIn("python", "; ".join(communities["representative_skills"]))

        drawing = select_visualization_subgraph(graph, limit=2)
        self.assertLessEqual(drawing.number_of_nodes(), 2)
        self.assertEqual(list(nx.isolates(drawing)), [])

    def test_graph_sensitivity_records_thresholds_and_louvain_stability(self):
        jobs = pd.DataFrame({
            "skills_list": [
                ["python", "sql"],
                ["python", "sql"],
                ["python", "excel"],
                ["python", "excel"],
                ["sql", "excel"],
            ],
        })
        matrix, skills, counts = skill_matrix(jobs)

        with TemporaryDirectory() as output:
            threshold_results, louvain_results = run_graph_sensitivity_experiment(
                matrix,
                skills,
                counts,
                output_dir=output,
                pair_count_thresholds=(1, 2),
                resolutions=(0.5, 1.0),
                seeds=(1, 2),
            )

        self.assertEqual(threshold_results["min_pair_count"].tolist(), [1, 2])
        self.assertEqual(len(louvain_results), 4)
        self.assertTrue((louvain_results["mean_pairwise_ari"] >= 0).all())

    def test_graph_neighbor_scores_reward_multiple_input_connections(self):
        adjacency = sparse.csr_matrix(np.array([
            [0.0, 0.0, 0.8, 0.9],
            [0.0, 0.0, 0.8, 0.0],
            [0.8, 0.8, 0.0, 0.0],
            [0.9, 0.0, 0.0, 0.0],
        ]))
        query = sparse.csr_matrix([[1.0, 1.0, 0.0, 0.0]])

        scores = graph_neighbor_scores(query, adjacency)

        self.assertGreater(scores[2], scores[3])
        self.assertEqual(scores[0], 0)
        self.assertEqual(scores[1], 0)

    def test_personalized_pagerank_propagates_from_seed_skills(self):
        adjacency = sparse.csr_matrix(np.array([
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ]))
        query = sparse.csr_matrix([[1.0, 0.0, 0.0]])

        scores = personalized_pagerank(query, adjacency)

        self.assertAlmostEqual(scores.sum(), 1.0)
        self.assertGreater(scores[1], scores[2])
        self.assertGreater(scores[2], 0)

    def test_job_match_scores_include_rarity_weighted_coverage(self):
        binary = sparse.csr_matrix(np.array([
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
        ]))
        idf = np.array([1.0, 3.0, 1.0])
        similarities = np.array([0.5, 0.5])

        scores, coverage = job_match_scores(
            similarities, binary, idf, input_indices=[1], similarity_weight=0.7,
        )

        self.assertAlmostEqual(coverage[0], 0.75)
        self.assertEqual(coverage[1], 0)
        self.assertGreater(scores[0], scores[1])

    def test_split_check_rejects_duplicate_profiles(self):
        train = pd.DataFrame({"job_link": ["train"], "job_skills": ["python, sql"]})
        test = pd.DataFrame({"job_link": ["test"], "job_skills": ["python, sql"]})

        with self.assertRaises(ValueError):
            assert_disjoint_splits(train, test)


if __name__ == "__main__":
    unittest.main()
