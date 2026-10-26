import unittest

import pandas as pd

from skill_analysis import skill_matrix
from skill_graph_analysis import build_skill_graph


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


if __name__ == "__main__":
    unittest.main()
