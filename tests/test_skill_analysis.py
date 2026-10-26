import unittest

import pandas as pd

from skill_analysis import skill_matrix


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


if __name__ == "__main__":
    unittest.main()
