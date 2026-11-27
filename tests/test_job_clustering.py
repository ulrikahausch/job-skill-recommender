"""Tests for src/jobs/job_clustering_analysis.py."""
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from src.jobs import job_clustering_analysis as jca

DATA_SKILLS = ["python", "sql", "tableau", "excel", "statistics"]
WEB_SKILLS = ["html", "css", "javascript", "react", "node.js"]


class TitleTests(unittest.TestCase):
    def test_title_family_first_matching_rule_wins(self):
        cases = {
            "Senior Data Scientist": "data scientist / ml",
            "DevOps Engineer": "devops / cloud / sre",
            "Senior Network Engineer": "it support / sysadmin",    # must not become "software engineer"
            "Systems Administrator": "it support / sysadmin",
            "IT Project Manager": "management / product",
            "Embedded Software Engineer": "software engineer",
            "Software Engineer (Security Clearance Required)": "software engineer",   # clearance is not a security job
            "Sales Engineer": "other",
            "Solutions Architect": "other",
        }
        for title, family in cases.items():
            with self.subTest(title=title):
                self.assertEqual(jca.title_family(title), family)

    def test_normalize_title_merges_variants(self):
        cases = {
            "Senior Software Engineer, Protocol": "software engineer",
            "Sr. Network Engineer": "network engineer",
            "Software Engineer III": "software engineer",
            "Lead Data Analyst - Marketing (Remote)": "data analyst",
            "Technical Lead": "technical lead",           # "lead" is kept when no word follows
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(jca.normalize_title(title), expected)


class MetricTests(unittest.TestCase):
    def test_purity_by_hand(self):
        # cluster 0 holds a,a,a,b (best = 3), cluster 1 holds c,c,d,d (best = 2): (3 + 2) / 8
        self.assertAlmostEqual(jca.purity([0, 0, 0, 0, 1, 1, 1, 1], list("aaabccdd")), 0.625)

    def test_elbow_is_where_the_curve_bends(self):
        sweep = pd.DataFrame({"k": [8, 12, 16, 20, 24], "davies_bouldin": [5, 4, 3.4, 3.3, 3.2]})
        self.assertEqual(jca.elbow_k(sweep), 16)

    def test_bootstrap_interval_contains_the_mean(self):
        values = np.array([1.0] * 50 + [0.0] * 50)
        mean, low, high = jca.bootstrap_ci(values, np.random.default_rng(1), resamples=500)
        self.assertAlmostEqual(mean, 0.5)
        self.assertTrue(0.3 < low < 0.5 < high < 0.7)

    def test_bootstrap_of_constant_values_has_zero_width(self):
        mean, low, high = jca.bootstrap_ci([1, 1, 1], np.random.default_rng(1), resamples=50)
        self.assertEqual((mean, low, high), (1.0, 1.0, 1.0))


class SyntheticClusteringTests(unittest.TestCase):
    """Two obviously different job groups (data vs web), so the expected clusters are known in advance."""

    @classmethod
    def setUpClass(cls):
        rows = ([{"job_title": "Data Analyst", "job_skills": ", ".join(DATA_SKILLS)}] * 60
                + [{"job_title": "Frontend Developer", "job_skills": ", ".join(WEB_SKILLS)}] * 60)
        jobs = pd.DataFrame(rows)
        jobs["family"] = jobs["job_title"].map(jca.title_family)
        with mock.patch.object(jca, "SVD_COMPONENTS", 3):      # only 10 distinct skills in this toy data
            cls.jobs, cls.tfidf, cls.vectorizer, cls.svd, cls.Z = jca.build_features(jobs)
        cls.labels = KMeans(2, n_init=5, random_state=1).fit_predict(cls.Z)
        cls.skill_model = jca.ClusterSkillRecommender(cls.jobs, cls.vectorizer, cls.svd, cls.tfidf, cls.labels)
        cls.titles = jca.JobTitleRecommender(cls.skill_model, cls.jobs, cls.labels)

    def test_kmeans_recovers_the_two_groups(self):
        self.assertEqual(adjusted_rand_score(self.jobs["family"], self.labels), 1.0)

    def test_skill_recommender_suggests_the_missing_skills_of_the_right_group(self):
        suggestions = self.skill_model.recommend(["python", "sql"], mode="share", k=3)
        self.assertEqual(set(suggestions), {"tableau", "excel", "statistics"})

    def test_popularity_mode_never_suggests_known_skills(self):
        self.assertFalse({"python", "sql"} & set(self.skill_model.recommend(["python", "sql"], mode="popularity")))

    def test_title_recommender_returns_family_titles_and_skills_to_learn(self):
        out = self.titles.recommend(["python", "sql"], n_clusters=1)
        self.assertEqual(out.at[0, "family"], "data / bi analyst")
        self.assertAlmostEqual(out.at[0, "family_share"], 1.0)
        self.assertIn("data analyst", out.at[0, "top_titles"])
        self.assertFalse({"python", "sql"} & set(out.at[0, "skills_to_learn"].split(", ")))

    def test_title_recommender_accepts_a_comma_string(self):
        from_string = self.titles.recommend("Python, SQL", n_clusters=1)
        from_list = self.titles.recommend(["python", "sql"], n_clusters=1)
        self.assertEqual(from_string.at[0, "cluster"], from_list.at[0, "cluster"])

    def test_unknown_skills_give_an_empty_result(self):
        self.assertEqual(len(self.titles.recommend(["not a real skill"])), 0)

    def test_evaluation_beats_the_majority_baseline_on_toy_data(self):
        test_rows = []                                   # 5 distinct profiles per group (each drops one skill)
        for title, skills in (("Data Analyst", DATA_SKILLS), ("Frontend Developer", WEB_SKILLS)):
            for drop in range(5):
                test_rows.append({"job_title": title, "job_skills": ", ".join(s for i, s in enumerate(skills) if i != drop)})
        table, recoverable = jca.evaluate_title_recommender(self.titles, self.Z, pd.DataFrame(test_rows))
        accuracy = table[table["metric"] == "family_acc@1"].set_index("method")["mean"]
        self.assertEqual(accuracy["cluster"], 1.0)
        self.assertGreater(accuracy["cluster"], accuracy["majority"])
        self.assertEqual(recoverable, 1.0)


if __name__ == "__main__":
    unittest.main()