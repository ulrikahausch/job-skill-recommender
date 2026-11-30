import os
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKIP_PREPROCESSING = True  # Set to False to regenerate the datasets from the raw data
STEPS = [
    ("Preprocessing", ["-m", "src.preprocessing"]),
    ("Job similarity analysis", ["-m", "src.jobs.job_analysis"]),
    ("Skill analysis", ["-m", "src.skills.skill_analysis"]),
    ("Skill graph analysis", ["-m", "src.skills.skill_graph_analysis"]),
    ("Train recommendation model",
     ["-c", "from src.skills.skill_recommender import train_model; train_model()"]),
    ("Skill recommendation evaluation", ["-m", "src.skills.skill_recommendation_experiment"]),
    ("Job clustering analysis", ["-m", "src.jobs.job_clustering_analysis"]),
]


def main():
    steps = STEPS
    if SKIP_PREPROCESSING:
        steps = STEPS[1:]
        print("Reusing existing train, validation and test datasets.", flush=True)

    env = os.environ.copy()

    for number, (title, arguments) in enumerate(steps, start=1):
        print(f"\n[{number}/{len(steps)}] {title}", flush=True)
        subprocess.run(
            [sys.executable, "-u", *arguments],
            cwd=PROJECT_ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            check=True,
        )

    print("\nPipeline completed.")


if __name__ == "__main__":
    main()
