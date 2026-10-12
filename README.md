# job-skill-recommender
This repository contains the source code for the group project of the course Computational Tools for Data Science (02807) at DTU.

## Preprocessing

The preprocessing is done in `preprocessing.py`. It creates a smaller dataset (~51,000) with only technical jobs for the later analysis and to reduce computational complexity.

1. Load and merge the raw datasets
2. Cleaning:
   - remove duplicate rows
   - remove rows missing `job_link`, `job_title`, `company`, or `job_skills`
   - lowercase and strip text columns
   - convert `first_seen` to a datetime
   - remove rows with invalid dates
3. Tech-job filtering:
   - keep jobs where the job title contains tech-related terms
4. Skill vectorization:
   - split the comma-separated `job_skills` column into individual skills
   - remove duplicate skills within the same job
   - convert jobs into TF-IDF vectors based on their skills (outside method)
5. Cluster-based outlier detection to remove unrelated jobs that were not caught in the first stage:
   - use KMeans (from lecture) to cluster jobs based on their TF-IDF skill vectors
   - use the Davies-Bouldin index (from lecture) and an elbow criterion to choose the number of clusters `k`
   - compute cosine distance (outside method) from each cluster center to the global average skill profile
   - use the IQR Threshold to identify distant outlier clusters and remove these jobs

The final cleaned dataset is saved as:

```text
data/cleaned_jobs.csv
```
## Skill analysis and recommendations

The analysis and recommendation scripts have separate responsibilities:

- `skill_analysis.py` analyzes **training jobs** and saves tables and plots: skill demand, Apriori itemsets, association rules and support sensitivity. Apriori uses `mlxtend`; single-skill rule generation, confidence and lift are calculated directly in the script. It does not train a recommendation model or process user input. Analysis settings are constants at the top of the file. KMeans and Davies–Bouldin remain in `preprocessing.py`.
- `skill_graph_analysis.py` separately builds the skill co-occurrence graph, weights edges with positive PMI, finds Louvain communities, and saves graph tables and a plot. It reuses the matrix and figure-saving helpers from skill analysis without running its analysis workflow.
- `skill_recommender.py` runs sequentially: load the saved model (or train and save it on the first run), ask for skills, and show recommendations. Training reads the association rules from skill analysis. It can also return matching job postings and skill gaps. Its `SkillRecommender` methods can later be called by a dashboard.
- `skill_recommendation_experiment.py` compares association rules, Jaccard, TF-IDF and SVD on held-out postings by importing the same recommender. It saves the metrics and comparison plot for the report. Graph analysis is independent of recommendation training.

```bash
# Generate analysis tables and plots.
.venv/bin/python skill_analysis.py

# Optional: generate separate graph report results.
.venv/bin/python skill_graph_analysis.py

# Prepare the model and enter skills interactively, e.g. python, sql, pandas.
.venv/bin/python skill_recommender.py

# Evaluate recommendations separately, when needed for the report.
.venv/bin/python skill_recommendation_experiment.py

```
