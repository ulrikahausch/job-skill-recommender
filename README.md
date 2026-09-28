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