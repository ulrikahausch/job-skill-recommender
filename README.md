# Job–Skill Recommender

This project analyzes technical LinkedIn job postings to identify skill relationships and recommend additional skills and matching jobs. It was developed for Computational Tools for Data Science (02807) at DTU.

## Run the project

Use **Python 3.12 or newer**. From the repository root, create a virtual environment, install the dependencies, and run the pipeline:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.run_pipeline
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

The pipeline runs the analysis, model training, and evaluation steps sequentially. Results are saved under `results/`, the preprocessing figure under `figures/`, and the trained model under `data/skill_model/`. The dashboard is separate from the pipeline.

## Data and preprocessing

The raw dataset is very large, containing approximately 1.3 million job postings. To run preprocessing from scratch, download the [LinkedIn Jobs & Skills (2024) dataset from Kaggle](https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024) and put these files into `data/`:

- `job_skills.csv`
- `linkedin_job_postings.csv`

To skip the expensive preprocessing, keep all four processed datasets in `data/`:

- `cleaned_jobs.csv`: all technical postings after cleaning
- `train_jobs.csv`: training postings
- `validation_jobs.csv`: validation postings
- `test_jobs.csv`: test postings

These four files are sufficient for the remaining pipeline steps; the raw download is only needed to repeat preprocessing.
Change the boolean at the top of `src/run_pipeline.py`:

```python
SKIP_PREPROCESSING = True
```

Set it to `True` to use the included datasets, or `False` to regenerate them from the raw data. Run the same pipeline command in either case.

### Data attribution and license

The processed datasets are derived from [1.3M LinkedIn Jobs & Skills (2024)](https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024), published by asaniczka under the [Open Data Commons Attribution License 1.0 (ODC-By)](https://opendatacommons.org/licenses/by/1-0/). We cleaned and filtered the data and created training, validation, and test splits. The processed datasets are distributed under ODC-By 1.0.

## Project steps

- **Preprocessing:** merge and clean the raw data, filter technical jobs, create training/validation/test splits, and detect outlier clusters with K-Means.
- **Job similarity analysis:** use MinHash and LSH to identify similar postings and report near-duplicates.
- **Skill analysis:** analyze skill frequencies and mine frequent skill combinations and association rules with Apriori.
- **Skill graph analysis:** build an NPMI-weighted skill graph, detect Louvain communities, and examine parameter sensitivity.
- **Recommendation training:** fit and save the representations and models used to recommend missing skills.
- **Recommendation evaluation:** compare association rules, TF-IDF, SVD, K-Means, and Louvain through hidden-skill recovery on test postings.
- **Job clustering:** compare K-Means, hierarchical clustering, and DBSCAN, and evaluate cluster-based skill and job-title recommendations.
- **Dashboard:** provides an interface for entering existing skills and exploring matching jobs and suggested skills. It is separate from the pipeline.
