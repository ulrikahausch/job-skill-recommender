# SkillPath dashboard

SkillPath uses skills you already know to find related job families and suggest skills to learn. For example, choose **Data analyst**, select **Find matching job roles**, and open **Compare methods** to see how the five recommenders rank skills for that profile.

## Run locally

From the repository root, activate the project environment and start the server.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python dashboard.py
```

Open [the local dashboard](http://localhost:8000). If port 8000 is in use, run `PORT=8001 python dashboard.py`. The server loads the saved model from `data/skill_model/`. On a first run without a saved model, it trains one using the training split and association rules. See the [project setup](README.md) for the data and preprocessing steps.

## Skill and role recommendations

The picker shows up to 30 matches from the training vocabulary. You can also paste a list of skills. A profile holds up to 30 skills of 80 characters each. Use the **+** beside a suggestion to add it to your profile, then run the search again. The URL stores the most recently submitted profile.

For skill suggestions, the dashboard calls the same TF-IDF recommender used in the report. It takes up to 50 training postings with positive cosine similarity and ranks missing skills by their similarity-weighted frequency. A skill must occur in at least 20 training postings to be recommended. Rarer skills can still be entered in the picker. Each of the top ten suggestions shows how many matched postings list it. The bar shows the weighted share, so a closer match contributes more.

For job roles, the saved job-family model projects the profile into 100 SVD dimensions and compares it with the centres of 44 K-Means clusters. Each of the three closest clusters with positive similarity shows common titles and skills. The match percentage measures similarity to the cluster centre. The title percentages measure how often each title occurs within the cluster.

To rebuild the role model after updating the training data and validation sweep, run:

```bash
python -c 'from src.jobs.job_clustering_analysis import build_dashboard_job_titles; build_dashboard_job_titles()'
```

## Comparing methods

**Compare methods** ranks skills for the same profile using Apriori rules, TF-IDF, truncated SVD, K-Means and Louvain. A rank of 1 is the method’s first suggestion. The K-Means skill recommender uses 34 clusters of TF-IDF posting vectors. The role cards use the separate job-family model described above.

The held-out scores come from `results/skill_recommender/evaluation_metrics.csv`. The experiment hides part of each test posting’s skill list and checks which hidden skills occur in the first ten suggestions. It measures recovery of listed requirements. Usefulness to job seekers would require a user evaluation.

Open **Explore the research results** to see the saved Apriori rules, skill communities, cluster evaluations and MinHash/LSH near-duplicate search benchmark. You can open this section before entering a profile.

## Code and endpoints

[dashboard.py](dashboard.py) serves [web/index.html](web/index.html) and the JSON endpoints. Skill rankings come from [the skill recommender](src/skills/skill_recommender.py), and role cards come from [the job clustering analysis](src/jobs/job_clustering_analysis.py).

| Endpoint | What it returns |
| --- | --- |
| `GET /api/skills?q=sql` | Exact matches first, then prefix and substring matches ordered by training frequency. |
| `GET /api/examples` | Preset skill profiles. |
| `GET /api/stats` | Training counts and the most frequent skills. |
| `GET /api/methods` | Method descriptions and their course classifications. |
| `GET /api/research` | Saved research results and the five-method benchmark. |
| `POST /api/recommend` | Suggested skills, supporting posting counts, related roles and unrecognized inputs. |
| `POST /api/compare` | Skill rankings for each method and the saved benchmark. |

Both POST endpoints accept a profile such as `{"skills": ["python", "sql"]}`. The comparison endpoint also accepts `n` from 1 to 20 and defaults to 8.

## Deploy to Vercel

Build the model archive with `python -m scripts.package_dashboard_model`. Upload `data/skill-model-dashboard.tar.gz` to private storage and create a signed HTTPS download link. The archive includes the skill model and `job_titles.joblib`. Use a trusted archive because the server loads the serialized role model with Joblib.

For the first deployment from a checkout, link the existing project. Set `MODEL_ARCHIVE_URL` to the signed link in the production environment.

```bash
vercel link --yes --scope tetiana13 --project skillpath-dashboard
vercel env add MODEL_ARCHIVE_URL production
```

Run `vercel deploy --prod` to publish local changes. If the signed link expires, replace it in the project’s environment variables before rebuilding. After deployment, try an example profile on the [public dashboard](https://skillpath-dashboard.vercel.app).
