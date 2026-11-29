# SkillPath dashboard

In our DTU 02807 project, we wanted to find out which skills a person could learn next, given the skills they already know. We use job postings to see which skills employers ask for together and which skills are common in groups of similar jobs.

In **For you**, the user enters a list of skills and gets a ranked list of additional skills. The page also shows the closest K-Means job clusters and the skills that distinguish each cluster. The role names summarize groups of training postings, and the match score measures similarity to a cluster centre.

In **Compare methods**, we use the same input to see which skills each method ranks highest. The test results come from a separate set of postings. For each test posting, we hide some of its listed skills and give the remaining skills to the recommender. We then check which hidden skills appear in the top suggestions. Hit rate is the share of test postings for which the method finds at least one hidden skill. The saved benchmark covers all five recommendation methods shown in the dashboard.

The experiment measures how well the methods recover skills listed in job postings. The job clusters describe patterns in the training data, and the study does not measure job availability or hiring outcomes.

## Methods used in the project

In **Compare methods**, *Lecture* marks methods covered in the course and *Outside* marks methods we brought into the project.

| Method | Lecture / Outside | Where it appears | Code |
| --- | --- | --- | --- |
| Association Rules, Apriori Algorithm | Lecture | Compare tab (`rules`) | `src/skills/skill_analysis.py`, `skill_recommender.py` |
| K-Means Clustering | Lecture | Role cards on "For you", Compare tab (`kmeans`) | `skill_recommender.py` (`fit_job_clusters`, `role_matches`) |
| Davies-Bouldin Index | Lecture | Not shown; used to choose *k* when removing outliers | `src/preprocessing.py` |
| Louvain Algorithm | Lecture | Compare tab (`louvain`) | `src/skills/skill_graph_analysis.py` |
| LSH, MinHash | Lecture | Not shown; near-duplicate postings | `src/jobs/job_analysis.py` |
| TF-IDF, Cosine Similarity | Outside | Compare tab (`tfidf`); IDF weighting of the user profile for role matching | `skill_recommender.py` |
| Truncated SVD | Outside | Compare tab (`svd`) | `skill_recommender.py` |
| Modularity | Outside | Objective optimized by Louvain | `skill_graph_analysis.py` |

## Running it

```bash
source .venv/bin/activate
pip install -r requirements.txt   # first time only
python dashboard.py               # http://localhost:8000
PORT=8001 python dashboard.py     # optional: other port (HOST is also configurable)
```

At startup the server loads the saved model from `data/skill_model/`. If no saved model exists, it trains one from `data/train_jobs.csv` and `results/skill_analysis/association_rules.csv`. If those files are missing as well, run `python -m src.preprocessing` and `python -m src.skills.skill_analysis` first.

## Hosting on Vercel Hobby

The [live dashboard](https://skillpath-dashboard.vercel.app) runs on Vercel Hobby. Deploy updates through the CLI to keep the same public URL.

### Updating the live dashboard

Edit `web/index.html` for the page or `dashboard.py` for the backend. From the repository root, run `.venv/bin/python dashboard.py` to test your changes at `http://localhost:8000`.

To deploy directly from the repository, upload the local `data/skill-model-render.tar.gz` archive to private storage and create a signed HTTPS download link. Keep the archive and link out of Git. Then link the repository to the existing [SkillPath project](https://vercel.com/tetiana13/skillpath-dashboard) and set the download link:

```bash
vercel link --yes --scope tetiana13 --project skillpath-dashboard
vercel env add MODEL_ARCHIVE_URL production
```

When prompted, paste the signed HTTPS download link for `data/skill-model-render.tar.gz`. If the link expires, replace it in **Settings → Environment Variables** before the next build. [Vercel project linking](https://vercel.com/docs/cli/link)

To publish your current local changes, run:

```bash
vercel deploy --prod
```

Once the build succeeds, open [skillpath-dashboard.vercel.app](https://skillpath-dashboard.vercel.app) and try an example profile. The public link stays the same. The **Redeploy** button in Vercel rebuilds the source from the selected deployment. Use the CLI to upload new edits from your Mac. [Vercel CLI deploy](https://vercel.com/docs/cli/deploy) · [Redeploy behavior](https://vercel.com/docs/cli/redeploy)

## Architecture

```mermaid
flowchart LR
    U[Browser<br/>web/index.html] -- "POST /api/recommend" --> A[FastAPI<br/>dashboard.py]
    U -- "POST /api/compare" --> A
    U -- "GET /api/skills, /api/examples, /api/methods" --> A
    A --> M[SkillRecommender<br/>src/skills/skill_recommender.py]
    M --> D[(data/skill_model/<br/>binary, tfidf, groups,<br/>skill_graph, rules ...)]
    A --> E[(results/skill_recommender/<br/>evaluation_metrics.csv)]
```

| File | Role |
| --- | --- |
| [dashboard.py](dashboard.py) | FastAPI app: loads the model once and exposes the JSON API. |
| [src/skills/skill_recommender.py](src/skills/skill_recommender.py) | Trains the model and provides skill rankings and K-Means role matches. |
| [src/skills/skill_graph_analysis.py](src/skills/skill_graph_analysis.py) | Builds the skill graph and finds Louvain communities. |
| [web/index.html](web/index.html) | Single-page frontend written in plain HTML, CSS and JavaScript. It has no build step and no external libraries. |

### API

| Endpoint | Input | Output |
| --- | --- | --- |
| `GET /api/skills?q=` | search text | Up to 12 skill names: skills that start with `q` first, then skills that contain it, each group sorted by popularity. |
| `GET /api/examples` | - | Example skill profiles (data analyst, web developer, ...). |
| `GET /api/methods` | - | Label, method names, method category, description, held-out hit rate and default flag of each method. |
| `GET /api/stats` | - | Number of postings, K-Means roles, Louvain communities and candidate skills (hero facts), the minimum skill count and the 10 most frequent skills (training-data card). |
| `POST /api/recommend` | `{"skills": [...], "method": "tfidf"}` | `skills` (top 8 from the chosen method, each with a plain-language reason), `roles` (K-Means), `unknown` (input skills absent from the training vocabulary) and `stats`. |
| `POST /api/compare` | `{"skills": [...], "n": 8}` | Top-`n` skills from each of the 5 methods, offline benchmark scores and `unknown`. |

Input is validated with Pydantic: at most 30 skills of up to 80 characters each, and `n` between 1 and 20. Skill names are lower-cased and whitespace-normalized by `parse_user_skills`. The API returns skills absent from the training vocabulary in `unknown`. The minimum posting count determines which skills are eligible as recommendations. `index.html` is served with `Cache-Control: no-cache`, so a reload always shows the latest version.

## Data behind the model

The model is built from about 31.5k training postings, each with a list of skills.

- **Binary matrix** $X \in \{0,1\}^{\text{jobs} \times \text{skills}}$: which skills each posting lists.
- **TF-IDF matrix:** rare skills get more weight than generic ones.
- **Candidate skills:** skills listed in at least 20 postings (`MIN_SKILL_COUNT`). Only these can be recommended.
- **K-Means job clusters:** 34 clusters of the L2-normalized TF-IDF posting vectors, restricted to candidate skills. The model stores each cluster's centre, its size and the share of its postings that list each skill, $f_{c,s}$.
- **Skill graph:** skills are linked based on how often they occur together in training postings.
- **Louvain communities:** groups of skills that are densely linked to each other. Each skill also gets a *community strength*: its weighted degree inside its own community, divided by the maximum in that community.

## Tab 1 - "For you"

### 0. Skills to learn next (the recommender)

`/api/recommend` calls `SkillRecommender.recommend_skills` with the method chosen in the dropdown. These are the same functions the held-out experiment evaluates.

- Every row has a reason in plain language, built by `describe` in `dashboard.py`. For example:
  - association rule confidence: "60% of postings that list python, sql, tableau also list r";
  - similarity-weighted share of the closest postings;
  - share of the user's K-Means cluster.
- The bar shows the score relative to the top suggestion, because scores are not comparable across methods.
- Below the heading, the dashboard shows the method name, its method category and its held-out hit rate.

### 1. Roles that fit you (K-Means)

Implemented in `SkillRecommender.role_matches`.

1. **Place the user in cluster space.** The user's skills become a one-hot vector. This vector is weighted by IDF, restricted to candidate skills and L2-normalized, which matches how the postings were clustered.
2. **Fit score.** The fit score is the cosine similarity between the user vector $u$ and each normalized cluster centre $\mu_c$:
   $$\text{fit}_c = \frac{u \cdot \mu_c}{\lVert u \rVert\,\lVert \mu_c \rVert}$$
   The three clusters with the highest fit are shown. The fit is the percentage in the ring on each card.
3. **Name the cluster.** Every training posting is assigned to its nearest centre. Its title is cleaned by `clean_title`, which removes seniority words (senior, lead, jr, ...), text in brackets, anything after separators such as " - ", "@" or "with", and tokens that contain digits. One-word titles like "manager" are dropped. Each cleaned title $t$ in cluster $c$ is scored by
   $$\text{score}(c,t) = \frac{n_{c,t}^2}{n_t}$$
   This score is high for titles that are frequent in the cluster *and* concentrated in it. Without it, "Software Engineer" would win almost every cluster. The best title becomes the role name, and the runner-up is shown as "or ...". If several clusters end up with the same title, each one gets its most distinctive skill added, e.g. "Data Engineer (aws)" and "Data Engineer (data modeling)".
4. **Skills clustered in this role.** These are the 10 skills most characteristic of the cluster. Skills are ranked by a KL-style term that rewards skills that are common in the cluster *and* over-represented compared with all postings ($p_s$ is the overall share of postings with skill $s$):
   $$d_{c,s} = f_{c,s}\,\log\frac{f_{c,s}}{p_s}$$
   Skills the user already has are shown with a green ✓.
5. **Learn next.** These are the 5 highest-ranked characteristic skills the user does not have yet. They are displayed by $f_{c,s}$, the share of the role's postings that ask for the skill.

### Summary cards

- **Top skill to learn next:** the first skill from the chosen method.
- **Closest job cluster:** the name and match % of the top K-Means role.

### Trying out a suggestion

Each suggested skill has a **+** button. It adds the skill to the input, and every view updates. For example, adding *data visualization* to python, sql, pandas and tableau raises the Data Analyst match from 32% to 45%. Each role card also shows how many of its 10 core skills the user has, as a row of dots.

## Tab 2 - "Compare methods"

The comparison uses the same input for each method. The table below describes the methods used in our research.

| Method | Project method | Idea |
| --- | --- | --- |
| `rules` | Association Rules, Apriori Algorithm (Lecture) | Mined "A → B" rules whose antecedent the user has, ranked by confidence. |
| `tfidf` | TF-IDF, Cosine Similarity (Outside) | Similarity-weighted skill demand among the 50 most similar postings (TF-IDF cosine). |
| `svd` | Truncated SVD, Cosine Similarity (Outside) | The same, but similarity is computed in a 50-dimensional SVD space. |
| `kmeans` | K-Means Clustering (Lecture) | Skill frequencies in the user's nearest job cluster. |
| `louvain` | Louvain Algorithm (Lecture), optimizing Modularity (Outside) | The user's share of each community × the skill's community strength. |

- **Heatmap:** shows the rank each method gives a skill. Skills are ordered by how many methods recommend them.
- **Training data:** the number of training postings, the minimum skill count for recommendations (20), and the 10 most frequent skills with their share of postings.
- **Accuracy bars:** come from the offline experiment in [src/skills/skill_recommendation_experiment.py](src/skills/skill_recommendation_experiment.py). In each held-out posting, part of the skills are hidden and the methods try to recover them. The bars show the hit rate, sorted from best to worst; the highest value is labelled "Highest hit rate", and precision and recall appear on hover. The results are read from `results/skill_recommender/evaluation_metrics.csv` and `evaluation_summary.json`. If those files don't exist, the section shows a hint to run the experiment.

## Frontend implementation

All rendering is in [web/index.html](web/index.html):

- **Skill input:** skills are entered as chips with autocomplete from `/api/skills`.
  - Keyboard: ↑/↓/Enter/Escape move through and pick suggestions; Backspace removes the last chip.
  - Example profiles fill the chips in one click.
  - Pasting a comma-, semicolon- or newline-separated list adds every skill at once.
  - The skill list is stored in the URL (`?skills=...`), so a view can be shared.
- **Requests:** every change to the skills re-requests the active tab. A request counter drops responses that arrive out of order. While a request runs, the tab is dimmed. If a request fails, a red banner asks the user to check the server.
- **Style:** a flat, minimal look:
  - a light-grey page with white cards and thin borders;
  - one accent colour (indigo) and no gradients or shadows;
  - green for skills you have and amber for skills that were not found;
  - no decorative animation.
- **Role cards:** the ring is a CSS `conic-gradient` driven by `--p`, the fit in %. The best-fit card has a dark border.
- **Safety:** all text is inserted with DOM APIs (`textContent` / `append`), never as HTML.

## Known limitations

- Fit percentages are cosine similarities to cluster centres. They show how close the user is to each cluster, not the chance of being hired.
- Role names are inferred from posting titles. Clusters with very mixed titles can get generic names.
- Community names come from the most frequent skills in each community, so they can contain near-duplicates (e.g. "communication · communication skills").
