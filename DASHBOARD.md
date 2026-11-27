# SkillPath dashboard

This dashboard accompanies the DTU 02807 report *Skill Recommendation System Based on Job Postings*. Enter the skills you know to see what you could learn next, which job clusters are closest to your profile, and how skills appear together in postings.

**For you** shows recommendations, related roles and the skill map. The roles summarize groups of training postings. **Compare methods** shows how the rankings differ and reports the test results available for each method.

## Relation to the report

The dashboard uses the report's method names. In the Compare tab, *Lecture* and *Outside* follow the report’s method list. *Additional* identifies graph methods used in the dashboard.

| Report method | Lecture / Outside | Where it appears | Code |
| --- | --- | --- | --- |
| Association Rules, Apriori Algorithm | Lecture | Compare tab (`rules`) | `src/skills/skill_analysis.py`, `skill_recommender.py` |
| K-Means Clustering | Lecture | Role cards on "For you", Compare tab (`kmeans`) | `skill_recommender.py` (`fit_job_clusters`, `role_matches`) |
| Davies-Bouldin Index | Lecture | Not shown; used to choose *k* when removing outliers | `preprocessing.py` |
| Louvain Algorithm | Lecture | Community colours on the skill map, Compare tab (`louvain`) | `src/skills/skill_graph_analysis.py` |
| LSH, MinHash | Lecture | Not shown; near-duplicate postings | `src/jobs/job_analysis.py` |
| TF-IDF, Cosine Similarity | Outside | Compare tab (`tfidf`); IDF weighting of the user profile for role matching | `skill_recommender.py` |
| Truncated SVD | Outside | Compare tab (`svd`) | `skill_recommender.py` |
| Modularity | Outside | Objective optimized by Louvain | `skill_graph_analysis.py` |

The dashboard also uses methods that are **not in the report's "Outside Methods" line**:

| Method | Used for |
| --- | --- |
| Personalized PageRank | The skill map and the `pagerank` method. |
| Normalized PMI (lift) | Edge weights of the skill graph. |
| Participation coefficient | Identifying skills with links across several groups. |

If they stay in the dashboard, add them to the report's Outside Methods line, or describe them in the Methodology section.

Suggested places in the report:
- **Methodology and Results:** a short dashboard subsection with one screenshot of each tab, plus the evaluation hit rates already shown in the Compare tab.
- **Appendix:** the formulas below (fit score, title score, distinctiveness, participation coefficient).

## Running it

```bash
source .venv/bin/activate
pip install -r requirements.txt   # first time only
python dashboard.py               # http://localhost:8000
PORT=8001 python dashboard.py     # optional: other port (HOST is also configurable)
```

At startup the server loads the saved model from `data/skill_model/`. If no saved model exists, it trains one from `data/train_jobs.csv` and `results/skill_analysis/association_rules.csv`. If those files are missing as well, run `python preprocessing.py` and `python -m src.skills.skill_analysis` first.

## Hosting on Render

1. Commit and push the dashboard branch with [render.yaml](render.yaml). The Blueprint uses one web service with 2 GB of RAM.
2. Upload `data/skill-model-render.tar.gz` to private storage and create a signed HTTPS download link. The build expects a gzip archive with `skill_model/` at the top level. The prepared archive keeps the model files and just the job titles needed to name the clusters.
3. In Render, select **New → Blueprint**, connect the repository and dashboard branch, and enter the signed link as `MODEL_ARCHIVE_URL` when prompted. Review the plan price before applying the Blueprint.
4. Open the resulting `onrender.com` address, try an example profile, and share the link with your professor. The standard URL is public to anyone who has it.

Render downloads the model during a build. If the signed URL expires, set a fresh one before the next manual deploy. The already deployed dashboard can continue serving its saved copy.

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
| [src/skills/skill_recommender.py](src/skills/skill_recommender.py) | All model logic: training, the seven recommendation methods, role naming (`role_matches`) and graph roles (`graph_recommendations`). |
| [src/skills/skill_graph_analysis.py](src/skills/skill_graph_analysis.py) | Builds the skill graph and finds Louvain communities. |
| [web/index.html](web/index.html) | Single-page frontend written in plain HTML, CSS and JavaScript. It has no build step and no external libraries. |

### API

| Endpoint | Input | Output |
| --- | --- | --- |
| `GET /api/skills?q=` | search text | Up to 12 skill names: skills that start with `q` first, then skills that contain it, each group sorted by popularity. |
| `GET /api/examples` | - | Example skill profiles (data analyst, web developer, ...). |
| `GET /api/methods` | - | Label, report method names, method category, description, held-out hit rate and default flag of each method. |
| `GET /api/stats` | - | Number of postings, K-Means roles, Louvain communities and candidate skills (hero facts), the minimum skill count and the 10 most frequent skills (training-data card). |
| `POST /api/recommend` | `{"skills": [...], "method": "tfidf"}` | `skills` (top 8 from the chosen method, each with a plain-language reason), `roles` (K-Means), `graph` (nodes, edges, communities), `unknown` (input skills absent from the training vocabulary) and `stats`. |
| `POST /api/compare` | `{"skills": [...], "n": 8}` | Top-`n` skills from each of the 7 methods, offline benchmark scores and `unknown`. |

Input is validated with Pydantic: at most 30 skills of up to 80 characters each, and `n` between 1 and 20. Skill names are lower-cased and whitespace-normalized by `parse_user_skills`. The API returns skills absent from the training vocabulary in `unknown`. The minimum posting count determines which skills are eligible as recommendations. `index.html` is served with `Cache-Control: no-cache`, so a reload always shows the latest version.

## Data behind the model

The model is built from about 31.5k training postings, each with a list of skills.

- **Binary matrix** $X \in \{0,1\}^{\text{jobs} \times \text{skills}}$: which skills each posting lists.
- **TF-IDF matrix:** rare skills get more weight than generic ones.
- **Candidate skills:** skills listed in at least 20 postings (`MIN_SKILL_COUNT`). Only these can be recommended.
- **K-Means job clusters:** 34 clusters of the L2-normalized TF-IDF posting vectors, restricted to candidate skills. The model stores each cluster's centre, its size and the share of its postings that list each skill, $f_{c,s}$.
- **Skill graph:** nodes are candidate skills. Two skills are linked if they appear together in at least 5 postings and more often than chance (lift > 1). The edge weight is the normalized PMI

$$
w_{ab} = \frac{\log \text{lift}_{ab}}{-\log P(a,b)} \in (0, 1].
$$

- **Louvain communities:** groups of skills that are densely linked to each other. Each skill also gets a *community strength*: its weighted degree inside its own community, divided by the maximum in that community.

## Tab 1 - "For you"

### 0. Skills to learn next (the recommender)

`/api/recommend` calls `SkillRecommender.recommend_skills` with the method chosen in the dropdown. These are the same functions the held-out experiment evaluates.

- Every row has a reason in plain language, built by `describe` in `dashboard.py`. For example:
  - association rule confidence: "60% of postings that list python, sql, tableau also list r";
  - similarity-weighted share of the closest postings;
  - share of the user's K-Means cluster;
  - the user skills a graph method links the skill to.
- The bar shows the score relative to the top suggestion, because scores are not comparable across methods.
- Below the heading, the dashboard shows the method's report name, its method category and its held-out hit rate.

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

### 2. Your skill map (graph)

Implemented in `SkillRecommender.graph_recommendations`.

1. **Rank candidates with Personalized PageRank.** The random walk restarts at the user's skills, with damping $\alpha = 0.85$. Transition probabilities are the row-normalized NPMI weights:
   $$r = (1-\alpha)\,s + \alpha\,r\,P,\qquad P = D^{-1}W$$
   Here $s$ is uniform over the user's skills. Skills the user already has and non-candidate skills are removed. The top 400 skills by PageRank score form the pool.
2. **Classify each candidate by its graph properties.** The checks below run in order, going down the PageRank ranking until each group has 3 skills:

   | Group | Rule | Meaning |
   | --- | --- | --- |
   | **Skills from other groups** | The candidate's Louvain community contains none of the user's skills. | Opens a new skill area. |
   | **Skills that link groups** | The candidate links to user skills from at least 2 different communities, **or** its participation coefficient $P_i \ge 0.6$. | Bridge or hub skill. |
   | **Related skills** | Otherwise. | Central skill in a community the user is already in. |

   The participation coefficient measures how evenly a skill's links are spread across communities. Here $k_i$ is the weighted degree of skill $i$ and $k_{ic}$ is its total edge weight to community $c$:
   $$P_i = 1 - \sum_{c}\left(\frac{k_{ic}}{k_i}\right)^2$$
   $P_i = 0$ means all of the skill's links stay inside its own community. Values close to 1 mean it connects many communities.
3. **Explain each suggestion.** Each recommended skill gets a reason built from the graph: the user skills it is most strongly linked to, the two areas it bridges, its participation coefficient, or the new community it opens.
4. **Return a small subgraph.** The response contains the user's skills, the recommended skills and every graph edge among them. Each community is named after its 3 skills with the highest (posting count × community strength).

### Summary cards

- **Top skill to learn next:** the first skill from the chosen method.
- **Closest job cluster:** the name and match % of the top K-Means role.
- **Skill communities you span:** the number of distinct Louvain communities among the user's skills.

### Trying out a suggestion

Every suggested skill (the summary card, the "Learn next" rows and the skill-map lists) has a **+** button. It adds the skill to the input, and every view updates. For example, adding *data visualization* to python, sql, pandas and tableau raises the Data Analyst match from 32% to 45%. Each role card also shows how many of its 10 core skills the user has, as a row of dots.

## Tab 2 - "Compare methods"

`/api/compare` runs all seven methods (`METHODS`) on the same input:

| Method | Report method (Lecture / Outside) | Idea |
| --- | --- | --- |
| `rules` | Association Rules, Apriori Algorithm (Lecture) | Mined "A → B" rules whose antecedent the user has, ranked by confidence. |
| `tfidf` | TF-IDF, Cosine Similarity (Outside) | Similarity-weighted skill demand among the 50 most similar postings (TF-IDF cosine). |
| `svd` | Truncated SVD, Cosine Similarity (Outside) | The same, but similarity is computed in a 50-dimensional SVD space. |
| `kmeans` | K-Means Clustering (Lecture) | Skill frequencies in the user's nearest job cluster. |
| `louvain` | Louvain Algorithm (Lecture), optimizing Modularity (Outside) | The user's share of each community × the skill's community strength. |
| `graph_neighbors` | Skill co-occurrence graph, NPMI (Additional) | Summed edge weight to the user's skills × the number of user skills it connects to. |
| `pagerank` | Personalized PageRank (Additional) | Personalized PageRank (as above). |

- **Heatmap:** shows the rank each method gives a skill. Skills are ordered by how many methods recommend them.
- **Training data:** the number of training postings, the minimum skill count for recommendations (20), and the 10 most frequent skills with their share of postings. This matches the report's *Data and Exploratory Analysis* section.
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
- **Skill map:** a force-directed SVG layout written by hand, with no D3 dependency. The layout is computed before it is shown, so the map appears already settled. Each step of the computation:
  - pushes every pair of nodes apart (inverse-square repulsion, plus extra push when they overlap);
  - pulls linked nodes towards a rest length that is shorter for stronger NPMI weights;
  - pulls each node gently towards an anchor point for its community, with anchors placed on an ellipse, so communities form visible groups;
  - applies velocity damping and a cooling factor `alpha` that slows the layout to a stop.

  Visual encoding:

  | Element | Encoding |
  | --- | --- |
  | Node colour | Louvain community (one flat colour per community). |
  | Node size | √(number of postings listing the skill). |
  | User skills | Filled circles with a bold label. |
  | Suggested skills | White circles with a coloured outline. |
  | Edges | Straight grey lines. Width and opacity follow the NPMI weight. |

  Interaction:
  - Hovering a node dims everything except its neighbours and shows a tooltip (group, community, reason, number of postings).
  - Nodes can be dragged; only dragging is animated.
  - Hovering a recommendation in the lists below the map highlights it on the map.
- **Safety:** all text is inserted with DOM APIs (`textContent` / `append`), never as HTML.

## Known limitations

- Fit percentages are cosine similarities to cluster centres. They show how close the user is to each cluster, not the chance of being hired.
- Role names are inferred from posting titles. Clusters with very mixed titles can get generic names.
- Community names come from the most frequent skills in each community, so they can contain near-duplicates (e.g. "communication · communication skills").
- The map is laid out once per request; it is not re-laid out when the window is resized.
