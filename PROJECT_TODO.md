# Job–Skill Recommender: Project To-Do

## Project objective

Build and evaluate a system that helps a user:

1. discover skills that complement skills they already have;
2. find job postings that match their current skill profile;
3. understand which skills are missing for a selected job;
4. explore how skills form related communities in the job market.

The final project should make the course methods essential to the solution rather than using them only for an extra plot.

### Methods to identify clearly in the report

- **Course topic 1 — frequent items:** Apriori frequent itemsets and association rules for recommending skills.
- **Course topic 2 — graph clustering:** Louvain community detection and modularity on a skill co-occurrence graph.
- **Outside-lecture method:** use one clearly identified method such as Personalized PageRank for graph recommendations, SVD for latent similarity, or normalized PMI for graph construction. Personalized PageRank is the preferred addition because it integrates naturally with the graph analysis.
- **Supporting method:** TF-IDF job similarity can remain as a strong baseline, but it does not count as one of the main course topics.

## Recommended final scope

### Must have

- Correct and document graph construction.
- Analyze Louvain communities with more than one quality number.
- Implement skill recommendations using association rules, TF-IDF, and a graph method.
- Implement job recommendations with matched and missing skills.
- Evaluate all recommendation methods on held-out jobs.
- Produce a small set of readable, report-ready visualizations.
- Supply a documented notebook that reproduces the main results.

### Should have

- Personalized PageRank or a weighted graph-neighbor recommender.
- Graph threshold and Louvain resolution sensitivity analysis.
- A hybrid recommender combining the strongest similarity and graph scores.
- Community summaries and central/bridge-skill tables.
- An interactive visualization or small dashboard.

### Could have

- Spectral clustering as a comparison with Louvain.
- Girvan–Newman on a small example subgraph.
- Skill association paths between a user's profile and a target job.
- Filters by job location, seniority, or job type.

Do not implement every optional graph algorithm unless the must-have system and its evaluation are already complete.

---

## 1. Data and split integrity

- [ ] Document the original dataset source, license, size, fields, and collection period.
- [ ] Document every preprocessing step and the number of rows removed by each step.
- [ ] Confirm that `job_link` is unique before splitting.
- [ ] Confirm that skills are normalized and unique within each job.
- [x] Make the job–skill matrix explicitly binary, including for duplicate input labels.
- [ ] Use separate train, validation, and test sets:
  - training: fit rules, TF-IDF/SVD, graph, and communities;
  - validation: choose thresholds, graph resolution, PageRank settings, and hybrid weights;
  - test: perform the final comparison once.
- [ ] Do not select the default method from test-set results. Currently `SkillRecommender` reads `evaluation_summary.json` and selects its best method; replace this with a method selected using validation data or an explicit configuration value.
- [ ] Check train/validation/test overlap using both `job_link` and identical normalized skill profiles.
- [ ] Record dataset and split sizes in a reproducible summary file.

## 2. Correct and improve the skill graph

Current implementation: `skill_graph_analysis.py` builds an undirected skill co-occurrence graph, uses positive PMI as its edge weight, and applies Louvain.

### 2.1 Graph construction

- [ ] Keep the graph undirected because co-occurrence is symmetric.
- [ ] Keep nodes restricted to skills with enough training observations.
- [x] Decouple `MIN_SKILL_COUNT` and `MIN_PAIR_COUNT`.
  - The current values are both 20.
  - A skill appearing exactly 20 times can only connect to another skill if the pair appears in all 20 jobs.
  - This contributes to the current 2,216 isolated nodes.
- [ ] Evaluate candidate pair thresholds such as 3, 5, 10, and 20.
- [x] Calculate and store the following attributes for every retained edge:
  - pair count;
  - pair support;
  - confidence in both directions;
  - lift;
  - PMI;
  - normalized PMI (NPMI).
- [x] Prefer NPMI or a reliability-adjusted weight over unbounded raw PMI.
- [ ] Consider retaining only the top `k` reliable neighbors per skill so the graph stays sparse and useful.
- [x] Make the chosen edge weight explicit with names such as `strength` and `distance`.
- [x] For shortest-path algorithms, convert strength to distance, for example:

  ```text
  distance = 1 / (epsilon + strength)
  ```

  Do not pass PMI strength directly as a shortest-path distance.
- [x] Save the exact graph parameters and random seed alongside the outputs.

### 2.2 Graph threshold experiment

- [ ] For every candidate graph configuration, record:
  - node and edge counts;
  - graph density;
  - isolate count and percentage;
  - number of connected components;
  - largest connected-component size;
  - average degree and weighted degree;
  - transitivity and average clustering coefficient;
  - Louvain community count;
  - modularity;
  - validation Recall@10 from the graph recommender.
- [ ] Choose graph parameters using validation recommendation performance, coverage, stability, and interpretability—not modularity alone.
- [ ] Save results to `results/graph_analysis/graph_parameter_sensitivity.csv`.
- [ ] Plot graph coverage, modularity, and Recall@10 against the graph parameters.

### 2.3 Optional stronger edge validation

- [ ] If time permits, investigate a likelihood-ratio or chi-square independence test for skill pairs.
- [ ] If testing many pairs, apply a multiple-testing correction.
- [ ] Treat this as an optional technically advanced extension, not a prerequisite for the final system.

## 3. Louvain community analysis

- [ ] Run Louvain with several resolution values, for example 0.5, 0.75, 1.0, 1.25, and 1.5.
- [ ] Run each useful resolution with several seeds.
- [ ] Save modularity, community count, and community-size distribution for every run.
- [ ] Measure stability between repeated runs using adjusted Rand index or normalized mutual information.
- [ ] Select the final resolution using validation results and community interpretability.
- [ ] Document that Louvain is heuristic and that modularity has a resolution limitation.
- [x] Save a `community_summary.csv` containing:
  - community ID;
  - number of skills;
  - total skill frequency;
  - internal edge weight;
  - external edge weight;
  - internal density or conductance;
  - top representative skills;
  - top bridge skills.
- [ ] Generate descriptive community labels from top skills, but keep the underlying numeric IDs.
- [ ] Include several representative communities in the report rather than listing every community.

## 4. Skill-level graph analysis

- [x] Save `skill_graph_metrics.csv` with:
  - skill;
  - number of jobs;
  - support;
  - community ID;
  - unweighted degree;
  - weighted degree;
  - within-community weighted degree;
  - external weighted degree;
  - local clustering coefficient;
  - participation coefficient;
  - approximate betweenness centrality.
- [x] Use sampled betweenness for the full graph if exact computation is too expensive.
- [x] Use edge strength converted to distance when computing weighted betweenness.
- [ ] Interpret the measures consistently:
  - high weighted degree: core ecosystem skill;
  - high within-community degree: representative specialist skill;
  - high betweenness/participation: bridge or transferable skill;
  - high clustering coefficient: member of a cohesive toolkit.
- [ ] Check whether generic soft skills dominate the graph and decide whether to:
  - retain and discuss them;
  - classify technical and soft skills separately;
  - provide a user-facing technical-only filter.

## 5. Skill recommender

The interface should accept a set of known skills and return ranked missing skills with understandable explanations.

### 5.1 Existing baselines

- [ ] Keep association-rule recommendations as the frequent-items method.
- [ ] Keep TF-IDF nearest-job recommendations as a strong baseline.
- [ ] Keep SVD only if it adds value in evaluation or is used as the identified outside method.
- [ ] Keep K-Means only if its purpose and contribution are clear; otherwise reduce project scope.

### 5.2 Correct the current Louvain recommender

The existing Louvain score uses the user's community share multiplied by a skill's internal community strength. It discards the direct edges between the user's skills and each candidate. Users with different skills in the same community therefore receive nearly identical results.

- [ ] Keep the current Louvain method as a baseline, but rename it clearly, such as `community_degree`.
- [x] Add a direct weighted-neighbor recommender:

  ```text
  score(candidate) = sum(edge strength from each known skill to candidate)
  ```

- [x] Reward candidates connected to several different input skills.
- [ ] Penalize unreliable low-count edges.
- [x] Exclude skills the user already supplied.
- [x] Return an explanation naming the strongest input-to-candidate edges.

### 5.3 Personalized PageRank — preferred outside method

- [x] Seed Personalized PageRank at all recognized user skills.
- [x] Normalize seed weights so a user with more input skills does not automatically receive larger scores.
- [x] Exclude the input skills from the returned results.
- [ ] Tune damping factor and graph-weight configuration using validation data.
- [x] Explain recommendations using direct and multi-step graph connections.
- [x] Add `pagerank` to the evaluation methods.

### 5.4 Hybrid recommender

- [ ] Normalize TF-IDF and graph scores to comparable scales.
- [ ] Implement:

  ```text
  hybrid_score = alpha * tfidf_score + (1 - alpha) * graph_score
  ```

- [ ] Tune `alpha` using validation data.
- [ ] Compare the hybrid against each individual component.
- [ ] Use the hybrid as the default only if it improves test performance or offers a clearly justified diversity/coverage benefit.

### 5.5 Recommendation output

- [ ] Return for every suggested skill:
  - skill name;
  - score;
  - number of training jobs containing it;
  - support;
  - method;
  - explanation;
  - community label or ID;
  - strongest related user skill(s).
- [ ] Handle unknown input skills gracefully.
- [ ] Distinguish “unknown skill” from “known but isolated skill.”
- [ ] Avoid presenting co-occurrence as causation or as a prerequisite relation.

## 6. Job recommender

The repository already supports job recommendations through similarity, matched skills, missing skills, and coverage. Extend it into a polished project feature.

### 6.1 Ranking

- [ ] Keep TF-IDF and/or SVD job similarity as baselines.
- [x] Compare at least these job-ranking scores:
  - cosine similarity between user and job skill vectors;
  - skill coverage: matched job skills divided by required job skills;
  - weighted coverage using skill rarity or importance;
  - optional hybrid of similarity and coverage.
- [x] Avoid ranking jobs highly because of only one generic skill by using rarity-weighted coverage.
- [ ] Decide how to handle jobs with very long skill lists.
- [ ] Deduplicate equivalent postings before returning results.

### 6.2 Skill gaps

- [x] For every recommended job, return:
  - matched skills;
  - missing skills;
  - skill coverage;
  - similarity score;
  - job title, company, location, level, and link when available.
- [ ] Rank missing skills using demand and relationship to the user's known skills.
- [ ] Separate high-priority gaps from optional/weakly related gaps.
- [ ] If using graph paths, call them **skill association paths**, not learning or prerequisite paths.

### 6.3 User filters

- [x] Add optional location filtering.
- [x] Add optional job-level filtering.
- [x] Add optional job-type filtering.
- [ ] Ensure filters are applied before final ranking or explain any post-ranking behavior.

### 6.4 Explanations

- [x] Produce concise explanations such as:

  ```text
  6 of 9 job skills matched. The largest gaps are Docker and Kubernetes;
  both are strongly connected to your AWS and CI/CD skills.
  ```

- [x] Show why a job was ranked rather than showing only a numeric similarity.

## 7. Evaluation

### 7.1 Skill recommendation protocol

- [ ] Continue hiding a reproducible fraction of skills from held-out job postings.
- [ ] Evaluate only candidates available to the trained model, while also reporting target recoverability.
- [ ] Report:
  - Precision@K;
  - Recall@K;
  - Hit Rate@K;
  - recoverable Recall@K;
  - mean number of returned recommendations;
  - query coverage;
  - catalog coverage.
- [ ] Add NDCG@K or mean reciprocal rank if recommendations are treated as ranked results.
- [ ] Report confidence intervals, standard deviation over repeated masks, or bootstrap intervals where practical.
- [ ] Compare at least:
  - association rules;
  - TF-IDF;
  - community-degree baseline;
  - graph neighbor or Personalized PageRank;
  - hybrid, if implemented.
- [ ] Analyze performance separately for:
  - one input skill versus several input skills;
  - technical versus soft skills;
  - frequent versus rare target skills;
  - connected versus isolated input skills.

### 7.2 Job recommendation evaluation

- [ ] Create a held-out-job retrieval experiment: treat a subset of a job's skills as the user profile and check whether the originating or similar job appears near the top.
- [ ] Report Recall@K or mean reciprocal rank for job retrieval.
- [ ] Add a small qualitative evaluation with several realistic user profiles.
- [ ] Inspect failure cases, including generic recommendations and jobs ranked from weak overlap.

### 7.3 Ablation and sensitivity

- [ ] Compare PMI and NPMI graph weights.
- [ ] Compare graph results with and without top-`k` edge pruning.
- [ ] Compare direct-neighbor, community, and PageRank graph scores.
- [ ] Show how isolate percentage affects graph recommendation coverage.
- [ ] Do not overfill the final report with every run; put detailed tables in the notebook or appendix.

## 8. Visualizations

### 8.1 Static report figures

- [ ] Replace the current “70 most frequent skills” network with a more readable selection.
- [ ] Produce one overview graph using the largest connected component or the most important communities.
- [ ] Scale node size using log job frequency or weighted degree.
- [ ] Color nodes by Louvain community.
- [ ] Scale edge width using NPMI or the selected edge strength.
- [ ] Use transparency and an edge threshold to reduce clutter.
- [ ] Add a community legend or label community centers.
- [ ] Produce one ego-network example around a recognizable skill such as Python, SQL, AWS, or JavaScript.
- [ ] Produce a community-size distribution figure.
- [ ] Produce a graph-threshold sensitivity figure.
- [ ] Produce a recommendation-method comparison figure with uncertainty where possible.

### 8.2 Interactive visualization — recommended if time permits

- [ ] Build a lightweight visualization with Streamlit plus PyVis/Plotly, or another tool already understood by the team.
- [ ] Allow the user to enter known skills.
- [ ] Highlight recognized input skills.
- [ ] Display recommended skills and the graph edges explaining them.
- [ ] Allow filtering by community, minimum edge strength, and maximum node count.
- [ ] Show node details on hover:
  - job frequency;
  - community;
  - weighted degree;
  - betweenness;
  - recommendation score.
- [ ] Let the user select a job and highlight matched and missing skills.
- [ ] Keep the default graph small enough to remain readable and responsive.
- [ ] Ensure that all primary results can still be reproduced without launching the dashboard.

### 8.3 Visualization cautions

- [ ] Do not use one dense full-graph plot as evidence of community quality.
- [ ] Do not assign unique colors to thousands of singleton communities.
- [ ] Do not use constant node and edge sizes when frequency and strength are important.
- [ ] Ensure plots have readable labels, legends, titles, and definitions.

## 9. Code quality and reproducibility

- [ ] Add type hints to public graph and recommender functions.
- [ ] Add concise docstrings defining inputs, outputs, and edge-weight meaning.
- [ ] Move major thresholds into a configuration object or command-line arguments.
- [ ] Save configuration with every experiment.
- [ ] Add tests for:
  - [x] binary matrix construction;
  - pair counts on a tiny example;
  - [x] PMI/NPMI calculations;
  - isolate handling;
  - deterministic Louvain output with a fixed seed;
  - exclusion of known skills from recommendations;
  - empty and unknown user input;
  - train/test overlap checks.
- [ ] Add a small synthetic dataset test where the expected communities are obvious.
- [ ] Update the README so descriptions match the actual implemented methods.
- [ ] Pin or record package versions for the submitted environment.
- [ ] Provide one command or notebook sequence that regenerates all required results.
- [ ] Avoid requiring the original very large raw dataset merely to run the demonstration; include processed data if submission size permits.

## 10. Notebook appendix

- [ ] Create a clean final notebook instead of relying only on scripts.
- [ ] Make the notebook executable from top to bottom.
- [ ] Include:
  1. project question and method outline;
  2. data loading and preprocessing summary;
  3. train/validation/test split;
  4. Apriori and association-rule results;
  5. graph construction and parameter choice;
  6. Louvain results and modularity;
  7. graph metrics and community examples;
  8. skill recommendation examples;
  9. job recommendation examples;
  10. quantitative evaluation;
  11. failure analysis and limitations;
  12. group-member contributions;
  13. instructions for running the code/dashboard.
- [ ] Keep large intermediate tables collapsed or saved to files rather than printing thousands of rows.
- [ ] Fix all random seeds and state where they are used.

## 11. Report checklist

The report has a strict character limit, so it should explain decisions and results rather than re-teaching algorithms from the lectures.

- [ ] Begin with a concise project summary:
  - problem;
  - data;
  - course methods;
  - outside method;
  - main result.
- [ ] Motivate why job and skill recommendation is a relevant problem.
- [ ] State the research question clearly, for example:

  > Can frequent-item and skill-graph methods recover relevant missing skills and improve explainable job recommendations?

- [ ] Explain why skills and co-occurrences satisfy the graph representation.
- [ ] Explain why Apriori and Louvain are applicable.
- [ ] Identify the outside method explicitly and explain it briefly.
- [ ] Report preprocessing and split sizes.
- [ ] Justify graph thresholds using the sensitivity experiment.
- [ ] Present quantitative recommendation results.
- [ ] Include at least one qualitative success and one failure case.
- [ ] Discuss why methods performed differently.
- [ ] Discuss limitations:
  - co-occurrence does not establish prerequisites;
  - noisy or overly broad skill labels;
  - popularity bias;
  - isolated and rare skills;
  - job-posting requirements may be incomplete;
  - dataset geography and time period may limit generalization.
- [ ] State whether the method was successful using both performance and coverage.
- [ ] Keep algorithm derivations and large result tables in the notebook/appendix.

## 12. Suggested implementation order

### Phase 1 — correctness and baselines

- [ ] Add split-integrity checks and validation data.
- [ ] Make the job–skill matrix explicitly binary.
- [ ] Preserve pair counts and edge statistics.
- [ ] Save graph summary metrics.
- [ ] Reproduce current recommendation evaluation as a baseline.

### Phase 2 — improved graph

- [ ] Implement NPMI and graph-parameter sensitivity.
- [ ] Select a final graph using validation data.
- [ ] Add Louvain resolution/stability analysis.
- [ ] Save skill and community metric tables.

### Phase 3 — recommenders

- [ ] Implement direct graph-neighbor recommendations.
- [ ] Implement Personalized PageRank if selected as the outside method.
- [ ] Improve job ranking and skill-gap explanations.
- [ ] Implement and tune the hybrid method if it is justified.

### Phase 4 — evaluation and visualization

- [ ] Run final skill and job recommendation evaluations.
- [ ] Analyze failure cases.
- [ ] Produce final static figures.
- [ ] Build the interactive explorer if core evaluation is complete.

### Phase 5 — submission

- [ ] Create and run the final notebook from a clean environment.
- [ ] Update the README and run instructions.
- [ ] Write the report around the research question and main findings.
- [ ] Add the group contribution outline.
- [ ] Verify that all submitted paths and data files work on another machine.

## Definition of done

The project is ready when:

- the graph can be regenerated from training data with saved parameters;
- graph construction and Louvain choices are supported by validation evidence;
- skill recommendations include at least one course method and one graph-native method;
- job recommendations show matched and missing skills with explanations;
- final results come from an untouched test set;
- the notebook runs from top to bottom;
- the report clearly identifies two course topics and one outside method;
- the main visualizations are readable and directly support conclusions;
- limitations and unsuccessful results are discussed honestly.
