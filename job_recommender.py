# Content based filtering

# 1. Option: Jaccard Similarity - Jobs and the user input are sets of skills
# 2. Option: TF-IDF + Cosine Similarity to represent each job as a weighted skill vector
#             Common skills get lower weight + specific skills get higher weight
# 3. Option: MinHash + LSH
# 4. Option: Node2Vec, build a graph with node = skill; edge = two skills appear together in the same job,
#            edge weight = how often they appear together
#            then compute the cosine similarity -> recommends then jobs close to the skill cluster
