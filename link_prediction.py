"""
Laboratory Examination 3: Link Prediction
==========================================

Implements link prediction on an undirected graph G(V, E) using:
    1. Jaccard's Coefficient (JC)
    2. Katz's Score (KS_beta), beta = 0.1, path lengths l = 2..6

No external graph libraries are used (no networkx / igraph / graph-tool).
Only Python standard-library data structures (dict, set, list, tuple) are
used, and all graph algorithms are implemented from scratch.

-------------------------------------------------------------------------
Graph representation
-------------------------------------------------------------------------
The graph is stored as an adjacency list:

    adjacency = {
        node: set_of_neighbor_nodes,
        ...
    }

Using a set of neighbors per node gives O(1) average membership tests,
which is what the Jaccard and Katz calculations rely on, and automatically
prevents duplicate edges / self edges from being stored twice.

-------------------------------------------------------------------------
Nonexistent edges  U - E
-------------------------------------------------------------------------
U is the set of every possible undirected pair of distinct vertices in V.
E is the set of edges that actually appear in the dataset.
U - E is therefore every pair of vertices that is NOT already connected.
Each undirected edge is represented consistently as (min(u, v), max(u, v))
so that (1, 5) and (5, 1) are never stored as two different edges.

-------------------------------------------------------------------------
Jaccard's Coefficient
-------------------------------------------------------------------------
For a candidate edge e = <v1, v2>:

    JC(e) = |Gamma(v1) ^ Gamma(v2)| / |Gamma(v1) v Gamma(v2)|

where Gamma(v) is the neighbor set of v. If the union is empty (both
vertices are isolated, i.e. degree 0), JC is defined to be 0 to avoid a
division by zero.

-------------------------------------------------------------------------
Katz's Score
-------------------------------------------------------------------------
    KS_beta(e) = sum_{l=2}^{6} beta^l * |paths_l(v1, v2)|

where beta = 0.1 and paths_l(v1, v2) is the number of length-l
connections between v1 and v2, counted the standard way this quantity is
computed in the link-prediction literature (Liben-Nowell & Kleinberg):
via repeated propagation along the adjacency list, which is exactly what
raising the adjacency matrix to the l-th power computes. This counts
walks of length l (a walk may revisit a vertex), because:
  (a) that is the standard, well-defined notion used in the Katz measure
      (it is what (A^l)_{v1,v2} counts), and
  (b) exhaustively enumerating *simple* paths of length up to 6 between
      every one of the ~47,000 candidate pairs in a 327-node / 5,818-edge
      graph is combinatorially explosive and not what the formula is
      computed as in practice.
This is counted with a BFS-style dynamic-programming propagation
(count_paths / _propagate_walk_counts below), as the project statement
suggests ("BFS may be used").

-------------------------------------------------------------------------
"""

import sys
from collections import defaultdict

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
DATASET_FILE = "contact-high-school-proj-graph.txt"
BETA = 0.1                 # beta for Katz's score, fixed by the project spec
MAX_PATH_LENGTH = 6        # Katz's score sums path lengths l = 2 .. 6
MIN_PATH_LENGTH = 2
DEFAULT_K = 50              # default number of top-ranked edges to output
JACCARD_OUTPUT_FILE = "Jaccard.txt"
KATZ_OUTPUT_FILE = "Katz.txt"


# ---------------------------------------------------------------------
# Part 1: Dataset loading and graph construction
# ---------------------------------------------------------------------
def load_graph(filepath):
    """
    Read the dataset file (lines of the form "i j w") and return:
        V: a set of all vertex ids encountered
        E: a set of edges, each represented as (min(i, j), max(i, j))

    The edge weight w is read but ignored, per the project requirements
    (every edge weight is treated as 1 / unweighted).
    """
    V = set()
    E = set()
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            i, j = int(parts[0]), int(parts[1])
            # w = parts[2]  # weight is present but intentionally ignored

            if i == j:
                # No self edges allowed in this project.
                continue

            V.add(i)
            V.add(j)
            # Store the edge in a canonical (min, max) form so that an
            # undirected edge is never counted/stored twice.
            E.add((min(i, j), max(i, j)))
    return V, E


def build_adjacency_list(V, E):
    """
    Build the adjacency-list representation of the undirected graph:
        adjacency[v] = set of neighbors of v

    Every vertex in V gets an entry (possibly an empty set, for an
    isolated vertex), and every edge (u, v) in E is stored in both
    directions, since the graph is undirected.
    """
    adjacency = {v: set() for v in V}
    for (u, v) in E:
        adjacency[u].add(v)
        adjacency[v].add(u)
    return adjacency


def degree(adjacency, v):
    """Return d(v) = |{e in E : v is an end vertex of e}|."""
    return len(adjacency[v])


# ---------------------------------------------------------------------
# Part 2: Candidate ("nonexistent edge") generation  ->  U - E
# ---------------------------------------------------------------------
def generate_nonexistent_edges(V, E):
    """
    Generate U - E: every undirected pair of distinct vertices that is
    NOT already an edge in E.

    U is implicitly "all possible undirected pairs of distinct
    vertices" -- we never materialize all of U, we just walk over all
    pairs and keep the ones that are not already in E, which is
    equivalent and far cheaper than building U and then subtracting E.
    """
    nodes = sorted(V)
    nonexistent = []
    n = len(nodes)
    for a in range(n):
        for b in range(a + 1, n):
            u, v = nodes[a], nodes[b]
            edge = (u, v)  # already in (min, max) form since nodes is sorted
            if edge not in E:
                nonexistent.append(edge)
    return nonexistent


# ---------------------------------------------------------------------
# Jaccard's Coefficient
# ---------------------------------------------------------------------
def calculate_jaccard(adjacency, v1, v2):
    """
    JC(e) = |Gamma(v1) intersect Gamma(v2)| / |Gamma(v1) union Gamma(v2)|

    Returns 0.0 if the union of neighbor sets is empty (both vertices
    have degree 0), to avoid dividing by zero.
    """
    gamma_v1 = adjacency[v1]
    gamma_v2 = adjacency[v2]

    intersection_size = len(gamma_v1 & gamma_v2)
    union_size = len(gamma_v1 | gamma_v2)

    if union_size == 0:
        return 0.0
    return intersection_size / union_size


def calculate_all_jaccard_scores(adjacency, candidate_edges):
    """Compute JC(e) for every candidate edge e in candidate_edges."""
    scores = {}
    for (u, v) in candidate_edges:
        scores[(u, v)] = calculate_jaccard(adjacency, u, v)
    return scores


# ---------------------------------------------------------------------
# Katz's Score
# ---------------------------------------------------------------------
def _propagate_walk_counts(adjacency, source, max_length):
    """
    For a single source vertex, compute, for every length
    l = 1 .. max_length, the number of walks of length exactly l from
    `source` to every other vertex.

    This is done with simple dynamic programming / BFS-style
    propagation along the adjacency list (equivalent to repeatedly
    multiplying the adjacency matrix by a vector, but implemented with
    plain dict/list structures, no matrix library):

        counts[1][v]  = 1 if (source, v) is an edge, else 0
        counts[l][v]  = sum over neighbors n of v of counts[l-1][n]

    Returns a dict: counts_by_length[l] = {vertex: walk_count}
    (only vertices with a nonzero walk count are stored, for speed).
    """
    counts_by_length = {}

    # Length-0 "walk": just standing on the source vertex.
    current = {source: 1}

    for length in range(1, max_length + 1):
        nxt = defaultdict(int)
        for node, ways in current.items():
            for neighbor in adjacency[node]:
                nxt[neighbor] += ways
        current = dict(nxt)
        counts_by_length[length] = current

    return counts_by_length


def count_paths(adjacency, v1, v2, length):
    """
    Return |paths_length(v1, v2)|: the number of length-`length`
    walks between v1 and v2 (see module docstring for why walks, i.e.
    the standard matrix-power definition, are used).

    This is a convenience wrapper used by the tests; the full Katz
    computation below uses _propagate_walk_counts directly once per
    source vertex for efficiency, rather than calling this repeatedly.
    """
    counts_by_length = _propagate_walk_counts(adjacency, v1, length)
    return counts_by_length.get(length, {}).get(v2, 0)


def calculate_katz_for_source(adjacency, source, beta, min_length, max_length):
    """
    Compute KS_beta(source, v) for every vertex v, using a single
    propagation pass from `source` (much faster than recomputing the
    walk counts from scratch for every candidate edge).

    Returns: {v: katz_score} for every v reachable within max_length
    steps (vertices never reached contribute 0 and are simply absent).
    """
    counts_by_length = _propagate_walk_counts(adjacency, source, max_length)

    katz_scores = defaultdict(float)
    for length in range(min_length, max_length + 1):
        weight = beta ** length
        for v, num_walks in counts_by_length.get(length, {}).items():
            katz_scores[v] += weight * num_walks
    return katz_scores


def calculate_all_katz_scores(adjacency, V, beta=BETA,
                               min_length=MIN_PATH_LENGTH,
                               max_length=MAX_PATH_LENGTH):
    """
    Compute KS_beta(e) for every pair (u, v), u < v, in the graph (both
    existing and nonexistent edges -- the caller filters down to the
    candidate/nonexistent edges it actually needs).

    Returns a dict: {(u, v): katz_score} with u < v.
    """
    scores = {}
    for source in sorted(V):
        per_source_scores = calculate_katz_for_source(
            adjacency, source, beta, min_length, max_length
        )
        for v, score in per_source_scores.items():
            if v > source:
                scores[(source, v)] = score
            elif v < source:
                # Already computed (or will be) as (v, source); the
                # walk count is symmetric in an undirected graph, so
                # skip to avoid redundant work / storage.
                continue
            # v == source is skipped automatically (no self edges)
    return scores


# ---------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------
def rank_edges(scores_by_edge, k=None):
    """
    Sort edges by non-increasing score (largest score first). If `k`
    is given, only the top k edges are returned; otherwise every edge
    is returned in ranked order.
    """
    ranked = sorted(scores_by_edge.items(), key=lambda item: item[1], reverse=True)
    if k is not None:
        ranked = ranked[:k]
    return ranked


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------
def write_results(ranked_edges, filepath, score_name):
    """
    Write ranked (edge, score) pairs to a text file, one per line:
        rank  v1  v2  score
    """
    with open(filepath, "w") as f:
        f.write(f"# Top {len(ranked_edges)} nonexistent edges ranked by {score_name} "
                f"(non-increasing order)\n")
        f.write(f"# rank\tv1\tv2\t{score_name}\n")
        for rank, ((v1, v2), score) in enumerate(ranked_edges, start=1):
            f.write(f"{rank}\t{v1}\t{v2}\t{score:.10f}\n")


# ---------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------
def main(dataset_path=DATASET_FILE, k=DEFAULT_K,
         jaccard_out=JACCARD_OUTPUT_FILE, katz_out=KATZ_OUTPUT_FILE):
    # Part 1: load dataset and build the graph
    V, E = load_graph(dataset_path)
    adjacency = build_adjacency_list(V, E)

    print(f"Loaded graph: |V| = {len(V)}, |E| = {len(E)}")

    # Candidate edges: U - E
    nonexistent_edges = generate_nonexistent_edges(V, E)
    print(f"|U - E| (nonexistent edges) = {len(nonexistent_edges)}")

    # Part 2a: Jaccard's coefficient for every nonexistent edge
    jaccard_scores = calculate_all_jaccard_scores(adjacency, nonexistent_edges)
    ranked_jaccard = rank_edges(jaccard_scores, k=k)
    write_results(ranked_jaccard, jaccard_out, "JC")
    print(f"Wrote top {len(ranked_jaccard)} edges by Jaccard's Coefficient to {jaccard_out}")

    # Part 2b: Katz's score for every nonexistent edge
    all_katz_scores = calculate_all_katz_scores(adjacency, V)
    nonexistent_set = set(nonexistent_edges)
    katz_scores = {edge: score for edge, score in all_katz_scores.items()
                   if edge in nonexistent_set}
    # Any nonexistent edge with zero walks of length 2..6 between its
    # endpoints never appears in all_katz_scores (it was never reached
    # by the propagation); explicitly record it with a score of 0.0 so
    # ranking/output does not silently drop it.
    for edge in nonexistent_edges:
        katz_scores.setdefault(edge, 0.0)

    ranked_katz = rank_edges(katz_scores, k=k)
    write_results(ranked_katz, katz_out, "KS_beta")
    print(f"Wrote top {len(ranked_katz)} edges by Katz's Score to {katz_out}")

    return {
        "V": V,
        "E": E,
        "nonexistent_edges": nonexistent_edges,
        "jaccard_scores": jaccard_scores,
        "katz_scores": katz_scores,
    }


if __name__ == "__main__":
    # Optional CLI usage: python link_prediction.py [K] [dataset_path]
    cli_k = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_K
    cli_dataset = sys.argv[2] if len(sys.argv) > 2 else DATASET_FILE
    main(dataset_path=cli_dataset, k=cli_k)
