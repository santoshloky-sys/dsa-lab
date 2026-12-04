"""
Unit tests for link_prediction.py

Covers:
    1. Graph loading
    2. Undirected adjacency-list construction
    3. Degree calculation
    4. Generation of nonexistent edges (U - E)
    5. Jaccard calculation on a small, manually-verifiable graph
    6. Katz calculation on a small, manually-verifiable graph
    7. Ranking order (non-increasing)
    8. Output generation (Jaccard.txt / Katz.txt format)

Run with:  python3 -m unittest test_link_prediction.py -v
"""

import math
import os
import tempfile
import unittest

from link_prediction import (
    load_graph,
    build_adjacency_list,
    degree,
    generate_nonexistent_edges,
    calculate_jaccard,
    calculate_all_jaccard_scores,
    count_paths,
    calculate_all_katz_scores,
    rank_edges,
    write_results,
    main,
)


# -------------------------------------------------------------------------
# A small, hand-verifiable graph used by several tests below:
#
#       1 - 2 - 3
#           | \ |
#           4 --+
#           |
#           5
#
# Edges: (1,2) (2,3) (2,4) (3,4) (4,5)
# -------------------------------------------------------------------------
SMALL_EDGE_LINES = [
    "1 2 7",
    "2 3 1",
    "2 4 5",
    "3 4 2",
    "4 5 9",
]


def _write_temp_dataset(lines):
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
    tmp.write("\n".join(lines) + "\n")
    tmp.close()
    return tmp.name


def _brute_force_walk_count(adjacency, start, end, length):
    """
    Independent (non-DP, recursive) brute-force count of the number of
    walks of exactly `length` edges from `start` to `end`, allowing
    vertices to be revisited. Used only in tests, to cross-check the
    main implementation's propagation-based counting without re-using
    the same code path.
    """
    def recurse(current, remaining):
        if remaining == 0:
            return 1 if current == end else 0
        total = 0
        for neighbor in adjacency[current]:
            total += recurse(neighbor, remaining - 1)
        return total

    return recurse(start, length)


class TestGraphLoading(unittest.TestCase):
    def setUp(self):
        self.path = _write_temp_dataset(SMALL_EDGE_LINES)

    def tearDown(self):
        os.remove(self.path)

    def test_vertices_and_edges_loaded(self):
        V, E = load_graph(self.path)
        self.assertEqual(V, {1, 2, 3, 4, 5})
        self.assertEqual(E, {(1, 2), (2, 3), (2, 4), (3, 4), (4, 5)})

    def test_edge_weight_is_ignored(self):
        # Two datasets differing only in edge weight must produce the
        # exact same edge set.
        path_a = _write_temp_dataset(["1 2 1"])
        path_b = _write_temp_dataset(["1 2 999"])
        try:
            _, E_a = load_graph(path_a)
            _, E_b = load_graph(path_b)
            self.assertEqual(E_a, E_b)
        finally:
            os.remove(path_a)
            os.remove(path_b)

    def test_self_edges_are_dropped(self):
        path = _write_temp_dataset(["1 1 5", "1 2 3"])
        try:
            V, E = load_graph(path)
            self.assertNotIn((1, 1), E)
            self.assertEqual(E, {(1, 2)})
        finally:
            os.remove(path)

    def test_duplicate_direction_not_double_counted(self):
        # "2 1 w" and "1 2 w" must be treated as the same undirected edge.
        path = _write_temp_dataset(["1 2 3", "2 1 8"])
        try:
            V, E = load_graph(path)
            self.assertEqual(E, {(1, 2)})
        finally:
            os.remove(path)


class TestAdjacencyAndDegree(unittest.TestCase):
    def setUp(self):
        self.path = _write_temp_dataset(SMALL_EDGE_LINES)
        self.V, self.E = load_graph(self.path)
        self.adjacency = build_adjacency_list(self.V, self.E)

    def tearDown(self):
        os.remove(self.path)

    def test_adjacency_is_symmetric(self):
        for (u, v) in self.E:
            self.assertIn(v, self.adjacency[u])
            self.assertIn(u, self.adjacency[v])

    def test_adjacency_sets_correct(self):
        self.assertEqual(self.adjacency[1], {2})
        self.assertEqual(self.adjacency[2], {1, 3, 4})
        self.assertEqual(self.adjacency[3], {2, 4})
        self.assertEqual(self.adjacency[4], {2, 3, 5})
        self.assertEqual(self.adjacency[5], {4})

    def test_degree_calculation(self):
        self.assertEqual(degree(self.adjacency, 1), 1)
        self.assertEqual(degree(self.adjacency, 2), 3)
        self.assertEqual(degree(self.adjacency, 3), 2)
        self.assertEqual(degree(self.adjacency, 4), 3)
        self.assertEqual(degree(self.adjacency, 5), 1)


class TestNonexistentEdges(unittest.TestCase):
    def setUp(self):
        self.path = _write_temp_dataset(SMALL_EDGE_LINES)
        self.V, self.E = load_graph(self.path)

    def tearDown(self):
        os.remove(self.path)

    def test_nonexistent_edges_exact_set(self):
        nonexistent = set(generate_nonexistent_edges(self.V, self.E))
        expected = {(1, 3), (1, 4), (1, 5), (2, 5), (3, 5)}
        self.assertEqual(nonexistent, expected)

    def test_no_overlap_with_existing_edges(self):
        nonexistent = set(generate_nonexistent_edges(self.V, self.E))
        self.assertEqual(nonexistent & self.E, set())

    def test_no_self_pairs_and_canonical_form(self):
        nonexistent = generate_nonexistent_edges(self.V, self.E)
        for (u, v) in nonexistent:
            self.assertNotEqual(u, v)
            self.assertLess(u, v)

    def test_count_matches_formula(self):
        # |U - E| = C(|V|, 2) - |E|
        n = len(self.V)
        total_possible = n * (n - 1) // 2
        nonexistent = generate_nonexistent_edges(self.V, self.E)
        self.assertEqual(len(nonexistent), total_possible - len(self.E))


class TestJaccard(unittest.TestCase):
    def setUp(self):
        self.path = _write_temp_dataset(SMALL_EDGE_LINES)
        self.V, self.E = load_graph(self.path)
        self.adjacency = build_adjacency_list(self.V, self.E)

    def tearDown(self):
        os.remove(self.path)

    def test_jaccard_manually_verified_values(self):
        # Gamma(1)={2} Gamma(3)={2,4} -> |inter|=1 |union|=2 -> 0.5
        self.assertAlmostEqual(calculate_jaccard(self.adjacency, 1, 3), 0.5)
        # Gamma(1)={2} Gamma(4)={2,3,5} -> |inter|=1 |union|=3 -> 1/3
        self.assertAlmostEqual(calculate_jaccard(self.adjacency, 1, 4), 1 / 3)
        # Gamma(1)={2} Gamma(5)={4} -> |inter|=0 |union|=2 -> 0
        self.assertAlmostEqual(calculate_jaccard(self.adjacency, 1, 5), 0.0)
        # Gamma(2)={1,3,4} Gamma(5)={4} -> |inter|=1 |union|=3 -> 1/3
        self.assertAlmostEqual(calculate_jaccard(self.adjacency, 2, 5), 1 / 3)
        # Gamma(3)={2,4} Gamma(5)={4} -> |inter|=1 |union|=2 -> 0.5
        self.assertAlmostEqual(calculate_jaccard(self.adjacency, 3, 5), 0.5)

    def test_jaccard_symmetric(self):
        self.assertEqual(
            calculate_jaccard(self.adjacency, 1, 4),
            calculate_jaccard(self.adjacency, 4, 1),
        )

    def test_jaccard_empty_union_is_safe(self):
        # Two isolated vertices (no edges at all) -> union is empty.
        V = {10, 20}
        E = set()
        adjacency = build_adjacency_list(V, E)
        self.assertEqual(calculate_jaccard(adjacency, 10, 20), 0.0)


class TestKatz(unittest.TestCase):
    def setUp(self):
        self.path = _write_temp_dataset(SMALL_EDGE_LINES)
        self.V, self.E = load_graph(self.path)
        self.adjacency = build_adjacency_list(self.V, self.E)

    def tearDown(self):
        os.remove(self.path)

    def test_path_counts_match_brute_force(self):
        # Cross-check the DP/propagation-based count_paths against an
        # independent recursive brute-force walk counter, for every
        # nonexistent pair and every length 2..6.
        nonexistent = generate_nonexistent_edges(self.V, self.E)
        for (u, v) in nonexistent:
            for length in range(2, 7):
                dp_count = count_paths(self.adjacency, u, v, length)
                brute_count = _brute_force_walk_count(self.adjacency, u, v, length)
                self.assertEqual(
                    dp_count, brute_count,
                    msg=f"mismatch for edge ({u},{v}) length {length}"
                )

    def test_katz_manually_verified_value_for_one_edge(self):
        # Manually verify KS_0.1((1,3)) by summing beta^l * paths_l for
        # l = 2..6, using the independent brute-force walk counter.
        beta = 0.1
        expected = sum(
            (beta ** length) * _brute_force_walk_count(self.adjacency, 1, 3, length)
            for length in range(2, 7)
        )
        all_katz = calculate_all_katz_scores(self.adjacency, self.V, beta=beta)
        self.assertAlmostEqual(all_katz[(1, 3)], expected, places=9)

    def test_katz_symmetric(self):
        all_katz = calculate_all_katz_scores(self.adjacency, self.V)
        # calculate_all_katz_scores only stores (u, v) with u < v, so
        # instead verify symmetry directly through count_paths.
        for length in range(2, 7):
            self.assertEqual(
                count_paths(self.adjacency, 1, 4, length),
                count_paths(self.adjacency, 4, 1, length),
            )


class TestRanking(unittest.TestCase):
    def test_sorted_non_increasing(self):
        scores = {(1, 2): 0.2, (3, 4): 0.9, (5, 6): 0.5}
        ranked = rank_edges(scores)
        values = [score for _, score in ranked]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(ranked[0][0], (3, 4))
        self.assertEqual(ranked[-1][0], (1, 2))

    def test_top_k_limits_length(self):
        scores = {(1, 2): 0.2, (3, 4): 0.9, (5, 6): 0.5, (7, 8): 0.1}
        ranked = rank_edges(scores, k=2)
        self.assertEqual(len(ranked), 2)
        self.assertEqual([edge for edge, _ in ranked], [(3, 4), (5, 6)])

    def test_k_none_returns_everything(self):
        scores = {(1, 2): 0.2, (3, 4): 0.9}
        ranked = rank_edges(scores, k=None)
        self.assertEqual(len(ranked), 2)


class TestOutputGeneration(unittest.TestCase):
    def test_write_results_format(self):
        ranked = [((3, 4), 0.9), ((5, 6), 0.5), ((1, 2), 0.2)]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "out.txt")
            write_results(ranked, out_path, "JC")
            with open(out_path) as f:
                lines = [l.strip() for l in f.readlines()]

            # Two header/comment lines, then one line per ranked edge.
            self.assertTrue(lines[0].startswith("#"))
            self.assertTrue(lines[1].startswith("#"))
            data_lines = lines[2:]
            self.assertEqual(len(data_lines), 3)

            rank1, v1, v2, score = data_lines[0].split("\t")
            self.assertEqual(rank1, "1")
            self.assertEqual((int(v1), int(v2)), (3, 4))
            self.assertAlmostEqual(float(score), 0.9)

    def test_end_to_end_main_produces_both_files(self):
        path = _write_temp_dataset(SMALL_EDGE_LINES)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                jaccard_out = os.path.join(tmpdir, "Jaccard.txt")
                katz_out = os.path.join(tmpdir, "Katz.txt")
                main(dataset_path=path, k=3,
                     jaccard_out=jaccard_out, katz_out=katz_out)
                self.assertTrue(os.path.exists(jaccard_out))
                self.assertTrue(os.path.exists(katz_out))

                with open(jaccard_out) as f:
                    jaccard_lines = f.readlines()
                with open(katz_out) as f:
                    katz_lines = f.readlines()

                # header (2 lines) + up to k=3 data lines, but only 5
                # nonexistent edges exist in the small graph so k=3 is valid
                self.assertEqual(len(jaccard_lines), 2 + 3)
                self.assertEqual(len(katz_lines), 2 + 3)
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
