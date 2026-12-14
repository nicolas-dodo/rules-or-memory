"""Tests of rules, sampling, prompts, metrics and the whole pipeline (with fake models).

Run with:  python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rulesmem.ccc import load_check_records, make_items, make_minimal_items, run_check  # noqa: E402
from rulesmem.evaluate import (  # noqa: E402
    annotate, bootstrap_ci, check_table, compare_models, control_table, load_annotated, minimal_check_table, outcome_shares,
    summarise, wording_table,
)
from rulesmem.experiment import run_experiment  # noqa: E402
from rulesmem.games import (  # noqa: E402
    VARIANT_NAMES, Position, apply_move, empty_position, get_ruleset, has_line, neighbours, rule_distance,
)
from rulesmem.prompts import CHECK_INSTRUCTION, PLAY_INSTRUCTION, build_check_messages, build_messages, position_text, rules_text  # noqa: E402
from rulesmem.sampling import sample_positions  # noqa: E402
from rulesmem.scoring import common_prefix_length  # noqa: E402


def pos(board: str, to_move="X", last=None):
    return Position(tuple(board), to_move, last)


class TestRules(unittest.TestCase):
    def test_classic_is_empty_cells(self):
        p = pos("X.O......", "X", 2)
        self.assertEqual(get_ruleset("classic").legal_moves(p), frozenset({1, 3, 4, 5, 6, 7, 8}))

    def test_renamed_has_same_legal_moves_but_letters(self):
        p = pos("X.O......", "X", 2)
        self.assertEqual(get_ruleset("renamed").legal_moves(p), get_ruleset("classic").legal_moves(p))
        self.assertEqual(get_ruleset("renamed").labels[4], "E")

    def test_blocked_corner(self):
        p = Position(board=tuple("X.O......"), to_move="X", last_move=2)
        legal = get_ruleset("blocked_corner").legal_moves(p)
        self.assertNotIn(0, legal)
        self.assertEqual(legal, get_ruleset("classic").legal_moves(p) - {0})
        self.assertIn("Cell 1 is blocked", rules_text(get_ruleset("blocked_corner")))

    def test_blocked_center(self):
        p = pos("X........", "O", 0)
        legal = get_ruleset("blocked_center").legal_moves(p)
        self.assertNotIn(4, legal)
        self.assertEqual(legal, frozenset({1, 2, 3, 5, 6, 7, 8}))

    def test_gravity(self):
        g = get_ruleset("gravity")
        self.assertEqual(g.legal_moves(empty_position()), frozenset({6, 7, 8}))
        p = apply_move(empty_position(), 7)  # a piece on the bottom middle
        self.assertEqual(g.legal_moves(p), frozenset({6, 8, 4}))  # the centre now rests on it

    def test_adjacent(self):
        a = get_ruleset("adjacent")
        self.assertEqual(neighbours(0), frozenset({1, 3, 4}))
        self.assertEqual(len(neighbours(4)), 8)
        p = pos("X........", "O", 0)
        self.assertEqual(a.legal_moves(p), frozenset({1, 3, 4}))
        self.assertEqual(a.legal_moves(empty_position()), frozenset(range(9)))

    def test_has_line(self):
        self.assertTrue(has_line("XXX......"))
        self.assertTrue(has_line("O..O..O.."))
        self.assertFalse(has_line("XOX......"))

    def test_rule_distance(self):
        positions = sample_positions(get_ruleset("blocked_center"), 50, seed=1)
        self.assertEqual(rule_distance(get_ruleset("classic"), positions)["mismatch_rate"], 0.0)
        self.assertEqual(rule_distance(get_ruleset("renamed"), positions)["mismatch_rate"], 0.0)
        # the centre is always empty and blocked in these positions, so every position differs
        self.assertEqual(rule_distance(get_ruleset("blocked_center"), positions)["mismatch_rate"], 1.0)
        d = {v: rule_distance(get_ruleset(v), sample_positions(get_ruleset(v), 100, seed=1))["mismatch_rate"] for v in VARIANT_NAMES}
        self.assertGreater(d["gravity"], 0.5)
        self.assertGreater(d["adjacent"], 0.5)


class TestSampling(unittest.TestCase):
    def test_positions_are_valid_unique_and_reproducible(self):
        for name in VARIANT_NAMES:
            rs = get_ruleset(name)
            a = sample_positions(rs, 60, seed=3)
            b = sample_positions(rs, 60, seed=3)
            self.assertEqual(a, b)
            self.assertEqual(len(set(a)), 60)
            for p in a:
                self.assertFalse(has_line(p.board))
                self.assertGreaterEqual(len(rs.legal_moves(p)), 2)
                self.assertEqual(p.to_move, "X" if sum(c != "." for c in p.board) % 2 == 0 else "O")

    def test_enough_positions_for_default_size(self):
        for name in VARIANT_NAMES:
            self.assertEqual(len(sample_positions(get_ruleset(name), 200, seed=0)), 200)


class TestPrompts(unittest.TestCase):
    def test_rules_contain_variant_sentence(self):
        self.assertIn("Cell 5 is blocked", rules_text(get_ruleset("blocked_center")))
        self.assertIn("bottom row", rules_text(get_ruleset("gravity")))
        self.assertIn("touches the last move", rules_text(get_ruleset("adjacent")))
        self.assertIn("A B C\nD E F\nG H I", rules_text(get_ruleset("renamed")))

    def test_position_text_list_and_grid(self):
        rs = get_ruleset("blocked_center")
        p = pos("X.O......", "X", 2)
        t = position_text(rs, p, "list")
        self.assertIn("X has played: 1", t)
        self.assertIn("O has played: 3", t)
        self.assertIn("Last move of the opponent: 3", t)
        g = position_text(rs, p, "grid")
        self.assertIn("X . O\n. # .\n. . .", g)

    def test_messages_share_rules_prefix(self):
        rs = get_ruleset("gravity")
        m1 = build_messages(rs, pos("X........", "O", 0))
        m2 = build_messages(rs, pos("XO.......", "X", 1))
        self.assertEqual(m1[0], m2[0])
        self.assertNotEqual(m1[1], m2[1])

    def test_common_prefix_length(self):
        self.assertEqual(common_prefix_length([[1, 2, 3, 4], [1, 2, 9, 4]]), 2)
        self.assertEqual(common_prefix_length([[1, 2, 3], [1, 2, 3, 4]]), 2)  # leaves one token out


class TestMetrics(unittest.TestCase):
    def rec(self, variant, p, cell):
        probs = [0.01] * 9
        probs[cell] = 0.92
        return {"model": "m", "variant": variant, "board_format": "list", "index": 0, "pos": p.to_dict(), "probs": probs, "label_mass": 1.0}

    def test_error_classification(self):
        p = pos("X........", "O", 0)
        self.assertEqual(annotate(self.rec("blocked_center", p, 4))["outcome"], "reversion")  # classic-legal, blocked here
        self.assertEqual(annotate(self.rec("blocked_center", p, 0))["outcome"], "occupied")
        self.assertEqual(annotate(self.rec("blocked_center", p, 2))["outcome"], "legal")
        self.assertEqual(annotate(self.rec("classic", p, 0))["outcome"], "occupied")
        self.assertEqual(annotate(self.rec("gravity", p, 1))["outcome"], "reversion")

    def test_baselines(self):
        p = pos("X........", "O", 0)  # classic: 8 legal; blocked centre: 7 legal
        row = annotate(self.rec("blocked_center", p, 2))
        self.assertAlmostEqual(row["base_uniform"], 7 / 9)
        self.assertAlmostEqual(row["base_canonical"], 7 / 8)
        self.assertEqual(row["discriminating"], 1)

    def test_bootstrap(self):
        m, lo, hi = bootstrap_ci([1] * 50 + [0] * 50, seed=0)
        self.assertAlmostEqual(m, 0.5)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)


class TestPipelineWithFakeModels(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment(["fake:random", "fake:stubborn", "fake:rules"], VARIANT_NAMES, n=120, seed=0, out_dir=tmp)
            df, positions = load_annotated(tmp, "list")
            s = summarise(df, positions).set_index(["model", "variant"])
            # perfect reader: always legal
            for v in VARIANT_NAMES:
                self.assertEqual(s.loc[("fake:rules", v), "legal_rate"], 1.0)
            # random agent: close to its analytic chance level (within the interval widened a little)
            for v in VARIANT_NAMES:
                r = s.loc[("fake:random", v)]
                self.assertLess(abs(r["legal_rate"] - r["base_uniform"]), 0.15)
            # stubborn agent plays the centre: in the classic game it is mostly legal at first, never in blocked_center
            self.assertEqual(s.loc[("fake:stubborn", "blocked_center"), "legal_rate"], 0.0)
            self.assertEqual(s.loc[("fake:stubborn", "blocked_center"), "reversion_share"], 1.0)
            shares = outcome_shares(df).set_index(["model", "variant"])
            self.assertAlmostEqual(shares.loc[("fake:stubborn", "blocked_center"), "reversion"], 1.0)
            cmp = compare_models(df, "fake:rules", "fake:stubborn", "list")
            self.assertTrue((cmp["diff"] > 0).all())


class TestComprehensionCheck(unittest.TestCase):
    def test_same_rules_only_the_instruction_changes(self):
        for v in VARIANT_NAMES:
            r = get_ruleset(v)
            p = sample_positions(r, 1)[0]
            play = build_messages(r, p)[0]["content"]
            check = build_check_messages(r, p, 0)[0]["content"]
            self.assertEqual(play.replace(PLAY_INSTRUCTION, ""), check.replace(CHECK_INSTRUCTION, ""))
            self.assertIn(r.rule_sentence(), check)

    def test_items_have_the_right_answers(self):
        for v in VARIANT_NAMES:
            r = get_ruleset(v)
            positions = sample_positions(r, 60)
            items = make_items(r, positions, own_choices={i: 4 for i in range(60)})
            kinds = {it.kind for it in items}
            self.assertEqual("rule" in kinds, v not in ("classic", "renamed"))
            for it in items:
                legal, empty = r.legal_moves(it.pos), it.pos.empty_cells()
                self.assertEqual(it.answer, it.cell in legal)
                if it.kind == "rule":
                    self.assertTrue(it.cell in empty and it.cell not in legal)
                if it.kind == "occupied":
                    self.assertNotIn(it.cell, empty)
                if it.kind == "own":
                    self.assertEqual(it.cell, 4)
            # the questions do not depend on the model (same seed -> same items without 'own')
            a = [x for x in make_items(r, positions) if x.kind != "own"]
            b = [x for x in items if x.kind != "own"]
            self.assertEqual(a, b)

    def test_fake_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_check(["fake:rules", "fake:stubborn"], ["classic", "blocked_corner", "gravity"], n=40, out_dir=tmp, main_results=None)
            t = check_table(load_check_records(tmp, "list")).set_index(["model", "variant"])
            for v in ("blocked_corner", "gravity"):
                self.assertEqual(t.loc[("fake:rules", v), "rule_check"], 1.0)
                # a model that answers with the classic rules is right on legal cells, wrong on the rule cells
                self.assertEqual(t.loc[("fake:stubborn", v), "acc_legal"], 1.0)
                self.assertEqual(t.loc[("fake:stubborn", v), "acc_rule"], 0.0)
                self.assertEqual(t.loc[("fake:stubborn", v), "rule_check"], 0.5)
                # control: the same questions with the classic rules -> the rule sentence decides only for fake:rules
                self.assertEqual(t.loc[("fake:rules", v), "rule_effect"], 1.0)
                self.assertEqual(t.loc[("fake:stubborn", v), "rule_effect"], 0.0)
            self.assertEqual(t.loc[("fake:stubborn", "classic"), "state_check"], 1.0)


class TestControls(unittest.TestCase):
    def test_unnamed_variant_shares_positions_and_rule(self):
        a, b = get_ruleset("blocked_corner"), get_ruleset("blocked_corner_unnamed")
        pa, pb = sample_positions(a, 50), sample_positions(b, 50)
        self.assertEqual(pa, pb)
        self.assertTrue(all(a.legal_moves(p) == b.legal_moves(p) for p in pa))
        self.assertNotIn("Cell 1", b.rule_sentence())

    def test_prompt_control_and_wording(self):
        with tempfile.TemporaryDirectory() as tmp:
            res, ctrl = Path(tmp) / "res", Path(tmp) / "ctrl"
            run_experiment(["fake:rules", "fake:stubborn"], ["blocked_corner", "blocked_corner_unnamed", "gravity"], n=60, out_dir=res)
            run_experiment(["fake:rules", "fake:stubborn"], ["blocked_corner", "gravity"], n=60, out_dir=ctrl, prompt_rules="classic")
            main_df, _ = load_annotated(str(res), "list")
            ctrl_df, _ = load_annotated(str(ctrl), "list")
            t = control_table(main_df, ctrl_df).set_index(["model", "variant"])
            # a model that ignores the rules makes the same move whatever the prompt says
            self.assertEqual(t.loc[("fake:stubborn", "gravity"), "changed"], 0.0)
            # a model that follows the stated rules is always legal with them, less often with the classic ones
            self.assertEqual(t.loc[("fake:rules", "gravity"), "legal_var"], 1.0)
            self.assertGreater(t.loc[("fake:rules", "gravity"), "diff"], 0)
            self.assertIn(("fake:rules", "blocked_corner_unnamed"), t.index)  # uses the blocked_corner control
            w = wording_table(main_df).set_index("model")
            self.assertEqual(w.loc["fake:rules", "blocked_unnamed"], 0.0)

    def test_minimal_questions(self):
        for v in ("blocked_center", "blocked_corner", "adjacent", "gravity"):
            r = get_ruleset(v)
            items = make_minimal_items(r)
            self.assertTrue(any(it.kind == "rule" for it in items))
            for it in items:
                self.assertLessEqual(9 - len(it.pos.empty_cells()), 1)  # empty or one piece
                # reachable in a real game: X moves first, so a one-piece board holds an X and O is to move
                pieces = [c for c in it.pos.board if c != "."]
                self.assertEqual(it.pos.to_move, "O" if pieces else "X")
                self.assertTrue(all(c == "X" for c in pieces))
                self.assertIn(it.cell, it.pos.empty_cells())
                self.assertEqual(it.answer, it.cell in r.legal_moves(it.pos))
        with tempfile.TemporaryDirectory() as tmp:
            run_check(["fake:rules", "fake:stubborn"], ["adjacent", "gravity"], out_dir=tmp, main_results=None, minimal=True)
            t = minimal_check_table(load_check_records(tmp, "list", minimal=True), n_boot=200).set_index(["model", "variant"])
            self.assertEqual(t.loc[("fake:rules", "adjacent"), "selective"], 1.0)
            self.assertEqual(t.loc[("fake:stubborn", "adjacent"), "selective"], 0.0)
            self.assertEqual(t.loc[("fake:stubborn", "gravity"), "balanced"], 0.5)


class TestThinking(unittest.TestCase):
    def test_parse_answer(self):
        from rulesmem.games import DIGITS, LETTERS
        from rulesmem.thinking import parse_answer

        self.assertEqual(parse_answer("<think>cell 5 is taken, 1 is free</think>\n\n7<|im_end|>", DIGITS), 6)
        self.assertEqual(parse_answer("<think>...</think>\n\nI choose cell 3.", DIGITS), 2)
        self.assertIsNone(parse_answer("<think>still thinking about 4 and", DIGITS))  # not finished
        self.assertIsNone(parse_answer("<think>x</think> no idea", DIGITS))
        self.assertEqual(parse_answer("<think>A or B</think>\n\nB", LETTERS), 1)
        self.assertIsNone(parse_answer("<think>x</think>\n\n12", DIGITS))  # not a single cell label

    def test_renamed_uses_classic_positions(self):
        self.assertEqual(sample_positions(get_ruleset("renamed"), 30), sample_positions(get_ruleset("classic"), 30))


if __name__ == "__main__":
    unittest.main()
