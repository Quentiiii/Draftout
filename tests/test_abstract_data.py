import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from emotion_eval.abstract_data import ABSTRACT_LABELS, ANNOTATION_LABELS, load_abstract


HEADER = ",'Amusement','Anger','Awe','Content','Disgust','Excitement','Fear','Sad'"


class AbstractDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def create(self, rows, names=None, nested=False, header=HEADER):
        root = self.root / "testImages_abstract" if nested else self.root
        root.mkdir(exist_ok=True)
        (root / "ABSTRACT_groundTruth.csv").write_bytes(
            (header + "\r" + "\r".join(rows)).encode("utf-8")
        )
        for name in names or []:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test image placeholder")
        return root

    def test_csv_order_votes_and_ties_are_preserved_without_forced_ground_truth(self):
        self.create([
            "'z.jpg',0,0,0,7,0,0,0,1",
            "'a.jpg',1,3,1,0,1,3,2,2",
            "'m.jpg',0,0,0,0,0,0,1,7",
        ], ["a.jpg", "m.jpg", "z.jpg"], nested=True)
        samples = load_abstract(self.root)
        self.assertEqual([s.sample_id for s in samples], ["z.jpg", "a.jpg", "m.jpg"])
        self.assertEqual([s.label for s in samples], ["Contentment", None, "Sadness"])
        self.assertEqual(samples[1].top_labels, ("Anger", "Excitement"))
        self.assertEqual(samples[1].votes, (1, 3, 1, 0, 1, 3, 2, 2))
        self.assertEqual(samples[0].dataset, "abstract")
        self.assertEqual(samples, load_abstract(self.root / "testImages_abstract"))
        self.assertEqual(set(ABSTRACT_LABELS), set(ANNOTATION_LABELS))
        self.assertNotEqual(ABSTRACT_LABELS, ANNOTATION_LABELS)
        with self.assertRaises(FrozenInstanceError):
            samples[0].votes = (0,) * 8

    def test_header_reordering_is_rejected_instead_of_relabeling_votes(self):
        wrong = HEADER.replace("'Anger','Awe'", "'Awe','Anger'")
        self.create(["'x.jpg',1,0,0,0,0,0,0,0"], ["x.jpg"], header=wrong)
        with self.assertRaisesRegex(ValueError, "header"):
            load_abstract(self.root)

    def test_invalid_votes_and_empty_annotations_are_rejected(self):
        for vote in ("-1", "1.5", "nan", "", " 1", "+1"):
            with self.subTest(vote=vote):
                self.create([f"'x.jpg',{vote},0,0,0,0,0,0,0"], ["x.jpg"])
                with self.assertRaisesRegex(ValueError, "nonnegative integers"):
                    load_abstract(self.root)
        self.create(["'x.jpg',0,0,0,0,0,0,0,0"], ["x.jpg"])
        with self.assertRaisesRegex(ValueError, "positive"):
            load_abstract(self.root)
        self.create([])
        with self.assertRaisesRegex(ValueError, "No Abstract"):
            load_abstract(self.root)

    def test_missing_extra_and_duplicate_image_rows_are_rejected(self):
        row = "'x.jpg',1,0,0,0,0,0,0,0"
        self.create([row])
        with self.assertRaises(FileNotFoundError):
            load_abstract(self.root)
        self.create([row, row], ["x.jpg"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_abstract(self.root)
        self.create([row], ["unannotated.jpg"])
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            load_abstract(self.root)
        (self.root / "unannotated.jpg").unlink()
        self.create([row], ["nested/extra.jpg"])
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            load_abstract(self.root)

    def test_path_traversal_absolute_path_and_symlink_are_rejected(self):
        for name in ("../x.jpg", "/x.jpg", "sub/x.jpg", "a\\x.jpg", " x.jpg", "x.png"):
            with self.subTest(name=name):
                self.create([f"'{name}',1,0,0,0,0,0,0,0"])
                with self.assertRaisesRegex(ValueError, "unsafe"):
                    load_abstract(self.root)
        self.create(["'x.jpg',1,0,0,0,0,0,0,0"], ["real.jpg"])
        (self.root / "x.jpg").symlink_to(self.root / "real.jpg")
        with self.assertRaisesRegex(ValueError, "symlink"):
            load_abstract(self.root)

    def test_ambiguous_roots_and_malformed_rows_are_rejected(self):
        row = "'x.jpg',1,0,0,0,0,0,0,0"
        self.create([row], ["x.jpg"])
        self.create([row], ["x.jpg"], nested=True)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            load_abstract(self.root)
        (self.root / "testImages_abstract" / "ABSTRACT_groundTruth.csv").unlink()
        self.create(["'x.jpg',1,0"])
        with self.assertRaisesRegex(ValueError, "eight vote counts"):
            load_abstract(self.root)


if __name__ == "__main__":
    unittest.main()
