import csv
import io

from utils.chapter_review import ChapterReview
from utils.textblock import TextBlock


def test_mixed_pages_wrap_both_directions_and_keep_original_indices():
    dialogue = TextBlock(text=["Last", "train"], translation="終電", xyxy=[10, 20, 30, 40],
                         _bounding_rect=[15, 25, 20, 20])
    missing = TextBlock(text=["明日", "ね"])
    chapter = ChapterReview({"a": [dialogue, missing], "blank": [], "b": [missing]})
    assert chapter.blocks[0][0].source == "Last train"
    assert chapter.blocks[0][1].source == "明日ね"
    assert chapter.blocks[0][0].original == (10, 20, 30, 40)
    assert chapter.blocks[0][0].result == (15, 25, 35, 45)
    assert chapter.counts == [1, 0, 1]
    assert chapter.adjacent(0, 0) == (0, 1)
    assert chapter.adjacent(0, 1) == (2, 0)
    assert chapter.adjacent(2, 0) == (0, 1)
    assert chapter.adjacent(0, 1, False) == (2, 0)
    assert chapter.adjacent(1, -1, False) == (0, 1)
    assert ChapterReview({}).adjacent(0, 0) is None


def test_report_preserves_lines_and_prevents_formula_cells():
    page = TextBlock(text=[" =1+2"], translation="a,b\nc")
    result = io.StringIO()
    ChapterReview({"@1.png": [page]}).write_report(result)
    result.seek(0)
    row = list(csv.reader(result))[1]
    assert row[:5] == ["1", "'@1.png", "1", "'=1+2", "a,b\nc"]
