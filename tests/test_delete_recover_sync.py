import types

import numpy as np

from ui import scenetext_manager as stm


class FakeTextBlkItem:
    def __init__(self, idx, blk):
        self.idx = idx
        self.blk = blk

    def absBoundingRect(self):
        return object()

    def rotation(self):
        return 0


class FakeHighlighter:
    def __init__(self):
        self.matched_map = {}

    def set_current_span(self, *_):
        return None


class FakeSearchWidget:
    def __init__(self):
        self.search_rstedit_list = []
        self.search_counter_list = []
        self.highlighter_list = []
        self.counter_sum = 0
        self.current_edit = None
        self.current_cursor = None
        self.result_pos = -1
        self.update_counter_calls = 0

    def get_result_edit_index(self, edit):
        try:
            return self.search_rstedit_list.index(edit)
        except ValueError:
            return -1

    def setCurrentEditor(self, edit):
        self.current_edit = edit

    def updateCounterText(self):
        self.update_counter_calls += 1


class FakeCanvas:
    def __init__(self, proj, search_widget):
        self.imgtrans_proj = proj
        self.search_widget = search_widget
        self.saved_drawundo_step = 0

    def updateLayers(self):
        return None


class FakeCtrl:
    def __init__(self, canvas, pairwidgets, live_items):
        self.canvas = canvas
        self.pairwidget_list = pairwidgets
        self.live_items = live_items

    def deleteTextblkItemList(self, blk_list, _):
        for blk in blk_list:
            self.live_items.remove(blk)

    def recoverTextblkItemList(self, blk_list, _):
        for blk in sorted(blk_list, key=lambda b: b.idx):
            self.live_items.insert(blk.idx, blk)


def _load_module_and_fixture(monkeypatch, mask_plan):
    # Scope the existing block and mask fixtures to this test. Use the real
    # command, Qt bindings and project modules throughout the session.
    monkeypatch.setattr(stm, "TextBlkItem", FakeTextBlkItem)
    mask_iter = iter(mask_plan)
    monkeypatch.setattr(stm, "get_block_mask", lambda *_: next(mask_iter))

    page_name = "p1"
    blk_objs = [types.SimpleNamespace(name=f"blk{i}") for i in range(3)]
    blk_items = [FakeTextBlkItem(i, blk_objs[i]) for i in range(3)]

    pairwidgets = [
        types.SimpleNamespace(e_trans=object(), e_source=object()),
        types.SimpleNamespace(e_trans=object(), e_source=object()),
        types.SimpleNamespace(e_trans=object(), e_source=object()),
    ]

    sw = FakeSearchWidget()
    other_edit = object()
    sw.search_rstedit_list = [
        pairwidgets[1].e_trans,
        pairwidgets[1].e_source,
        pairwidgets[2].e_trans,
        pairwidgets[2].e_source,
        other_edit,
    ]
    sw.search_counter_list = [2, 3, 5, 7, 11]
    sw.highlighter_list = [FakeHighlighter() for _ in range(5)]
    sw.counter_sum = sum(sw.search_counter_list)
    sw.current_edit = pairwidgets[1].e_trans

    proj = types.SimpleNamespace(
        inpainted_array=np.zeros((4, 4), dtype=np.uint8),
        img_array=np.full((4, 4), 9, dtype=np.uint8),
        mask_array=np.array(
            [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8
        ),
        pages={page_name: blk_objs.copy()},
        current_img=page_name,
    )

    canvas = FakeCanvas(proj, sw)
    ctrl = FakeCtrl(canvas, pairwidgets, blk_items.copy())
    return ctrl, blk_items


def test_delete_recover_sync_and_search_restore(monkeypatch):
    ctrl, blk_items = _load_module_and_fixture(monkeypatch, [
        (np.array([[255, 0], [0, 255]], dtype=np.uint8), (0, 0, 2, 2)),
        (None, None),
    ])

    cmd = stm.DeleteBlkItemsCommand([blk_items[2], blk_items[1]], mode=1, ctrl=ctrl)

    assert [b.idx for b in ctrl.live_items] == [0]
    assert [b.name for b in ctrl.canvas.imgtrans_proj.pages["p1"]] == ["blk0"]

    cmd.redo()
    np.testing.assert_array_equal(ctrl.canvas.imgtrans_proj.inpainted_array[0:2, 0:2], np.array([[9, 0], [0, 9]], dtype=np.uint8))
    np.testing.assert_array_equal(ctrl.canvas.imgtrans_proj.mask_array[0:2, 0:2], np.array([[0, 0], [0, 0]], dtype=np.uint8))

    cmd.undo()
    assert [b.idx for b in ctrl.live_items] == [0, 1, 2]
    assert [b.name for b in ctrl.canvas.imgtrans_proj.pages["p1"]] == ["blk0", "blk1", "blk2"]
    np.testing.assert_array_equal(ctrl.canvas.imgtrans_proj.inpainted_array[0:2, 0:2], np.array([[0, 0], [0, 0]], dtype=np.uint8))
    np.testing.assert_array_equal(ctrl.canvas.imgtrans_proj.mask_array[0:2, 0:2], np.array([[255, 0], [0, 255]], dtype=np.uint8))

    cmd.redo()
    assert [b.idx for b in ctrl.live_items] == [0]
    assert [b.name for b in ctrl.canvas.imgtrans_proj.pages["p1"]] == ["blk0"]
    assert cmd.sw_changed is True
    assert ctrl.canvas.search_widget.counter_sum == cmd.new_counter_sum
    assert ctrl.canvas.search_widget.update_counter_calls >= 1


def test_mode1_absent_inpaint_rect_is_noop(monkeypatch):
    ctrl, blk_items = _load_module_and_fixture(monkeypatch, [(None, None)])

    # isolate to one block so all mode=1 branches run with absent inpaint rect
    ctrl.live_items = [blk_items[0]]
    ctrl.pairwidget_list = [ctrl.pairwidget_list[0]]
    ctrl.canvas.imgtrans_proj.pages = {"p1": [blk_items[0].blk]}

    cmd = stm.DeleteBlkItemsCommand([blk_items[0]], mode=1, ctrl=ctrl)
    before_inpaint = ctrl.canvas.imgtrans_proj.inpainted_array.copy()
    before_mask = ctrl.canvas.imgtrans_proj.mask_array.copy()

    cmd.redo()
    cmd.undo()

    np.testing.assert_array_equal(ctrl.canvas.imgtrans_proj.inpainted_array, before_inpaint)
    np.testing.assert_array_equal(ctrl.canvas.imgtrans_proj.mask_array, before_mask)
