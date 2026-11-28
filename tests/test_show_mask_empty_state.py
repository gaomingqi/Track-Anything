import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeMask:
    def __init__(self, value):
        self.value = value

    def astype(self, _dtype):
        return self.value


def _load_show_mask(painted_calls=None):
    app_path = REPO_ROOT / "app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_path))

    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "show_mask"
    )

    def _fake_mask_painter(frame, mask, mask_color=2):
        if painted_calls is not None:
            painted_calls.append((frame, mask, mask_color))
        return f"painted:{frame}:{mask}:{mask_color}"

    namespace = {
        "__name__": "app_test",
        "__file__": str(app_path),
        "mask_painter": _fake_mask_painter,
    }
    func_mod = ast.fix_missing_locations(
        ast.Module(body=[func_node], type_ignores=[])
    )
    exec(compile(func_mod, str(app_path), "exec"), namespace)
    return namespace["show_mask"]


def test_show_mask_handles_none_origin_images():
    show_mask = _load_show_mask()
    video_state = {
        "user_name": "",
        "video_name": "",
        "origin_images": None,
        "painted_images": None,
        "masks": None,
        "inpaint_masks": None,
        "logits": None,
        "select_frame_number": 0,
        "fps": 30,
    }
    interactive_state = {"multi_mask": {"mask_names": [], "masks": []}}

    frame, operation_log = show_mask(video_state, interactive_state, [])

    assert frame is None
    assert isinstance(operation_log, list)


def test_show_mask_handles_empty_frames_or_invalid_index():
    show_mask = _load_show_mask()
    interactive_state = {"multi_mask": {"mask_names": [], "masks": []}}

    frame_empty, log_empty = show_mask(
        {"origin_images": [], "select_frame_number": 0}, interactive_state, None
    )
    frame_oob, log_oob = show_mask(
        {"origin_images": ["frame0"], "select_frame_number": 3},
        interactive_state,
        ["mask_001"],
    )

    assert frame_empty is None
    assert isinstance(log_empty, list)
    assert frame_oob is None
    assert isinstance(log_oob, list)


def test_show_mask_paints_selected_masks_and_skips_stale_entries():
    painted = []
    show_mask = _load_show_mask(painted_calls=painted)
    video_state = {
        "origin_images": ["frame0", "frame1"],
        "select_frame_number": 1,
    }
    interactive_state = {
        "multi_mask": {
            "mask_names": ["mask_001", "mask_002"],
            "masks": [_FakeMask("m1"), _FakeMask("m2")],
        }
    }

    frame, operation_log = show_mask(
        video_state, interactive_state, ["mask_003", "mask_002", "mask_001"]
    )

    assert frame == "painted:painted:frame1:m1:2:m2:3"
    assert painted == [("frame1", "m1", 2), ("painted:frame1:m1:2", "m2", 3)]
    assert "mask_001" in operation_log[1][0]
