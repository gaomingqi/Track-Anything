import ast
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av

REPO_ROOT = Path(__file__).resolve().parent.parent


class _Float64Like(float):
    """Minimal float subclass without numerator/denominator like numpy.float64."""


class _NumpyInt64Like:
    """Minimal integer scalar matching numpy.int64 numerator/denominator surface."""

    def __init__(self, value: int):
        self._value = int(value)
        self.numerator = self._value
        self.denominator = 1

    def __int__(self) -> int:
        return self._value

    def __index__(self) -> int:
        return self._value


def _simulate_legacy_np_round(value):
    """Simulate numpy.round(fps) inside torchvision<=0.20 write_video."""
    if isinstance(value, bool):
        return _NumpyInt64Like(int(value))
    if isinstance(value, int):
        return _NumpyInt64Like(value)
    if isinstance(value, float):
        return _Float64Like(round(value))
    raise TypeError(
        f"type {type(value).__name__} has no callable rint method in numpy.round"
    )


def _load_generate_video_from_frames(recorded_calls, legacy_np_round=False):
    app_path = REPO_ROOT / "app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_path))

    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "generate_video_from_frames"
    )
    import_nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]

    def _write_video(filename, video_array, fps=30, video_codec="libx264"):
        rate = _simulate_legacy_np_round(fps) if legacy_np_round else fps
        container = av.open(filename, mode="w")
        try:
            stream = container.add_stream(video_codec, rate=rate)
            recorded_calls.append(
                {
                    "filename": filename,
                    "frames": video_array,
                    "fps": fps,
                    "stream_rate": stream.codec_context.rate,
                    "video_codec": video_codec,
                }
            )
        finally:
            container.close()

    namespace = {
        "__name__": "app_test",
        "__file__": str(app_path),
    }
    stub_modules = {
        "gradio": SimpleNamespace(),
        "argparse": SimpleNamespace(),
        "gdown": SimpleNamespace(),
        "cv2": SimpleNamespace(),
        "numpy": SimpleNamespace(asarray=lambda x: x),
        "track_anything": SimpleNamespace(
            TrackingAnything=object, parse_augment=lambda: None
        ),
        "requests": SimpleNamespace(),
        "torchvision": SimpleNamespace(
            io=SimpleNamespace(write_video=_write_video)
        ),
        "torch": SimpleNamespace(from_numpy=lambda x: x),
        "tools.painter": SimpleNamespace(mask_painter=lambda *a, **kw: None),
        "psutil": SimpleNamespace(),
        "mmcv.cnn": SimpleNamespace(ConvModule=object),
    }

    for node in import_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                if alias.name in stub_modules:
                    namespace[name] = stub_modules[alias.name]
                else:
                    mod = ast.fix_missing_locations(
                        ast.Module(body=[ast.Import(names=[alias])], type_ignores=[])
                    )
                    exec(compile(mod, str(app_path), "exec"), namespace)
        elif isinstance(node, ast.ImportFrom):
            if node.module in stub_modules:
                mod_obj = stub_modules[node.module]
                for alias in node.names:
                    name = alias.asname or alias.name
                    namespace[name] = getattr(mod_obj, alias.name)
            else:
                mod = ast.fix_missing_locations(
                    ast.Module(body=[node], type_ignores=[])
                )
                exec(compile(mod, str(app_path), "exec"), namespace)

    func_mod = ast.Module(body=[func_node], type_ignores=[])
    exec(compile(func_mod, str(app_path), "exec"), namespace)
    return namespace["generate_video_from_frames"]


def test_generate_video_from_frames_accepts_float_and_float64_fps(tmp_path):
    for legacy in (False, True):
        recorded = []
        generate_video_from_frames = _load_generate_video_from_frames(
            recorded, legacy_np_round=legacy
        )
        out_30 = tmp_path / f"sub_{legacy}" / "tracked_30.mp4"
        out_ntsc = tmp_path / f"sub_{legacy}" / "tracked_ntsc.mp4"

        res_30 = generate_video_from_frames([[[[0, 0, 0]]]], str(out_30), fps=30.0)
        res_ntsc = generate_video_from_frames(
            [[[[0, 0, 0]]]], str(out_ntsc), fps=_Float64Like(29.97)
        )

        assert res_30 == str(out_30)
        assert res_ntsc == str(out_ntsc)
        assert [c["fps"] for c in recorded] == [30, 30]
        assert all(
            isinstance(c["fps"], int) and not isinstance(c["fps"], bool)
            for c in recorded
        )
        assert [c["stream_rate"] for c in recorded] == [
            Fraction(30, 1),
            Fraction(30, 1),
        ]


def test_generate_video_from_frames_handles_int_sub_one_and_invalid_fps(tmp_path):
    recorded = []
    generate_video_from_frames = _load_generate_video_from_frames(
        recorded, legacy_np_round=True
    )

    for idx, fps_in in enumerate([24, 0.2, 0.0, -5.0, float("nan"), None, True]):
        generate_video_from_frames(
            [[[[0, 0, 0]]]], str(tmp_path / f"case_{idx}.mp4"), fps=fps_in
        )

    assert [c["stream_rate"] for c in recorded] == [
        Fraction(24, 1),
        Fraction(1, 1),
        Fraction(30, 1),
        Fraction(30, 1),
        Fraction(30, 1),
        Fraction(30, 1),
        Fraction(30, 1),
    ]


def test_generate_video_from_frames_allows_bare_output_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recorded = []
    generate_video_from_frames = _load_generate_video_from_frames(recorded)

    result = generate_video_from_frames([[[[0, 0, 0]]]], "bare_output.mp4", fps=25.0)

    assert result == "bare_output.mp4"
    assert recorded[0]["fps"] == 25
    assert recorded[0]["stream_rate"] == Fraction(25, 1)
