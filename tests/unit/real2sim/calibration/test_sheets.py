"""Printable board sheets (a vector PDF and PNG images at true size, each board with its own
markers and a millimetre scale along every side) and the board file of prints measured with a
ruler."""

from __future__ import annotations

import dataclasses
import re
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from r2s2r.real2sim.calibration import charuco, placement, sheets
from r2s2r.real2sim.calibration.synthetic import SyntheticStation

pytestmark = pytest.mark.fast


def streams(data: bytes) -> list[str]:
    """The drawing commands of every page of a sheets PDF."""
    head = rb"/Filter /FlateDecode /Length (\d+) >>\nstream\n"
    return [
        zlib.decompress(data[m.end() : m.end() + int(m.group(1))]).decode("latin-1")
        for m in re.finditer(head, data)
    ]


def drawn(commands: str, px: int) -> np.ndarray:
    """The filled rectangles of one page of a sheets PDF as an image at ``px`` pixels per mm
    (its text left out), by the rules of PDF: points from the page's bottom left corner."""
    image, shade, mm = np.full((297 * px, 210 * px), 255, np.uint8), 0, 25.4 / 72
    for line in commands.splitlines():
        parts = line.split()
        if parts[-1] == "g":
            shade = round(255 * float(parts[0]))
        elif parts[-2:] == ["re", "f"]:
            x, y, w, h = (float(v) * mm * px for v in parts[:4])
            image[round(297 * px - y - h) : round(297 * px - y), round(x) : round(x + w)] = shade
    return image


def chunks(data: bytes) -> dict[bytes, bytes]:
    """The chunks of a PNG file by type, every checksum checked."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    out, at = {}, 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind, body = data[at + 4 : at + 8], data[at + 8 : at + 8 + length]
        assert struct.unpack(">I", data[at + 8 + length : at + 12 + length])[0] == zlib.crc32(
            kind + body
        )
        out[kind] = body
        at += 12 + length
    return out


def runs(line: np.ndarray) -> list[tuple[int, int]]:
    """First and last index of every run of black pixels along a line of a sheet."""
    black = np.flatnonzero(line < 128)
    if not len(black):
        return []
    breaks = np.flatnonzero(np.diff(black) > 1)
    firsts = np.concatenate([[black[0]], black[breaks + 1]])
    lasts = np.concatenate([black[breaks], [black[-1]]])
    return list(zip(firsts.tolist(), lasts.tolist(), strict=True))


def test_every_board_gets_a_page_of_true_size_with_only_its_own_markers(tmp_path, synthetic):
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    info = sheets.write(boards, tmp_path / "boards.pdf")
    assert info["pdf"] == str(tmp_path / "boards.pdf") and info["images"] == []
    data = (tmp_path / "boards.pdf").read_bytes()
    assert data.startswith(b"%PDF-1.6") and data.rstrip().endswith(b"%%EOF")
    assert b"/ViewerPreferences << /PrintScaling /None >>" in data  # print at actual size
    assert b"/Subtype /Image" not in data and b"/BaseFont /Helvetica" in data  # drawn, not a scan
    boxes = re.findall(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", data)
    assert len(boxes) == 4 and all(  # A4, upright
        (float(w) * 25.4 / 72, float(h) * 25.4 / 72) == pytest.approx((210.0, 297.0), abs=1e-3)
        for w, h in boxes
    )
    start = int(data[data.rindex(b"startxref") :].split()[1])
    assert data[start : start + 4] == b"xref"  # the cross-reference table is where it says
    pages = streams(data)
    assert len(pages) == 4 and "(r2s2r calibration board C \\(3 of 4\\)" in pages[2]
    px = 12  # a 36 mm square, a marker and its cells are whole pixels
    for (name, board), commands in zip(boards.boards.items(), pages, strict=True):
        image = drawn(commands, px)
        # The pattern is OpenCV's own drawing of the board, turned a quarter turn.
        own = np.rot90(board.cv_board().generateImage((252 * px, 180 * px), marginSize=0))
        x0, y0 = (210 - 180) // 2 * px, round((297 - 252) / 2 * px)
        assert np.array_equal(image[y0 : y0 + 252 * px, x0 : x0 + 180 * px], own), name
        ids, corners = charuco.detect(board.detector(), image)
        assert len(ids) == 24, name
        mm = corners / px
        assert np.linalg.norm(mm[1] - mm[0]) == pytest.approx(36.0, abs=0.05)  # square size
        assert np.ptp(mm, axis=0) == pytest.approx([108.0, 180.0], abs=0.05)  # long side upright
        assert mm.mean(axis=0) == pytest.approx([105.0, 148.5], abs=0.1)  # centred on the page
        for other, b in boards.boards.items():
            if other != name:
                assert len(charuco.detect(b.detector(), image)[0]) == 0
        # The same rectangles as the image of the sheet, its text apart.
        sheet = sheets.layout(name, board, list(boards.boards).index(name) + 1, 4)
        bare = sheets.raster(dataclasses.replace(sheet, labels=()), px)
        assert np.mean(bare != image) < 2e-4  # hairlines may fall on the next pixel
    assert info["pages"][2] == {
        "board": "C",
        "markers": [34, 50],
        "pattern_mm": [252.0, 180.0],
        "square_mm": 36.0,
        "marker_mm": 26.0,
    }
    every = [sheets.layout(n, b, k, 4) for k, (n, b) in enumerate(boards.boards.items(), 1)]
    assert sheets.pdf(every) == data  # the same boards always give the same file


def test_the_pdf_sets_its_labels_in_helvetica_where_the_layout_puts_them(synthetic):
    board = charuco.BoardSet.load(synthetic.BOARD_SET).boards["A"]
    sheet = sheets.layout("A", board, 1, 4)
    assert sheet.pattern == (15.0, 22.5, 180.0, 252.0)
    assert len(sheet.strokes) == 2 * (1 + 181) + 2 * (1 + 253)  # base lines and ticks
    [commands] = streams(sheets.pdf([sheet]))
    text = r"BT /F1 ([\d.]+) Tf ([\d.]+) Tz (.+?) ([\d.]+) ([\d.]+) Tm \((.*)\) Tj ET"
    texts = re.findall(text, commands)
    assert len(texts) == len(sheet.labels) == 26
    pt = 72 / 25.4
    # A number of a scale across the page: centred on its tick (a digit is 0.556 of the size).
    across = [t for t in texts if t[2] == "1 0 0 1" and t[5] == "100"]
    assert len(across) == 2  # above and below
    size, squeeze, _, x, _, _ = across[0]
    assert float(squeeze) == 100.0
    assert float(size) == pytest.approx(sheets.NUMBER_MM * pt / 0.718, abs=1e-2)
    assert float(x) + 3 * 0.556 * float(size) / 2 == pytest.approx((15.0 + 100.0) * pt, abs=0.01)
    # A number of a scale down the page reads upward, centred on its tick.
    upward = [t for t in texts if t[2] == "0 1 -1 0" and t[5] == "200"]
    assert len(upward) == 2  # left and right
    middle = float(upward[0][4]) + 3 * 0.556 * float(upward[0][0]) / 2
    assert middle == pytest.approx((297.0 - 22.5 - 200.0) * pt, abs=0.01)
    assert [sheets.HELVETICA[ord(c) - 32] for c in "0 A.m"] == [556, 278, 667, 278, 833]
    assert len(sheets.HELVETICA) == 95
    # A line too long for the page is set narrower, so that it ends 6 mm from the paper's edge.
    words = "Wide words " * 12
    long = dataclasses.replace(sheet, labels=(sheets.Label(words, (15.0, 12.0), 3.0),))
    [commands] = streams(sheets.pdf([long]))
    [(size, squeeze, _, x, _, _)] = re.findall(text.replace("(.*)", "(Wide.*)"), commands)
    wide = sum(sheets.HELVETICA[ord(c) - 32] for c in words) * float(size) / 1000
    assert float(squeeze) < 100.0
    assert float(x) + wide * float(squeeze) / 100 == pytest.approx((210.0 - 6.0) * pt, abs=0.05)


def test_the_sheets_as_images_are_a4_with_their_resolution_and_read_back_as_drawn(
    tmp_path, synthetic, monkeypatch
):
    import cv2

    assert sheets.IMAGE_DPI == 600  # an A4 page is 4961 x 7016 pixels
    monkeypatch.setattr(sheets, "IMAGE_DPI", 150)  # quick
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    info = sheets.write(boards, image_dir=tmp_path / "sheets")
    assert info["pdf"] is None and info["image_dpi"] == 150 and info["image_px"] == [1240, 1754]
    assert [Path(p).name for p in info["images"]] == [f"board_{name}.png" for name in "ABCD"]
    for name in ("A", "D"):
        path = tmp_path / "sheets" / f"board_{name}.png"
        parts = chunks(path.read_bytes())
        assert struct.unpack(">IIBBBBB", parts[b"IHDR"]) == (1240, 1754, 8, 0, 0, 0, 0)  # grey
        assert struct.unpack(">IIB", parts[b"pHYs"]) == (5906, 5906, 1)  # per metre: 150 dpi
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        again = sheets.page(name, boards.boards[name], "ABCD".index(name) + 1, 4, 150 / 25.4)
        assert np.array_equal(image, again) and set(np.unique(image).tolist()) == {0, 255}
        ids, px = charuco.detect(boards.boards[name].detector(), image)
        mm = px * 25.4 / 150
        assert len(ids) == 24 and np.ptp(mm, axis=0) == pytest.approx([108.0, 180.0], abs=0.15)
        assert mm.mean(axis=0) == pytest.approx([105.0, 148.5], abs=0.2)


def test_a_millimetre_scale_runs_along_each_side_of_the_pattern(synthetic):
    board = charuco.BoardSet.load(synthetic.BOARD_SET).boards["B"]
    px = 10
    image = sheets.page("B", board, 2, 4, px)
    x0, y0, gap = (2100 - 1800) // 2, (2970 - 2520) // 2, round(sheets.GAP_MM * px)
    # A line through the millimetre ticks, 1 mm out from each scale's base line, as long as
    # the pattern's side and 5 px more at each end.
    span_x, span_y = slice(x0 - 5, x0 + 1800 + 5), slice(y0 - 5, y0 + 2520 + 5)
    above, below = image[y0 - gap - px, span_x], image[y0 + 2520 + gap + px, span_x]
    left, right = image[span_y, x0 - gap - px], image[span_y, x0 + 1800 + gap + px]
    for across in (above, below):
        ticks = runs(across)
        assert len(ticks) == 181  # 0 to 180 mm: from one edge of the pattern to the other
        middles = np.array([(a + b) / 2 for a, b in ticks])
        assert np.abs(middles - (5 + px * np.arange(181))).max() <= 1.0  # one every millimetre
    for down in (left, right):
        ticks = runs(down)
        assert len(ticks) == 253  # 0 to 252 mm
        middles = np.array([(a + b) / 2 for a, b in ticks])
        assert np.abs(middles - (5 + px * np.arange(253))).max() <= 1.0
    marks = sheets.scale_marks(252.0)
    assert [m[2] for m in marks if m[2]] == ["0", "50", "100", "150", "200", "252"]
    assert [m[2] for m in sheets.scale_marks(180.0) if m[2]] == ["0", "50", "100", "150", "180"]
    assert sheets.scale_marks(177.5)[-1] == (177.5, sheets.TICKS_MM[0][1], "177.5")
    # Every fifth and tenth tick is longer; the scale's ends are the longest.
    assert [m[1] for m in marks[:11]] == [3.5, 1.4, 1.4, 1.4, 1.4, 2.1, 1.4, 1.4, 1.4, 1.4, 2.8]
    # Nothing but white within 2 mm of the pattern, and nothing near the paper's edge.
    clear = round(2.0 * px)
    ring = image[y0 - clear : y0 + 2520 + clear, x0 - clear : x0 + 1800 + clear].copy()
    ring[clear:-clear, clear:-clear] = 255
    assert ring.min() == 255
    edge = round((sheets.EDGE_MM - 0.5) * px)  # a stroke's width may reach past the 6 mm
    inner = image[edge:-edge, edge:-edge]
    assert image.size - np.count_nonzero(image) == inner.size - np.count_nonzero(inner)


def test_a_board_too_large_for_the_page_is_refused(synthetic):
    large = charuco.Board(9, 6, 0.036, 0.026, "DICT_4X4_100")
    with pytest.raises(ValueError, match="does not fit the page"):
        sheets.page("X", large, 1, 1)
    measured = charuco.Board(7, 5, 0.0357, 0.0258, "DICT_4X4_100", square_y_m=0.0355)
    with pytest.raises(ValueError, match="is a measured print"):
        sheets.page("X", measured, 1, 1)


def test_printed_boards_take_the_sizes_measured_on_the_prints(synthetic):
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    record = sheets.printed(boards, {"A": 244.4, "C": (252.0, 180.0), "D": (249.5, 177.3)})
    assert record["spec"] == charuco.BOARD_SET_SPEC
    assert list(record["boards"]) == ["A", "C", "D"]  # only what was measured
    a, c, d = (record["boards"][name] for name in "ACD")
    # One length: squares and markers alike, along both sides.
    assert a["square_length_m"] == pytest.approx(0.036 * 244.4 / 252.0, abs=1e-6)
    assert a["marker_length_m"] == pytest.approx(0.026 * 244.4 / 252.0, abs=1e-6)
    assert "square_length_y_m" not in a and a["printed"] == {
        "pattern_long_side_mm": 244.4,
        "pattern_short_side_mm": None,
        "scale_long": 0.96984,
        "scale_short": None,
    }
    assert (c["square_length_m"], c["square_length_y_m"], c["first_marker_id"]) == (
        0.036,
        0.036,
        34,
    )
    # Two lengths: each side as it was measured (the long side is the board's x axis).
    assert (d["square_length_m"], d["square_length_y_m"]) == (0.035643, 0.03546)
    assert d["marker_length_m"] == 0.025742 and d["printed"]["scale_short"] == 0.985
    again = charuco.BoardSet.from_record(record)
    assert list(again.boards) == ["A", "C", "D"] and again.boards["D"].pitch == (0.035643, 0.03546)
    assert again.boards["A"].pitch == (a["square_length_m"], a["square_length_m"])
    spans = np.ptp(again.boards["D"].corners(), axis=0)
    assert spans == pytest.approx([5 * 0.035643, 3 * 0.03546, 0.0])
    with pytest.raises(ValueError, match=re.escape("A: 0.9698 of true size along the long")):
        sheets.printed(boards, {"A": (244.4, 180.0)})  # more than 3 % apart: a slip
    with pytest.raises(ValueError, match="give millimetres"):
        sheets.printed(boards, {"A": 24.4})  # centimetres
    with pytest.raises(ValueError, match="give millimetres"):
        sheets.printed(boards, {"A": (250.0, 18.0)})
    with pytest.raises(ValueError, match="No boards"):
        sheets.printed(boards, {"E": 250.0})
    with pytest.raises(ValueError, match="No measured board"):
        sheets.printed(boards, {})
    with pytest.raises(ValueError, match="D is a measured print already"):
        sheets.printed(again, {"D": 249.0})


def test_a_print_is_located_on_the_table_only_with_its_measured_size(chain, synthetic):
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    small = charuco.BoardSet.from_record(sheets.printed(boards, {"A": 242.0}))  # printed at 96 %
    scene = SyntheticStation(chain, synthetic.STATION_JSON, small, {"A": (0.0, 0.43)})
    image, camera = scene.render("front"), scene.intrinsics()["front"]
    exact = scene.station_from_world @ scene.front
    found = placement.locate(small, camera, [image], exact, "calibration")["boards"]["A"]
    assert found["board_centre_station_m"] == pytest.approx([0.0, 0.43, 0.0], abs=2e-3)
    assert found["on_table"] is True
    nominal = charuco.BoardSet({"A": boards.boards["A"]})  # the size it was meant to have
    wrong = placement.locate(nominal, camera, [image], exact, "calibration")["boards"]["A"]
    assert wrong["board_centre_station_m"][2] < -0.02 and wrong["on_table"] is False


def test_a_stretched_print_lies_where_it_is_when_each_side_has_its_measured_scale(chain, synthetic):
    boards = charuco.BoardSet.load(synthetic.BOARD_SET)
    printed = sheets.printed(boards, {"A": (245.0, 180.0)})  # 2.8 % short along its long side
    stretched = charuco.BoardSet.from_record(printed)
    board = stretched.boards["A"]
    assert board.pitch == (0.035, 0.036)
    target = np.array([0.0, 0.43, 0.0])
    scene = SyntheticStation(chain, synthetic.STATION_JSON, stretched, {"A": target[:2]})
    image, camera = scene.render("front"), scene.intrinsics()["front"]
    exact = scene.station_from_world @ scene.front
    found = placement.locate(stretched, camera, [image], exact, "calibration")["boards"]["A"]
    assert found["corners"] == 24 and found["on_table"] is True  # found as any other board
    assert found["board_centre_station_m"] == pytest.approx(list(target), abs=2e-3)
    # Taken for squares of their mean size, the print fits about as well but lies elsewhere:
    # a planar view cannot tell a stretch from a tilt.
    alike = dataclasses.replace(board, square_m=0.0355, marker_m=0.0355 * 26 / 36, square_y_m=None)
    wrong = placement.locate(charuco.BoardSet({"A": alike}), camera, [image], exact, "calibration")[
        "boards"
    ]["A"]
    assert np.linalg.norm(np.array(wrong["board_centre_station_m"]) - target) > 0.008
