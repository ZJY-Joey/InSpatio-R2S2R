"""Printable sheets of the calibration boards, one A4 page per board, and the boards as printed.

A sheet (``layout``) is the board's pattern in the middle of an upright A4 page, its long side
along the page's long side, drawn here from the board's own definition: black squares, and in
every white square its marker, cell by cell. Along each of the pattern's four sides runs a
scale with a tick every millimetre, from one edge of the pattern to the other, so that a ruler
laid on it shows at once how true the print is, along the page and across it.

The sheets are written as a PDF, as PNG images, or both; both formats are written here
directly, without a library, so the same boards always give the same files.
- The PDF is vector drawing: filled rectangles at their exact place and size, whatever the
  printer's resolution. It asks for no scaling (``/PrintScaling /None``), which viewers that
  heed it take as the print dialog's default: the page then prints at actual size.
- The PNG files are the same sheets as images, A4 at ``IMAGE_DPI``; they carry their
  resolution, so "actual size" in a print dialog is the true size. OpenCV (imported lazily)
  draws their labels.

A print need not come out at true size: some print paths scale a page to the printable area,
some by different amounts along the page and across it, and offer no way to turn that off. What
matters is that the size of the print is known. After printing, measure the scales of every
sheet end to end with a ruler and pass the lengths to ``printed`` (`r2s2r piper
printed-boards`): the board file it writes holds the squares at the size they were printed,
along each side, and is the one to give every other command.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from r2s2r.real2sim.calibration.charuco import BOARD_SET_SPEC, Board, BoardSet

PAGE_MM = (210.0, 297.0)  # A4, portrait
IMAGE_DPI = 600  # of the PNG files: an A4 page is 4961 x 7016 pixels
EDGE_MM = 6.0  # nothing is drawn closer to the paper's edge: most printers reach this far
LETTER_MM = 5.5  # height of the board's name
TEXT_MM = 3.0  # of the title
NOTE_MM = 2.4  # of the two lines of the note
LINE_MM = 3.4  # from one line of the note to the next
DESCENT = 0.3  # how far letters such as "p" reach below their line, in text heights
GAP_MM = 2.5  # from the pattern to the base line of a scale
TICKS_MM = ((50, 3.5), (10, 2.8), (5, 2.1), (1, 1.4))  # every so many mm, a tick this long
NUMBER_MM = 2.2  # height of the numbers on the scales
NUMBER_ROOM_MM = 12.0  # a numbered tick is at least this far from the scale's end
STROKE_MM = 0.15  # width of the scales' lines
PRINT_SCALES = (0.6, 1.2)  # a measured size outside these is taken for a slip of ruler or unit
STRETCH = 0.03  # nor may the scales of a print's two sides differ by more than this
# Helvetica, the PDF's font: the height of a capital and the widths of the characters from the
# space (32) to the tilde (126), in thousandths of the font size (its standard metrics).
CAP_HEIGHT = 718
HELVETICA = (
    *(278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278),
    *(556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556),
    *(1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778),
    *(667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556),
    *(333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556),
    *(556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584),
)


@dataclass(frozen=True)
class Label:
    """A line of text. ``at`` is the left end of its base line, or the middle of the base line
    if ``centred``; ``upward`` text reads up the page, centred on ``at``, its base line the
    vertical line through it and its letters to the left of that line."""

    text: str
    at: tuple[float, float]
    height: float  # of a capital letter
    centred: bool = False
    upward: bool = False


@dataclass(frozen=True)
class Sheet:
    """What the sheet of one board shows; millimetres from the page's top left corner, y down."""

    pattern: tuple[float, float, float, float]  # x, y, width and height of the board's pattern
    boxes: tuple[tuple[float, float, float, float, bool], ...]  # x, y, width, height, black
    strokes: tuple[tuple[float, float, float, bool], ...]  # x, y of an end, length, down the page
    labels: tuple[Label, ...]


def pattern_mm(board: Board) -> tuple[float, float]:
    """The long and the short side of the board's pattern, in millimetres."""
    along_x, along_y = board.pitch
    sides = (board.squares_x * along_x * 1e3, board.squares_y * along_y * 1e3)
    return max(sides), min(sides)


def scale_marks(length_mm: float) -> list[tuple[float, float, str | None]]:
    """The ticks of a scale of ``length_mm``: where each is (mm), how long (mm) and its number,
    if it has one. A tick every millimetre, numbers every 50 mm and at the end."""
    marks: list[tuple[float, float, str | None]] = []
    whole = int(length_mm + 1e-6)
    for k in range(whole + 1):
        size = next(size for every, size in TICKS_MM if k % every == 0)
        numbered = k % 50 == 0 and length_mm - k >= NUMBER_ROOM_MM
        marks.append((float(k), size, str(k) if numbered else None))
    last = (length_mm, TICKS_MM[0][1], f"{length_mm:g}")
    if length_mm - whole < 1e-6:
        marks[-1] = last
    else:
        marks.append(last)
    return marks


def layout(name: str, board: Board, number: int, count: int) -> Sheet:
    """The sheet of one board: its pattern, drawn as OpenCV draws it (``Board.cv_board``; a
    board longer along x is turned a quarter turn, not mirrored), the four scales and the
    labels."""
    import cv2

    if board.square_y_m is not None:
        raise ValueError(f"Board {name} is a measured print; print from the file it came from")
    long_mm, short_mm = pattern_mm(board)
    x0, y0 = (PAGE_MM[0] - short_mm) / 2, (PAGE_MM[1] - long_mm) / 2
    beside = GAP_MM + TICKS_MM[0][1] + 0.5 + NUMBER_MM  # what a scale takes next to the pattern
    above = EDGE_MM + LETTER_MM + 1.5 + beside
    below = beside + 1.0 + NOTE_MM + LINE_MM + DESCENT * NOTE_MM + EDGE_MM
    if y0 < max(above, below) or x0 < EDGE_MM + beside:
        raise ValueError(f"Board {name} ({long_mm:.0f} x {short_mm:.0f} mm) does not fit the page")
    square, marker = board.square_m * 1e3, board.marker_m * 1e3
    turned = board.squares_x > board.squares_y

    def place(u: float, v: float, w: float, h: float) -> tuple[float, float, float, float]:
        """A box of the board's own image (u to the right, v down) on the page."""
        if turned:  # as numpy.rot90 turns an image: its right edge becomes the top
            return x0 + v, y0 + long_mm - u - w, h, w
        return x0 + u, y0 + v, w, h

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board.dictionary))
    side = dictionary.markerSize + 2  # cells across a marker, its black border included
    cell, inset = marker / side, (square - marker) / 2
    boxes: list[tuple[float, float, float, float, bool]] = []
    next_id = iter(board.marker_ids())
    for j in range(board.squares_y):
        for i in range(board.squares_x):
            if i % 2 == j % 2:
                boxes.append((*place(i * square, j * square, square, square), True))
                continue
            u, v = i * square + inset, j * square + inset
            boxes.append((*place(u, v, marker, marker), True))
            white = dictionary.generateImageMarker(next(next_id), side) > 127
            # Its white cells, as runs along the rows and again along the columns, so that
            # two neighbouring cells always lie in one box: no hairline shows between them.
            for k in range(side):
                for cells, along_row in ((white[k], True), (white[:, k], False)):
                    edges = np.flatnonzero(np.diff(np.concatenate([[0], cells, [0]])))
                    for first, stop in zip(edges[::2], edges[1::2], strict=True):
                        length = (stop - first) * cell
                        if along_row:
                            run = place(u + first * cell, v + k * cell, length, cell)
                        elif stop - first > 1:
                            run = place(u + k * cell, v + first * cell, cell, length)
                        else:
                            continue
                        boxes.append((*run, False))
    strokes: list[tuple[float, float, float, bool]] = []
    labels: list[Label] = []
    for base, away in ((y0 - GAP_MM, -1), (y0 + long_mm + GAP_MM, 1)):  # across the page
        strokes.append((x0, base, short_mm, False))
        for at, size, figure in scale_marks(short_mm):
            tip = base + away * size
            strokes.append((x0 + at, min(base, tip), size, True))
            if figure is not None:
                line = tip - 0.5 if away < 0 else tip + 0.5 + NUMBER_MM
                labels.append(Label(figure, (x0 + at, line), NUMBER_MM, centred=True))
    for base, away in ((x0 - GAP_MM, -1), (x0 + short_mm + GAP_MM, 1)):  # down the page
        strokes.append((base, y0, long_mm, True))
        for at, size, figure in scale_marks(long_mm):
            tip = base + away * size
            strokes.append((min(base, tip), y0 + at, size, False))
            if figure is not None:
                line = tip - 0.5 if away < 0 else tip + 0.5 + NUMBER_MM
                labels.append(Label(figure, (line, y0 + at), NUMBER_MM, upward=True))
    ids = board.marker_ids()
    title = (
        f"r2s2r calibration board {name} ({number} of {count})   ChArUco "
        f"{board.squares_x}x{board.squares_y}, {board.dictionary} markers {ids[0]}-{ids[-1]}"
    )
    last = PAGE_MM[1] - EDGE_MM - DESCENT * NOTE_MM
    labels += [
        Label(name, (x0, EDGE_MM + LETTER_MM), LETTER_MM),
        Label(title, (x0 + 1.4 * LETTER_MM, EDGE_MM + LETTER_MM), TEXT_MM),
        Label(
            f"Scales in millimetres at actual size: {short_mm:g} across, {long_mm:g} down.",
            (x0, last - LINE_MM),
            NOTE_MM,
        ),
        Label(
            "Print on A4 at actual size (100 %, no scaling). Check both scales with a ruler.",
            (x0, last),
            NOTE_MM,
        ),
    ]
    return Sheet((x0, y0, short_mm, long_mm), tuple(boxes), tuple(strokes), tuple(labels))


def raster(sheet: Sheet, px_per_mm: float) -> np.ndarray:
    """A sheet as an image: white (255) and black (0) pixels."""
    import cv2

    px = px_per_mm
    width, height = round(PAGE_MM[0] * px), round(PAGE_MM[1] * px)
    image = np.full((height, width), 255, np.uint8)
    for x, y, w, h, black in sheet.boxes:
        rows = slice(round(y * px), round((y + h) * px))
        image[rows, round(x * px) : round((x + w) * px)] = 0 if black else 255
    stroke = max(1, round(STROKE_MM * px))
    for x, y, length, down in sheet.strokes:
        a, b, n = round(x * px) - stroke // 2, round(y * px) - stroke // 2, round(length * px)
        if down:
            image[b : b + n + stroke, a : a + stroke] = 0
        else:
            image[b : b + stroke, a : a + n + stroke] = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    for label in sheet.labels:
        scale = label.height * px / 22.0  # a capital letter of this font is 22 px high at scale 1
        thick = max(1, round(label.height * px / 11.0))
        (w, h), below = cv2.getTextSize(label.text, font, scale, thick)
        x, y = label.at[0] * px, label.at[1] * px
        if label.upward:
            words = np.full((h + below + 2 * thick, w + 2 * thick), 255, np.uint8)
            cv2.putText(words, label.text, (thick, thick + h), font, scale, 0, thick, cv2.LINE_AA)
            words = np.rot90(words)  # its base line is now the column thick + h
            top, left = round(y - words.shape[0] / 2), round(x) - (thick + h)
            region = image[top : top + words.shape[0], left : left + words.shape[1]]
            np.minimum(region, words, out=region)
            continue
        if label.centred:
            x -= w / 2
        else:  # a line too long for the page is set smaller
            scale *= min(1.0, (width - x - EDGE_MM * px) / w)
        cv2.putText(image, label.text, (round(x), round(y)), font, scale, 0, thick, cv2.LINE_AA)
    return np.where(image > 127, 255, 0).astype(np.uint8)


def page(name: str, board: Board, number: int, count: int, px_per_mm: float = 12.0) -> np.ndarray:
    """The sheet of one board as an image (``raster`` of its ``layout``)."""
    return raster(layout(name, board, number, count), px_per_mm)


def pdf(sheets: list[Sheet]) -> bytes:
    """A PDF with one page of ``PAGE_MM`` per sheet, drawn as filled rectangles and text in
    Helvetica; it asks viewers to print it without scaling."""
    pt = 72.0 / 25.4
    width, height = PAGE_MM[0] * pt, PAGE_MM[1] * pt

    def box(x: float, y: float, w: float, h: float) -> bytes:
        return b"%.4f %.4f %.4f %.4f re f\n" % (x * pt, height - (y + h) * pt, w * pt, h * pt)

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R /PageMode /UseNone "
        b"/ViewerPreferences << /PrintScaling /None >> >>",
        b"",  # 2: the page tree, filled in below
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Title (Calibration boards - print on A4 at 100 percent, no scaling) "
        b"/Producer (r2s2r) >>",
    ]
    kids = []
    half = STROKE_MM / 2
    for sheet in sheets:
        ops, shade = [], None
        for x, y, w, h, black in sheet.boxes:
            if black != shade:
                ops.append(b"0 g\n" if black else b"1 g\n")
                shade = black
            ops.append(box(x, y, w, h))
        ops.append(b"0 g\n")
        for x, y, length, down in sheet.strokes:
            size = (STROKE_MM, length + STROKE_MM) if down else (length + STROKE_MM, STROKE_MM)
            ops.append(box(x - half, y - half, *size))
        for label in sheet.labels:
            size = label.height * pt * 1000 / CAP_HEIGHT
            wide = sum(HELVETICA[ord(c) - 32] for c in label.text) * size / 1000
            x, y = label.at[0] * pt, height - label.at[1] * pt
            text = label.text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            squeeze, turn = 100.0, b"1 0 0 1"
            if label.upward:
                turn, y = b"0 1 -1 0", y - wide / 2
            elif label.centred:
                x -= wide / 2
            else:  # a line too long for the page is set narrower
                squeeze = 100.0 * min(1.0, (width - x - EDGE_MM * pt) / wide)
            ops.append(
                b"BT /F1 %.3f Tf %.2f Tz %s %.4f %.4f Tm (%s) Tj ET\n"
                % (size, squeeze, turn, x, y, text.encode("latin-1"))
            )
        data = zlib.compress(b"".join(ops), 9)
        head = b"<< /Filter /FlateDecode /Length %d >>\nstream\n" % len(data)
        objects.append(head + data + b"\nendstream")
        leaf = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.4f %.4f] /Rotate 0 /Resources "
            b"<< /Font << /F1 3 0 R >> /ProcSet [/PDF /Text] >> /Contents %d 0 R >>"
        )
        objects.append(leaf % (width, height, len(objects)))
        kids.append(len(objects))
    refs = b" ".join(b"%d 0 R" % k for k in kids)
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (refs, len(kids))
    out = bytearray(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n")  # 1.6: the first with /PrintScaling
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info 4 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        start,
    )
    return bytes(out)


def png(image: np.ndarray, px_per_mm: float) -> bytes:
    """An 8-bit greyscale PNG of a sheet that carries its resolution (the ``pHYs`` chunk)."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        check = zlib.crc32(kind + body)
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", check)

    rows, columns = image.shape
    unfiltered = np.hstack([np.zeros((rows, 1), np.uint8), image])  # filter type 0 on every line
    per_metre = round(px_per_mm * 1000)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", columns, rows, 8, 0, 0, 0, 0))
        + chunk(b"pHYs", struct.pack(">IIB", per_metre, per_metre, 1))
        + chunk(b"IDAT", zlib.compress(unfiltered.tobytes(), 9))
        + chunk(b"IEND", b"")
    )


def write(
    boards: BoardSet, pdf_path: str | Path | None = None, image_dir: str | Path | None = None
) -> dict:
    """Write the sheets of every board of the set: as one PDF (``pdf_path``), as one PNG file
    per board (``board_<name>.png`` in ``image_dir``), or both; returns what was written."""
    names = list(boards.boards)
    sheets = [layout(name, boards.boards[name], k, len(names)) for k, name in enumerate(names, 1)]
    out: dict = {"pdf": None, "images": [], "page_mm": list(PAGE_MM)}
    if pdf_path is not None:
        Path(pdf_path).parent.mkdir(parents=True, exist_ok=True)
        Path(pdf_path).write_bytes(pdf(sheets))
        out["pdf"] = str(pdf_path)
    if image_dir is not None:
        Path(image_dir).mkdir(parents=True, exist_ok=True)
        for name, sheet in zip(names, sheets, strict=True):
            image = raster(sheet, IMAGE_DPI / 25.4)
            path = Path(image_dir) / f"board_{name}.png"
            path.write_bytes(png(image, IMAGE_DPI / 25.4))
            out["images"].append(str(path))
        out.update(image_dpi=IMAGE_DPI, image_px=list(image.shape[::-1]))
    out["pages"] = [
        {
            "board": name,
            "markers": [b.marker_ids()[0], b.marker_ids()[-1]],
            "pattern_mm": list(pattern_mm(b)),
            "square_mm": b.square_m * 1e3,
            "marker_mm": b.marker_m * 1e3,
        }
        for name, b in boards.boards.items()
    ]
    return out


def printed(boards: BoardSet, measured: dict) -> dict:
    """The board set file of prints measured with a ruler.

    ``measured`` gives, by board name, the length in millimetres of the printed pattern's long
    side (the sheet's long scale, end to end), or of its long and of its short side. With one
    length the squares get the same scale along both sides. With two, each side gets the scale
    measured along it, so a print stretched one way is described as it is; lengths whose scales
    differ by more than ``STRETCH`` are refused as a slip. Boards that were not measured are
    left out.
    """
    unknown = [name for name in measured if name not in boards.boards]
    if unknown:
        raise ValueError(f"No boards {unknown} in the board file; it has {list(boards.boards)}")
    out = {}
    for name, board in boards.boards.items():
        if name not in measured:
            continue
        if board.square_y_m is not None:
            raise ValueError(f"Board {name} is a measured print already; start from its board file")
        true = pattern_mm(board)
        sides = [float(x) for x in np.atleast_1d(measured[name])]
        scales = [side / length for side, length in zip(sides, true, strict=False)]
        for side, length, scale in zip(sides, true, scales, strict=False):
            if not PRINT_SCALES[0] <= scale <= PRINT_SCALES[1]:
                raise ValueError(
                    f"Board {name}: {side:g} mm is not a likely length of a side that is "
                    f"{length:.1f} mm at true size; give millimetres"
                )
        if abs(scales[-1] - scales[0]) > STRETCH * scales[0]:
            raise ValueError(
                f"Board {name}: {scales[0]:.4f} of true size along the long side but "
                f"{scales[-1]:.4f} along the short side; measure again"
            )
        along_x, along_y = scales[0], scales[-1]  # the long side is the board's x axis
        if board.squares_x < board.squares_y:
            along_x, along_y = along_y, along_x
        record = {
            **board.record(),
            "square_length_m": round(board.square_m * along_x, 6),
            "marker_length_m": round(board.marker_m * along_x, 6),
        }
        if len(sides) > 1:
            record["square_length_y_m"] = round(board.square_m * along_y, 6)
        record["printed"] = {
            "pattern_long_side_mm": sides[0],
            "pattern_short_side_mm": sides[1] if len(sides) > 1 else None,
            "scale_long": round(scales[0], 5),
            "scale_short": round(scales[1], 5) if len(sides) > 1 else None,
        }
        out[name] = record
    if not out:
        raise ValueError("No measured board")
    return {
        "spec": BOARD_SET_SPEC,
        "notes": "Boards as printed: squares and markers at the size measured with a ruler on "
        "the prints (`r2s2r piper printed-boards`). Station-local; give it to every command "
        "with --board.",
        "boards": out,
    }
