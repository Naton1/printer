"""PDFs built for tests: text pages written by hand, scans and pictures drawn with
Pillow and put together with PDFium."""

import io
import textwrap
from collections.abc import Mapping

import pypdfium2
from PIL import Image, ImageDraw, ImageFont


def _literal(text: str) -> str:
    return "(" + text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ")"


def _page_stream(text: str, render_mode: int) -> str:
    lines = [part for line in text.splitlines() for part in textwrap.wrap(line, 90) or [""]]
    shown = " T* ".join(f"{_literal(line)} Tj" for line in lines)
    return f"BT /F1 10 Tf 12 TL {render_mode} Tr 72 720 Td {shown} ET"


def _stream(content: str, entries: str = "") -> bytes:
    data = content.encode("latin-1")
    return f"<< {entries}/Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"


def text_pdf(*pages: str, invisible: bool = False, in_form: bool = False) -> bytes:
    """A letter-size PDF with one page of Helvetica text per argument, wrapped to
    the page, drawn invisible as a scan's OCR layer is when *invisible*; an empty
    string makes a blank page."""
    render_mode = 3 if invisible else 0
    return stream_pdf(
        *(_page_stream(text, render_mode) if text else "" for text in pages), in_form=in_form
    )


def stream_pdf(
    *contents: str,
    in_form: bool = False,
    to_unicode: Mapping[str, str] | None = None,
    tall_font: bool = False,
) -> bytes:
    """A letter-size PDF with a page per content stream in *contents*, which draw
    Helvetica as /F1; inside a Form XObject placed smaller and moved, as n-up and
    print tools wrap a page, when *in_form*. /F1's ToUnicode maps each character code
    in *to_unicode* to its text; when *tall_font*, /F1 declares an ascent and descent
    1.4 em apart, as Arial Narrow does."""
    count = len(contents)
    per_page = 3 if in_form else 2
    page_ids = [4 + per_page * i for i in range(count)]
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] "
        f"/Count {count} >>".encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for page_id, content in zip(page_ids, contents, strict=True):
        resources = "<< /Font << /F1 3 0 R >> >>"
        if in_form:
            objects[page_id + 2] = _stream(
                content,
                f"/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources {resources} ",
            )
            content = "q 0.8 0 0 0.8 50 100 cm /Fm1 Do Q"
            resources = f"<< /XObject << /Fm1 {page_id + 2} 0 R >> >>"
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources {resources} /Contents {page_id + 1} 0 R >>"
        ).encode()
        objects[page_id + 1] = _stream(content)
    font = "/Type /Font /Subtype /Type1 /BaseFont /Helvetica"
    if to_unicode:
        cmap_id = max(objects) + 1
        pairs = " ".join(
            f"<{ord(code):02X}> <{text.encode('utf-16-be').hex().upper()}>"
            for code, text in to_unicode.items()
        )
        objects[cmap_id] = _stream(
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap"
            " 1 begincodespacerange <00> <FF> endcodespacerange"
            f" {len(to_unicode)} beginbfchar {pairs} endbfchar endcmap end end"
        )
        font += f" /ToUnicode {cmap_id} 0 R"
    if tall_font:
        descriptor_id = max(objects) + 1
        objects[descriptor_id] = (
            b"<< /Type /FontDescriptor /FontName /Helvetica /Flags 32"
            b" /FontBBox [-182 -307 1000 1086] /ItalicAngle 0 /Ascent 1050 /Descent -350"
            b" /CapHeight 716 /StemV 80 >>"
        )
        widths = " ".join(["556"] * 95)
        font += (
            f" /FirstChar 32 /LastChar 126 /Widths [{widths}] /FontDescriptor {descriptor_id} 0 R"
        )
    objects[3] = f"<< {font} >>".encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    xref = len(out)
    size = max(objects) + 1
    out += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offsets[n]:010d} 00000 n \n".encode() for n in range(1, size))
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def _page_image(text: str) -> Image.Image:
    image = Image.new("L", (1275, 1650), 255)  # letter at 150 dpi
    ImageDraw.Draw(image).text((150, 300), text, fill=0, font=ImageFont.load_default(size=60))
    return image


def image_pdf(text: str) -> bytes:
    """A one-page PDF that is only an image of *text*, as a scanner makes."""
    buffer = io.BytesIO()
    _page_image(text).save(buffer, format="PDF", resolution=150)
    return buffer.getvalue()


def image_png(text: str) -> bytes:
    """A PNG of *text* on a letter-size page."""
    buffer = io.BytesIO()
    _page_image(text).save(buffer, format="PNG")
    return buffer.getvalue()


def joined_pdf(*documents: bytes) -> bytes:
    """One PDF holding every page of *documents*, in order."""
    joined = pypdfium2.PdfDocument.new()
    for document in documents:
        joined.import_pages(pypdfium2.PdfDocument(document))
    buffer = io.BytesIO()
    joined.save(buffer)
    return buffer.getvalue()


def text_and_image_pdf(
    text: str, image_text: str, *, share: float, invisible: bool = False, in_form: bool = False
) -> bytes:
    """A one-page PDF of *text* (invisible, or in a form, if so), plus a picture of
    *image_text* covering *share* of the page, as a chart in a report or a page in a
    scan."""
    doc = pypdfium2.PdfDocument(text_pdf(text, invisible=invisible, in_form=in_form))
    page = doc[0]
    width, height = page.get_size()
    side = (share * width * height) ** 0.5
    picture = Image.new("L", (round(side * 3), round(side * 3)), 255)
    font = ImageFont.load_default(size=round(side * 3) // 10)
    ImageDraw.Draw(picture).text((10, picture.height // 3), image_text, fill=0, font=font)
    image = pypdfium2.PdfImage.new(doc)
    image.set_bitmap(pypdfium2.PdfBitmap.from_pil(picture))
    image.set_matrix(pypdfium2.PdfMatrix().scale(side, side).translate(72, 72))
    page.insert_obj(image)
    page.gen_content()
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
