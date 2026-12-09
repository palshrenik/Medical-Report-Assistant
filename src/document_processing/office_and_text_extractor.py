import re
import struct
from io import BytesIO
from pathlib import Path

import docx
import olefile
from bs4 import BeautifulSoup
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.document_processing.format_detector import decode_text_bytes
from src.document_processing.text_cleaner import clean_text
from src.document_understanding.document_classifier import classify_document


def _format_table_rows(rows):
    """Format 2D cell text rows into clean pipe-delimited lines."""
    lines = []
    for row in rows:
        cleaned_cells = [re.sub(r"\s+", " ", cell or "").strip() for cell in row]
        if any(cleaned_cells):
            lines.append(" | ".join(cleaned_cells))
    return "\n".join(lines)


def _iter_docx_blocks(doc):
    """Yield Paragraph and Table objects in exact document body order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _paragraph_has_page_break(paragraph):
    """Return True if a docx paragraph XML contains an explicit page break."""
    for br in paragraph._element.findall(
        ".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br"
    ):
        br_type = br.get(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type"
        )
        if br_type == "page":
            return True
    return False


def extract_docx(file_path):
    """Extract ordered paragraphs and tables from a Word (.docx) document."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"DOCX file not found: {file_path}")

    raw_bytes = file_path.read_bytes()
    if raw_bytes.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        try:
            with olefile.OleFileIO(BytesIO(raw_bytes)) as ole:
                if ole.exists("EncryptedPackage") or ole.exists("EncryptionInfo"):
                    raise ValueError(
                        f"The Word document '{file_path.name}' is password-protected or encrypted."
                    )
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"Unable to read DOCX file '{file_path.name}': {error}") from error

    try:
        document = docx.Document(BytesIO(raw_bytes))
    except Exception as error:
        raise ValueError(
            f"Corrupted or invalid Word (.docx) file '{file_path.name}': {error}"
        ) from error

    pages_blocks = [[]]
    for block in _iter_docx_blocks(document):
        if isinstance(block, Paragraph):
            text = (block.text or "").strip()
            if text:
                pages_blocks[-1].append(text)
            if _paragraph_has_page_break(block) and pages_blocks[-1]:
                pages_blocks.append([])
        elif isinstance(block, Table):
            table_rows = []
            for row in block.rows:
                table_rows.append([cell.text for cell in row.cells])
            formatted_table = _format_table_rows(table_rows)
            if formatted_table:
                pages_blocks[-1].append(formatted_table)

    # Also inspect section headers/footers only if body produced no text
    if not any(pages_blocks):
        extra = []
        for section in document.sections:
            for hf in (section.header, section.footer):
                if hf:
                    for p in hf.paragraphs:
                        if p.text.strip():
                            extra.append(p.text.strip())
                    for t in hf.tables:
                        formatted = _format_table_rows(
                            [[c.text for c in r.cells] for r in t.rows]
                        )
                        if formatted:
                            extra.append(formatted)
        if extra:
            pages_blocks = [extra]

    extracted_pages = []
    for idx, blocks in enumerate(pages_blocks, start=1):
        cleaned = clean_text("\n\n".join(blocks))
        if cleaned or idx == 1:
            extracted_pages.append({
                "page_number": idx,
                "text": cleaned,
                "extraction_method": "docx_xml",
            })

    full_text = "\n".join(p["text"] for p in extracted_pages)
    return {
        "document_name": file_path.name,
        "document_type": classify_document(full_text),
        "file_type": "docx",
        "file_extension": ".docx",
        "total_pages": len(extracted_pages),
        "has_extractable_text": bool(full_text.strip()),
        "pages": extracted_pages,
    }


def _strip_word_fields_and_format(raw_text):
    """Clean Word binary control codes and convert table delimiters into readable rows."""
    if not raw_text:
        return ""

    # Replace Word field codes: \x13 instruction \x14 display \x15 -> display
    out = []
    field_depth = 0
    in_instruction = False
    for ch in raw_text:
        if ch == "\x13":
            field_depth += 1
            in_instruction = True
        elif ch == "\x14" and field_depth > 0:
            in_instruction = False
        elif ch == "\x15" and field_depth > 0:
            field_depth -= 1
            in_instruction = False
        elif not in_instruction:
            out.append(ch)
    text = "".join(out)

    # Word uses \r for paragraph break, \x0b for soft line break, \x07 for cell/row end
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0b", "\n")
    text = text.replace("\x07\x07", "\n")
    text = text.replace("\x07", " | ")
    text = text.replace("\x0c", "\n---PAGE_BREAK---\n")

    # Strip remaining non-printable control characters except newline/tab
    text = re.sub(r"[\x00-\x08\x0e-\x1f\x7f]", "", text)
    # Clean trailing pipes created by table cell endings
    text = re.sub(r"[ \t]*\|[ \t]*(?=\n|$)", "", text)
    return text


def _extract_ole2_doc_text(raw_bytes):
    """Extract main document text from an OLE2 Word 97-2003 (.doc) binary file."""
    with olefile.OleFileIO(BytesIO(raw_bytes)) as ole:
        if ole.exists("EncryptedPackage") or ole.exists("EncryptionInfo"):
            raise ValueError("This .doc file is password-protected or encrypted.")
        if not ole.exists("WordDocument"):
            raise ValueError("Missing WordDocument stream in .doc file.")

        word_stream = ole.openstream("WordDocument").read()
        if len(word_stream) < 34:
            raise ValueError("Corrupted .doc header (WordDocument stream too short).")

        w_ident, n_fib = struct.unpack_from("<HH", word_stream, 0)
        if w_ident not in (0xA5EC, 0xA5DC):
            raise ValueError("Invalid Word binary signature inside .doc file.")

        flags = struct.unpack_from("<H", word_stream, 10)[0]
        if flags & 0x0100:
            raise ValueError("This .doc file is password-protected or encrypted.")

        table_name = "1Table" if (flags & 0x0200) else "0Table"

        # Parse dynamic FIB sections to find ccpText and fcClx/lcbClx
        pos = 32  # end of FibBase
        if n_fib >= 193 and ole.exists(table_name) and pos + 2 <= len(word_stream):
            csw = struct.unpack_from("<H", word_stream, pos)[0]
            pos += 2 + csw * 2
            if pos + 2 <= len(word_stream):
                cslw = struct.unpack_from("<H", word_stream, pos)[0]
                lw_start = pos + 2
                ccp_text = (
                    struct.unpack_from("<I", word_stream, lw_start + 12)[0]
                    if cslw >= 4 and lw_start + 16 <= len(word_stream)
                    else 0
                )
                pos = lw_start + cslw * 4
                if pos + 2 <= len(word_stream):
                    cb_rg_fc_lcb = struct.unpack_from("<H", word_stream, pos)[0]
                    fclcb_start = pos + 2
                    if cb_rg_fc_lcb > 33 and fclcb_start + 34 * 8 <= len(word_stream):
                        fc_clx, lcb_clx = struct.unpack_from(
                            "<II", word_stream, fclcb_start + 33 * 8
                        )
                        table_stream = ole.openstream(table_name).read()
                        clx = table_stream[fc_clx : fc_clx + lcb_clx]

                        idx = 0
                        while idx < len(clx) and clx[idx] == 0x01:
                            if idx + 3 > len(clx):
                                break
                            cb_grpprl = struct.unpack_from("<H", clx, idx + 1)[0]
                            idx += 3 + cb_grpprl

                        if idx + 5 <= len(clx) and clx[idx] == 0x02:
                            pcdt_lcb = struct.unpack_from("<I", clx, idx + 1)[0]
                            plcpcd = clx[idx + 5 : idx + 5 + pcdt_lcb]
                            if len(plcpcd) >= 16:
                                n_pieces = (len(plcpcd) - 4) // 12
                                cps = [
                                    struct.unpack_from("<I", plcpcd, i * 4)[0]
                                    for i in range(n_pieces + 1)
                                ]
                                pcds_offset = (n_pieces + 1) * 4
                                chunks = []
                                for i in range(n_pieces):
                                    cp_start, cp_end = cps[i], cps[i + 1]
                                    if ccp_text and cp_start >= ccp_text:
                                        break
                                    if ccp_text and cp_end > ccp_text:
                                        cp_end = ccp_text
                                    char_count = cp_end - cp_start
                                    if char_count <= 0:
                                        continue
                                    pcd = plcpcd[pcds_offset + i * 8 : pcds_offset + (i + 1) * 8]
                                    if len(pcd) < 8:
                                        break
                                    fc = struct.unpack_from("<I", pcd, 2)[0]
                                    is_compressed = bool(fc & 0x40000000)
                                    if is_compressed:
                                        byte_offset = (fc & 0x3FFFFFFF) // 2
                                        piece_bytes = word_stream[byte_offset : byte_offset + char_count]
                                        chunks.append(piece_bytes.decode("cp1252", errors="replace"))
                                    else:
                                        byte_offset = fc
                                        piece_bytes = word_stream[byte_offset : byte_offset + char_count * 2]
                                        chunks.append(piece_bytes.decode("utf-16le", errors="replace"))

                                if chunks:
                                    return _strip_word_fields_and_format("".join(chunks))

        # Legacy fallback (Word 6.0 / 95 or missing piece table): fcMin..fcMac
        fc_min, fc_mac = struct.unpack_from("<II", word_stream, 24)
        if 0 < fc_min < fc_mac <= len(word_stream):
            legacy_bytes = word_stream[fc_min:fc_mac]
            return _strip_word_fields_and_format(
                legacy_bytes.decode("cp1252", errors="replace")
            )

        raise ValueError("Unable to locate readable text stream inside .doc file.")


def _extract_rtf_text(rtf_text):
    """Lightweight RTF text extractor for RTF-encoded .doc reports."""
    skip_destinations = {
        "fonttbl",
        "colortbl",
        "stylesheet",
        "info",
        "pict",
        "object",
        "header",
        "footer",
        "headerl",
        "headerr",
        "headerf",
        "footerl",
        "footerr",
        "footerf",
        "fldinst",
    }
    stack = []
    ignorable = False
    ucskip = 1
    curskip = 0
    out = []
    i = 0
    n = len(rtf_text)

    while i < n:
        ch = rtf_text[i]
        if ch == "{":
            stack.append((ucskip, ignorable))
            i += 1
        elif ch == "}":
            if stack:
                ucskip, ignorable = stack.pop()
            curskip = 0
            i += 1
        elif ch == "\\":
            i += 1
            if i >= n:
                break
            nxt = rtf_text[i]
            if nxt in ("\\", "{", "}"):
                if not ignorable:
                    out.append(nxt)
                i += 1
            elif nxt == "'":
                hex_val = rtf_text[i + 1 : i + 3]
                if len(hex_val) == 2:
                    try:
                        byte_ch = bytes.fromhex(hex_val).decode("cp1252", errors="replace")
                        if not ignorable and curskip == 0:
                            out.append(byte_ch)
                    except ValueError:
                        pass
                    i += 3
                else:
                    i += 1
            elif nxt == "*":
                ignorable = True
                i += 1
            elif nxt == "~":
                if not ignorable:
                    out.append(" ")
                i += 1
            elif nxt in ("\r", "\n"):
                if not ignorable:
                    out.append("\n")
                i += 1
            else:
                m = re.match(r"([a-zA-Z]+)(-?\d+)? ?", rtf_text[i:])
                if m:
                    word = m.group(1)
                    arg = m.group(2)
                    i += len(m.group(0))
                    if word in skip_destinations:
                        ignorable = True
                    elif word == "uc" and arg is not None:
                        ucskip = max(0, int(arg))
                    elif word == "u" and arg is not None:
                        code = int(arg)
                        if code < 0:
                            code += 65536
                        if not ignorable:
                            out.append(chr(code))
                        curskip = ucskip
                    elif not ignorable:
                        if word in ("par", "line", "row"):
                            out.append("\n")
                        elif word in ("tab", "cell"):
                            out.append(" | " if word == "cell" else " ")
                else:
                    i += 1
        elif ch in ("\r", "\n"):
            i += 1
        else:
            if curskip > 0:
                curskip -= 1
            elif not ignorable:
                out.append(ch)
            i += 1

    return "".join(out)


def extract_doc(file_path):
    """Extract text and tables from legacy .doc (OLE2, RTF, HTML-wrapped, or ZIP) files."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"DOC file not found: {file_path}")

    raw_bytes = file_path.read_bytes()
    if not raw_bytes:
        raise ValueError("The uploaded .doc file is empty.")

    head = raw_bytes.lstrip()
    extraction_method = "doc_binary"

    if raw_bytes.startswith(b"PK\x03\x04"):
        result = extract_docx(file_path)
        result["file_type"] = "doc"
        result["file_extension"] = ".doc"
        return result

    if head[:256].lower().startswith((b"<!doctype html", b"<html")):
        result = extract_html(file_path)
        result["file_type"] = "doc"
        result["file_extension"] = ".doc"
        return result

    if head.startswith(b"{\\rtf"):
        text = _extract_rtf_text(decode_text_bytes(raw_bytes))
        extraction_method = "doc_rtf"
    elif raw_bytes.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        text = _extract_ole2_doc_text(raw_bytes)
        extraction_method = "doc_ole2"
    else:
        raise ValueError(
            f"Unsupported or corrupted .doc file '{file_path.name}'."
        )

    raw_pages = [p for p in text.split("---PAGE_BREAK---")]
    extracted_pages = []
    for idx, page_raw in enumerate(raw_pages, start=1):
        cleaned = clean_text(page_raw)
        if cleaned or idx == 1:
            extracted_pages.append({
                "page_number": idx,
                "text": cleaned,
                "extraction_method": extraction_method,
            })

    full_text = "\n".join(p["text"] for p in extracted_pages)
    return {
        "document_name": file_path.name,
        "document_type": classify_document(full_text),
        "file_type": "doc",
        "file_extension": ".doc",
        "total_pages": len(extracted_pages),
        "has_extractable_text": bool(full_text.strip()),
        "pages": extracted_pages,
    }


def extract_html_text(html_string):
    """Parse HTML string into readable structured text preserving headings and tables."""
    if not html_string or not html_string.strip():
        return ""

    soup = BeautifulSoup(html_string, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "template"]):
        tag.decompose()

    title_text = ""
    if soup.title and soup.title.string:
        title_text = soup.title.string.strip()

    for br in soup.find_all("br"):
        br.replace_with("\n")

    # Convert tables into clean pipe-separated lines before extracting text
    for table in soup.find_all("table"):
        row_lines = []
        for tr in table.find_all("tr"):
            cells = [
                re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).strip()
                for cell in tr.find_all(["th", "td"])
            ]
            if any(cells):
                row_lines.append(" | ".join(cells))
        table.replace_with("\n" + "\n".join(row_lines) + "\n")

    root = soup.body if soup.body else soup
    lines = []
    if title_text and title_text.lower() not in root.get_text(" ", strip=True).lower():
        lines.append(title_text)

    block_tags = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "div", "section", "article", "pre", "tr"]
    for element in list(root.find_all(block_tags)):
        element.insert_before("\n")
        element.insert_after("\n")

    raw_text = root.get_text()
    if lines:
        raw_text = "\n".join(lines) + "\n\n" + raw_text

    return clean_text(raw_text)


def extract_html(file_path):
    """Extract readable medical report text and tables from an .html file."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"HTML file not found: {file_path}")

    raw_bytes = file_path.read_bytes()
    html_text = decode_text_bytes(raw_bytes)
    cleaned = extract_html_text(html_text)

    return {
        "document_name": file_path.name,
        "document_type": classify_document(cleaned),
        "file_type": "html",
        "file_extension": ".html",
        "total_pages": 1,
        "has_extractable_text": bool(cleaned.strip()),
        "pages": [
            {
                "page_number": 1,
                "text": cleaned,
                "extraction_method": "html_parser",
            }
        ],
    }


def extract_txt(file_path):
    """Extract readable text from a plain .txt medical report."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Text file not found: {file_path}")

    raw_bytes = file_path.read_bytes()
    text = decode_text_bytes(raw_bytes)
    cleaned = clean_text(text)

    return {
        "document_name": file_path.name,
        "document_type": classify_document(cleaned),
        "file_type": "txt",
        "file_extension": ".txt",
        "total_pages": 1,
        "has_extractable_text": bool(cleaned.strip()),
        "pages": [
            {
                "page_number": 1,
                "text": cleaned,
                "extraction_method": "plain_text",
            }
        ],
    }
