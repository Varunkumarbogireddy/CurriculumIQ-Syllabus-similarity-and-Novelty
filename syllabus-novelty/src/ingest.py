"""Read syllabus files (PDF / DOCX / TXT) and segment them into structured sections."""
from __future__ import annotations
import re, pathlib, hashlib
from dataclasses import dataclass, field
from .preprocess import clean_text

# order matters: more specific headings first
HEADINGS = [
    ("prerequisites", r"pre-?requisites?"),
    ("outcomes", r"(?:learning|course)\s*outcomes?|outcomes?"),
    ("objectives", r"(?:course\s*)?objectives?|aims?"),
    ("textbooks", r"text\s*books?|references?|reading\s*list"),
    ("assessment", r"assessment|evaluation|grading"),
    ("code", r"course\s*code|code"),
    ("title", r"course\s*title|title"),
    ("units", r"syllabus|units?|course\s*contents?|contents?"),
]
_HEAD_RES = [(k, re.compile(rf"^\s*(?:{p})\s*:?\s*(.*)$", re.I)) for k, p in HEADINGS]
_UNIT_RE = re.compile(r"^\s*(?:unit|module)\s*[\w.]+\s*[:.\-\u2013]\s*(.*)$", re.I)


@dataclass
class Course:
    course_id: str
    dept: str
    title: str = ""
    sections: dict = field(default_factory=dict)     # name -> text
    units: list = field(default_factory=list)        # [(unit_title, unit_text)]
    raw_text: str = ""
    source: str = ""

    @property
    def full_text(self) -> str:
        body = " ".join(v for k, v in self.sections.items() if k not in ("code", "assessment"))
        return clean_text(body + " " + self.title)

    @property
    def fingerprint(self) -> str:
        return hashlib.md5(self.raw_text.encode("utf8", "ignore")).hexdigest()[:10]


def read_file(path) -> str:
    """Extract raw text from a PDF, DOCX or TXT file (path or file-like with .name)."""
    name = str(getattr(path, "name", path)).lower()
    is_stream = hasattr(path, "read")
    data = path if is_stream else open(path, "rb")
    try:
        if name.endswith(".pdf"):
            from pypdf import PdfReader
            return "\n".join((p.extract_text() or "") for p in PdfReader(data).pages)
        if name.endswith(".docx"):
            import docx
            d = docx.Document(data)
            lines = [p.text for p in d.paragraphs]
            for t in d.tables:
                lines += [" | ".join(c.text for c in r.cells) for r in t.rows]
            return "\n".join(lines)
        raw = data.read()
        return raw.decode("utf8", "ignore") if isinstance(raw, bytes) else raw
    finally:
        if not is_stream:
            data.close()


def parse_text(text: str, course_id: str = "UPLOADED", dept: str | None = None, source: str = "") -> Course:
    """Segment raw syllabus text into sections and units."""
    secs: dict[str, list] = {}
    current = None
    for line in text.splitlines():
        if not line.strip():
            continue
        matched = False
        if len(line) < 300 and not _UNIT_RE.match(line):
            for key, rx in _HEAD_RES:
                m = rx.match(line)
                if m and len(line.split(":")[0]) <= 40:
                    current = key
                    secs.setdefault(key, [])
                    if m.group(1).strip():
                        secs[key].append(m.group(1).strip())
                    matched = True
                    break
        if not matched:
            secs.setdefault(current or "preamble", []).append(line.strip())
    sections = {k: " ".join(v) for k, v in secs.items()}

    units, buf = [], None
    for line in secs.get("units", []):
        m = _UNIT_RE.match(line)
        if m:
            if buf:
                units.append(tuple(buf))
            buf = [m.group(1).strip(), ""]
        elif buf is not None:
            buf[1] += " " + line
        else:
            buf = [line, ""]
    if buf:
        units.append(tuple(buf))
    units = [(t.strip(), clean_text(d)) for t, d in units if (t + d).strip()]
    # the segmenter treats "Unit 1: ..." as content, so rebuild unit text from raw lines
    if not units and sections.get("units"):
        units = [(sections["units"][:80], sections["units"])]

    title = sections.get("title", "") or (text.strip().splitlines()[0][:100] if text.strip() else "")
    if dept is None:
        m = re.match(r"[A-Za-z]+", course_id)
        dept = m.group(0).upper() if m else "UNK"
    return Course(course_id, dept, title, sections, units, text, source)


def load_corpus(folder) -> dict:
    """Load every syllabus file in a folder. File stem = course id (e.g. CSE101.txt)."""
    store = {}
    for p in sorted(pathlib.Path(folder).glob("*")):
        if p.suffix.lower() in (".txt", ".pdf", ".docx"):
            c = parse_text(read_file(p), course_id=p.stem, source=p.name)
            store[c.course_id] = c
    return store
