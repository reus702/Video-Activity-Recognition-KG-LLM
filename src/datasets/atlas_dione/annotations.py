import io
import re
from collections import defaultdict
from pathlib import PurePosixPath
from tarfile import open as open_tar
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ACTIONS = (
    "1 arm placing", "2 arms placing", "Placing Rings", "Placing Rings 2 arms",
    "Pull Off", "Pull Through", "Suture Pick Up", "Suture Pull Through", "Suture Tie",
    "UVA Pick Up", "UVA Pull Through", "UVA Tie",
)
_LABELS = {label.casefold(): label for label in ACTIONS} | {"pull though": "Pull Through"}
_XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_FLAG = re.compile(r"\s*\((attempt|partial)\)\s*$", re.IGNORECASE)


def archive_members(archive, suffix):
    """Stream data files from the release and ignore macOS archive metadata."""
    with open_tar(archive, "r|gz") as source:
        for member in source:
            path = PurePosixPath(member.name)
            if (member.isfile() and path.suffix.casefold() == suffix
                    and not any(part.startswith("._") or part == "__MACOSX" for part in path.parts)):
                with source.extractfile(member) as stream:
                    yield path, stream.read()


def _spreadsheet_rows(data):
    with ZipFile(io.BytesIO(data)) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            nodes = ET.fromstring(book.read("xl/sharedStrings.xml"))
            strings = ["".join(part.text or "" for part in node.iter(_XML + "t")) for node in nodes]
        sheets = sorted(name for name in book.namelist() if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", name))
        for name in sheets:
            sheet = ET.fromstring(book.read(name)).find(_XML + "sheetData")
            for row in sheet:
                values = {}
                for cell in row:
                    kind = cell.get("t")
                    value = cell.findtext(_XML + "v")
                    if kind == "s":
                        value = strings[int(value)]
                    elif kind == "inlineStr":
                        value = "".join(part.text or "" for part in cell.iter(_XML + "t"))
                    if value is not None and value.strip():
                        column = re.match(r"[A-Z]+", cell.attrib["r"]).group()
                        values[column] = value.strip()
                if values and values.get("A", "").casefold() != "clip":
                    yield values


def _parse_workbook(path, data):
    if not path.stem.endswith("_Clip_List"):
        raise ValueError(f"Unexpected annotation workbook name: {path}")
    recording_id = path.stem.removesuffix("_Clip_List")
    subject_id = recording_id.split("_", 1)[0]
    intervals = []
    seen = set()
    for row in _spreadsheet_rows(data):
        if set(row) != set("ABCD"):
            raise ValueError(f"Unexpected annotation columns in {path}: {row}")
        segment_id, start, end = int(row["A"]), float(row["B"]), float(row["C"])
        if segment_id in seen or not 0 <= start < end < float("inf"):
            raise ValueError(f"Duplicate segment or invalid interval in {path}: {row}")
        seen.add(segment_id)
        raw = row["D"]
        flag = _FLAG.search(raw)
        name = _FLAG.sub("", raw).replace(",", "").strip().casefold()
        if name not in _LABELS:
            raise ValueError(f"Unknown ATLAS Dione action {raw!r} in {path}")
        intervals.append({"recording_id": recording_id, "subject_id": subject_id,
                          "segment_id": segment_id, "clip_id": f"{recording_id}:{segment_id}",
                          "start_seconds": start, "end_seconds": end, "raw_action": raw,
                          "ground_truth": _LABELS[name], "status": flag[1].casefold() if flag else "unmarked",
                          "annotation_member": str(path)})
    if not intervals:
        raise ValueError(f"No ATLAS Dione intervals in {path}")
    return recording_id, intervals


def max_cross_action_overlap(clips):
    """Find the longest overlap with a differently labeled interval in each recording."""
    by_recording = defaultdict(list)
    for clip in clips:
        by_recording[clip["recording_id"]].append(clip)
    return {clip["clip_id"]: max((min(clip["end_seconds"], other["end_seconds"])
                                  - max(clip["start_seconds"], other["start_seconds"])
                                  for other in group if clip["ground_truth"] != other["ground_truth"]), default=0)
            for group in by_recording.values() for clip in group}


def load_intervals(archive):
    recordings = {}
    for path, data in archive_members(archive, ".xlsx"):
        recording_id, intervals = _parse_workbook(path, data)
        if recording_id in recordings:
            raise ValueError(f"Duplicate annotation workbook: {recording_id}")
        recordings[recording_id] = intervals
    if not recordings:
        raise ValueError("ATLAS Dione timestamp archive contains no annotated recordings")
    overlaps = max_cross_action_overlap(clip for rows in recordings.values() for clip in rows)
    for rows in recordings.values():
        for clip in rows:
            clip["cross_action_overlap_seconds"] = max(0.0, overlaps[clip["clip_id"]])
    return recordings
