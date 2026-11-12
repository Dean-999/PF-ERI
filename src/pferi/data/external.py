"""Acquisition receipts and metadata-only intake for registered external sources."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image

from pferi.data.core import load_config, sha256_file
from pferi.io import _atomic_write_json


EIDC_BASE = "https://catalogue.ceh.ac.uk/datastore/eidchub/c099d04e-72e0-4ee9-ac72-11dc004ec1f6/"
EIDC_CATALOGUE = "lynx_2012-2018_image_catalogue.csv"
EIDC_CAMERA_DETAILS = "lynx_camera_details.csv"
EIDC_CATALOGUE_SHA256 = "b7f2f98257217eebd2fe9b13b9d0dbfea84974f90f208c24e3f65cadfa00ce65"
ZAGREB_WORKBOOK = "CM_caret_data_sample.xlsx"
ZAGREB_WORKBOOK_URL = (
    "https://raw.githubusercontent.com/iratop-droid/Whiskerbook-ArgusWild/main/CM_caret_data_sample.xlsx"
)
ZAGREB_WORKBOOK_SHA256 = "7551512e04e6cb6d16967b3ec3ad457bced54f2f35bfcfe7926233abe1bdf229"
MAX_ADVERTISED_BYTES = 8 * 1024**3
MAX_WORKERS = 4
TIMEOUT_SECONDS = 60
_RECEIPT = "acquisition.json"
_INDEX_ROOT = "_catalogue"
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif"}
_MEDIA_SUFFIXES = _IMAGE_SUFFIXES | {
    ".3gp", ".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg",
    ".webm", ".wmv",
}
_SOURCE_IDS = {"eidc_chornobyl", "bavarian_flank", "crolynx_zagreb"}
_IDENTITY_FIELDS = (
    "Project_ID", "Setup", "Camera_Trap_Location_ID", "Image_Location_Folder_Name",
    "First_Image_Per_Triggering_Event", "Last_Image_Per_Triggering_Event",
    "Triggering_Event_Number", "Date_And_Time_Image_Taken", "Lynx_ID",
)
_EVENT_FIELDS = (
    "Project_ID", "Setup", "Camera_Trap_Location_ID", "Image_Location_Folder_Name",
    "Triggering_Event_Number", "Date_And_Time_Image_Taken",
)
_XLSX_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _safe_relative(value: str) -> str:
    parsed = urlsplit(value)
    decoded = unquote(parsed.path)
    parts = decoded.split("/")
    if (parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or not decoded
            or decoded.startswith("/") or "\\" in decoded
            or any(part in {"", ".", ".."} for part in parts)):
        raise ValueError(f"unsafe external source path: {value!r}")
    return PurePosixPath(*parts).as_posix()


def _safe_target(root: Path, relative: str, *, create_parents: bool) -> Path:
    relative = _safe_relative(relative)
    if root.is_symlink():
        raise ValueError(f"external destination is a symlink: {root}")
    if create_parents:
        root.mkdir(parents=True, exist_ok=True)
    elif not root.is_dir():
        raise ValueError(f"external destination root is missing: {root}")
    base = root.resolve()
    target = base
    parts = PurePosixPath(relative).parts
    for part in parts[:-1]:
        target = target / part
        if target.is_symlink():
            raise ValueError(f"symlink in external destination path: {target}")
        if target.exists() and not target.is_dir():
            raise ValueError(f"non-directory in external destination path: {target}")
        if create_parents:
            target.mkdir(exist_ok=True)
    target = target / parts[-1]
    if target.is_symlink():
        raise ValueError(f"symlink in external destination path: {target}")
    if not target.resolve(strict=False).is_relative_to(base):
        raise ValueError(f"external destination path escapes root: {relative!r}")
    return target


def _load_prior_receipt(destination: Path) -> tuple[dict, dict[str, dict]]:
    receipt_path = destination / _RECEIPT
    if receipt_path.is_symlink():
        raise ValueError(f"acquisition receipt is a symlink: {receipt_path}")
    if not receipt_path.exists():
        return {}, {}
    with receipt_path.open(encoding="utf-8") as handle:
        receipt = json.load(handle)
    if (not isinstance(receipt, dict)
            or receipt.get("schema_version") != "pferi.eidc.acquisition.1"
            or receipt.get("source_url") != EIDC_BASE
            or not isinstance(receipt.get("files"), list)):
        raise ValueError(f"unrecognized EIDC acquisition receipt: {receipt_path}")
    previous = {}
    for record in receipt["files"]:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError(f"invalid file entry in acquisition receipt: {receipt_path}")
        relative = _safe_relative(record["path"])
        if relative in previous:
            raise ValueError(f"duplicate path in acquisition receipt: {relative}")
        previous[relative] = record
    return receipt, previous


class _ListingParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.entries: list[dict[str, str]] = []
        self.current: dict[str, str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            if self.current is not None:
                self.entries.append(self.current)
            href = dict(attrs).get("href")
            self.current = {"href": href or "", "text": "", "trailing": ""}

    def handle_data(self, data):
        if self.current is not None:
            self.current["text"] += data
        elif self.entries:
            self.entries[-1]["trailing"] += data

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self.current is not None:
            self.entries.append(self.current)
            self.current = None

    def close(self):
        super().close()
        if self.current is not None:
            self.entries.append(self.current)
            self.current = None


def _advertised_size(context: str) -> tuple[int, str, bool]:
    match = re.search(r"([0-9]+)\s*$", context.strip())
    if not match:
        raise ValueError(f"file listing has no advertised size: {context.strip()!r}")
    return int(match.group(1)), match.group(1), True


def _listing_entries(html: bytes, directory: str, listing_url: str) -> tuple[list[dict], list[dict]]:
    parser = _ListingParser()
    parser.feed(html.decode("utf-8"))
    parser.close()
    directories, files = [], []
    for entry in parser.entries:
        href = entry["href"]
        parsed = urlsplit(href)
        if not parsed.path and parsed.query:
            continue
        if parsed.path in {"../", ".."} and not parsed.query:
            continue
        if not href:
            continue
        if parsed.query or parsed.fragment or parsed.scheme or parsed.netloc:
            raise ValueError(f"unsafe link in EIDC listing: {href!r}")
        relative_part = _safe_relative(href.rstrip("/") if href.endswith("/") else href)
        relative = PurePosixPath(directory, relative_part).as_posix() if directory else relative_part
        url = urljoin(listing_url, href)
        if href.endswith("/"):
            directories.append({"directory": relative, "url": url})
        else:
            size, size_text, size_exact = _advertised_size(entry["trailing"])
            files.append({
                "path": relative, "url": url, "advertised_size_bytes": size,
                "advertised_size": size_text, "advertised_size_exact": size_exact,
            })
    return directories, files


class _OperationError(RuntimeError):
    def __init__(self, url: str, relative: str, cause: Exception):
        self.url, self.path, self.cause = url, relative, cause
        super().__init__(f"failed to acquire {url} as {relative}: {type(cause).__name__}: {cause}")


def _write_download(
    destination: Path,
    relative: str,
    url: str,
    kind: str,
    prior: dict[str, dict],
    *,
    advertised: dict | None = None,
    expected_sha256: str | None = None,
    read_content: bool = False,
) -> tuple[dict, bytes | None]:
    target = _safe_target(destination, relative, create_parents=True)
    old = prior.get(relative)
    try:
        if old and old.get("url") != url:
            raise FileExistsError(f"receipt binds {relative} to a different URL")
        if target.exists():
            if not old or not isinstance(old.get("sha256"), str):
                raise FileExistsError(f"unreceipted destination file exists: {relative}")
            digest = sha256_file(target)
            if digest != old["sha256"]:
                raise FileExistsError(f"destination conflicts with verified receipt bytes: {relative}")
            if expected_sha256 and digest != expected_sha256:
                raise ValueError(f"verified receipt does not match expected source hash: {relative}")
            content = target.read_bytes() if read_content else None
            return old, content

        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".part", dir=target.parent)
        temporary = Path(temporary_name)
        digest = hashlib.sha256()
        size = 0
        try:
            with os.fdopen(descriptor, "wb") as output, urlopen(url, timeout=TIMEOUT_SECONDS) as response:
                advertised_length = response.headers.get("Content-Length")
                expected_length = int(advertised_length) if advertised_length is not None else None
                content_type = response.headers.get("Content-Type", "")
                while block := response.read(1024 * 1024):
                    output.write(block)
                    digest.update(block)
                    size += len(block)
                output.flush()
                os.fsync(output.fileno())
            actual_sha = digest.hexdigest()
            if expected_length is not None and size != expected_length:
                raise OSError(f"Content-Length {expected_length} did not match received {size} bytes")
            # Publisher HTML can be transformed by the serving proxy; retain its response representation.
            if (advertised and advertised["advertised_size_exact"]
                    and size != advertised["advertised_size_bytes"] and kind != "publisher_document"):
                raise OSError(
                    f"advertised size {advertised['advertised_size_bytes']} did not match received {size} bytes"
                )
            if expected_sha256 and actual_sha != expected_sha256:
                raise ValueError(f"SHA-256 did not match expected source digest for {relative}")
            if old and actual_sha != old.get("sha256"):
                raise ValueError(f"retrieved bytes conflict with verified receipt for {relative}")
            if PurePosixPath(relative).suffix.lower() == ".jpg":
                with Image.open(temporary) as image:
                    image.verify()
            try:
                os.link(temporary, target)
            except FileExistsError as error:
                raise FileExistsError(f"destination appeared during acquisition: {relative}") from error
        finally:
            temporary.unlink(missing_ok=True)
        record = {
            "url": url, "path": relative, "size_bytes": size, "sha256": actual_sha, "kind": kind,
            "response_content_type": content_type,
        }
        if kind == "publisher_document":
            record["representation"] = "HTTP_RESPONSE_SNAPSHOT_NOT_AT_REST_FILE"
        if advertised:
            record.update({
                "advertised_size": advertised["advertised_size"],
                "advertised_size_bytes": advertised["advertised_size_bytes"],
                "advertised_size_matches_received": size == advertised["advertised_size_bytes"],
            })
        return record, target.read_bytes() if read_content else None
    except Exception as error:
        if isinstance(error, _OperationError):
            raise
        raise _OperationError(url, relative, error) from error


def _run_batch(items: list, worker, on_success) -> dict:
    results, futures = {}, {}
    failure = None
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, max(1, len(items)))) as pool:
        futures = {pool.submit(worker, item): item for item in items}
        for future in as_completed(futures):
            item = futures[future]
            if future.cancelled():
                continue
            try:
                result = future.result()
                on_success(result)
                key = item["directory"] if isinstance(item, dict) and "directory" in item else item["path"]
                results[key] = result
            except Exception as error:
                if failure is None:
                    failure = error
                    for pending in futures:
                        if pending is not future:
                            pending.cancel()
    if failure:
        raise failure
    return results


def _failure_record(error: Exception) -> dict:
    if isinstance(error, _OperationError):
        return {
            "type": type(error.cause).__name__, "message": str(error.cause),
            "url": error.url, "path": error.path,
        }
    return {"type": type(error).__name__, "message": str(error)}


def fetch_eidc(destination: Path) -> dict:
    """Acquire the public EIDC listing, CSV metadata, and every listed file atomically."""
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError(f"EIDC destination is a symlink: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    prior_receipt, prior = _load_prior_receipt(destination)
    failures = list(prior_receipt.get("failure_history", []))
    if prior_receipt.get("failure"):
        previous_failure = {key: prior_receipt.get(key) for key in (
            "started_utc", "completed_utc", "failure",
        )}
        if previous_failure not in failures:
            failures.append(previous_failure)
    started = _utc_now()
    receipt = {
        "schema_version": "pferi.eidc.acquisition.1", "source_url": EIDC_BASE,
        "started_utc": started, "completed_utc": None, "status": "IN_PROGRESS",
        "max_advertised_bytes": MAX_ADVERTISED_BYTES, "worker_limit": MAX_WORKERS,
        "timeout_seconds": TIMEOUT_SECONDS,
        "files": sorted(prior_receipt.get("files", []), key=lambda item: item["path"]),
        "failure": None, "failure_history": failures,
        "implementation_sha256": sha256_file(Path(__file__)),
    }
    receipt_path = _safe_target(destination, _RECEIPT, create_parents=True)
    if receipt_path.exists() and not prior_receipt:
        raise FileExistsError(f"unrecognized existing receipt: {receipt_path}")
    _atomic_write_json(receipt, receipt_path)
    registered = {record["path"]: record for record in receipt["files"]}

    def on_success(result):
        record, _ = result
        if record["path"] not in registered:
            registered[record["path"]] = record
            receipt["files"].append(record)
            receipt["files"].sort(key=lambda item: item["path"])
            _atomic_write_json(receipt, receipt_path)

    def fetch_one(entry, kind, *, expected_sha256=None, read_content=False):
        return _write_download(
            destination, entry["path"], entry["url"], kind, prior,
            advertised=entry.get("advertised"), expected_sha256=expected_sha256,
            read_content=read_content,
        )

    try:
        # shortcut: resume uses the verified saved listing snapshot; start a new destination to refresh it.
        root_index = {"path": f"{_INDEX_ROOT}/index.html", "url": EIDC_BASE}
        root_record, root_bytes = _write_download(
            destination, root_index["path"], root_index["url"], "catalogue_index", prior,
            read_content=True,
        )
        on_success((root_record, root_bytes))
        dirs, files = _listing_entries(root_bytes or b"", "", EIDC_BASE)
        all_files = list(files)
        seen_dirs = set()
        while dirs:
            batch = []
            for directory in dirs:
                if directory["directory"] in seen_dirs:
                    raise ValueError(f"duplicate EIDC directory listing: {directory['directory']}")
                seen_dirs.add(directory["directory"])
                batch.append({
                    "directory": directory["directory"], "url": directory["url"],
                    "path": f"{_INDEX_ROOT}/{directory['directory']}/index.html",
                })
            dirs = []

            def fetch_index(entry):
                return _write_download(
                    destination, entry["path"], entry["url"], "catalogue_index", prior,
                    read_content=True,
                )

            fetched = _run_batch(batch, fetch_index, on_success)
            for entry in batch:
                _, content = fetched[entry["directory"]]
                child_dirs, child_files = _listing_entries(content or b"", entry["directory"], entry["url"])
                dirs.extend(child_dirs)
                all_files.extend(child_files)

        paths = [entry["path"] for entry in all_files]
        if len(paths) != len(set(paths)):
            raise ValueError("duplicate file paths in EIDC listings")
        required = {EIDC_CATALOGUE, EIDC_CAMERA_DETAILS}
        root_csvs = {entry["path"] for entry in all_files if "/" not in entry["path"]}
        if EIDC_CATALOGUE not in root_csvs:
            raise ValueError(f"EIDC listing does not advertise {EIDC_CATALOGUE}")
        advertised_total = sum(entry["advertised_size_bytes"] for entry in all_files)
        receipt["advertised_file_bytes"] = advertised_total
        receipt["advertised_file_count"] = len(all_files)
        receipt["camera_details_advertised"] = EIDC_CAMERA_DETAILS in root_csvs
        if advertised_total > MAX_ADVERTISED_BYTES:
            raise ValueError(
                f"EIDC advertised file total {advertised_total} exceeds {MAX_ADVERTISED_BYTES}-byte intake cap"
            )

        tasks = []
        for entry in all_files:
            ext = PurePosixPath(entry["path"]).suffix.lower()
            kind = "metadata_csv" if entry["path"] in required else (
                "raw_media" if ext in _MEDIA_SUFFIXES else (
                    "publisher_document" if ext in {".html", ".htm"} else "unclassified_file"
                )
            )
            tasks.append({
                **entry, "advertised": entry,
                "kind": kind,
                "expected_sha256": EIDC_CATALOGUE_SHA256 if entry["path"] == EIDC_CATALOGUE else None,
            })
        _run_batch(
            tasks,
            lambda entry: fetch_one(
                entry, entry["kind"], expected_sha256=entry["expected_sha256"],
            ),
            on_success,
        )
        if required - root_csvs:
            receipt["missing_advertised_files"] = sorted(required - root_csvs)
        receipt["files"].sort(key=lambda item: item["path"])
        receipt["status"] = "COMPLETED"
        receipt["completed_utc"] = _utc_now()
        receipt["failure"] = None
        _atomic_write_json(receipt, receipt_path)
        return receipt
    except Exception as error:
        receipt["files"].sort(key=lambda item: item["path"])
        receipt["status"] = "FAILED"
        receipt["completed_utc"] = _utc_now()
        receipt["failure"] = _failure_record(error)
        receipt["failure_history"].append({key: receipt[key] for key in (
            "started_utc", "completed_utc", "failure",
        )})
        _atomic_write_json(receipt, receipt_path)
        raise


def _source_tree(root: Path) -> tuple[Path, list[Path]]:
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"external source root is a symlink: {root}")
    if not root.exists():
        return root, []
    if not root.is_dir():
        raise ValueError(f"external source root is not a directory: {root}")
    root = root.resolve(strict=True)
    resolved = root
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink in external source package: {path}")
        resolved_path = path.resolve(strict=True)
        if not resolved_path.is_relative_to(resolved):
            raise ValueError(f"external source path escapes root: {path}")
        if path.is_dir():
            continue
        if stat.S_ISREG(path.stat().st_mode):
            files.append(path)
    return resolved, files


def _file_inventory(root: Path, files: list[Path], *, image_dimensions: bool) -> list[dict]:
    result = []
    for path in files:
        item = {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if image_dimensions and path.suffix.lower() in _IMAGE_SUFFIXES:
            try:
                with Image.open(path) as image:
                    item["image_dimensions"] = [image.width, image.height]
                    image.load()
                item["image_dimensions_status"] = "READABLE"
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
                item["image_dimensions"] = None
                item["image_dimensions_status"] = "UNREADABLE"
                item["image_dimensions_error"] = f"{type(error).__name__}: {error}"
        result.append(item)
    return result


def _endpoint_match(value: str | None, folder: str | None, media_paths: list[str]) -> dict:
    if value == "n/a":
        return {"status": "NOT_APPLICABLE", "source_value": value, "matched_path": None}
    if value is None or value == "":
        return {"status": "MISSING_ENDPOINT", "source_value": value, "matched_path": None}
    if "\\" in value or value.startswith("/") or any(part == ".." for part in value.split("/")):
        return {"status": "UNSAFE_ENDPOINT_PATH", "source_value": value, "matched_path": None}
    explicit_extension = bool(PurePosixPath(value).suffix)
    value_path = PurePosixPath(value)
    if "/" in value:
        candidates = [
            path for path in media_paths
            if path == value or (not explicit_extension and PurePosixPath(path).with_suffix("").as_posix() == value)
        ]
    elif explicit_extension:
        candidates = [path for path in media_paths if PurePosixPath(path).name == value]
    else:
        candidates = [path for path in media_paths if PurePosixPath(path).stem == value]
    if folder:
        folder_parts = PurePosixPath(folder).parts
        scoped = [path for path in candidates if any(
            PurePosixPath(path).parts[index:index + len(folder_parts)] == folder_parts
            for index in range(len(PurePosixPath(path).parts) - len(folder_parts) + 1)
        )]
        if scoped:
            candidates = scoped
        else:
            return {"status": "FOLDER_MISMATCH", "source_value": value, "matched_path": None}
    candidates = sorted(set(candidates))
    if len(candidates) == 1:
        return {
            "status": "MATCHED_EXACT_FILENAME" if explicit_extension else "MATCHED_UNAMBIGUOUS_STEM",
            "source_value": value, "matched_path": candidates[0],
        }
    if candidates:
        return {"status": "AMBIGUOUS_MATCH", "source_value": value, "matched_path": None,
                "candidate_paths": candidates}
    return {"status": "NO_MATCH", "source_value": value, "matched_path": None}


def _eidc_catalogue(csv_path: Path, media_paths: list[str]) -> dict:
    required = set(_IDENTITY_FIELDS) | set(_EVENT_FIELDS)
    rows, state_counts, event_groups = [], Counter(), defaultdict(list)
    specific_codes = set()
    with csv_path.open(newline="", encoding="cp1252") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        if len(header) != len(set(header)):
            raise ValueError("EIDC catalogue contains duplicate column names")
        missing = required - set(header)
        if missing:
            raise ValueError(f"EIDC catalogue missing required columns: {sorted(missing)}")
        previous_line = reader.line_num
        for row_number, raw in enumerate(reader, start=1):
            line_number = previous_line + 1
            previous_line = reader.line_num
            if None in raw:
                raise ValueError(f"EIDC catalogue row {row_number} has more fields than its header")
            if any(value is None for value in raw.values()):
                raise ValueError(f"EIDC catalogue row {row_number} has fewer fields than its header")
            values = dict(raw)
            lynx_id = values["Lynx_ID"]
            if lynx_id == "n/a":
                state = "NO_LYNX_RECORDED"
            elif lynx_id == "n/id":
                state = "UNIDENTIFIABLE"
            elif lynx_id is None or lynx_id == "":
                state = "MISSING_ID_VALUE"
            else:
                state = "SOURCE_SPECIFIC_ID_CODE"
                specific_codes.add(lynx_id)
            state_counts[state] += 1
            group_key = {field: values[field] for field in _EVENT_FIELDS}
            has_event = all(values[field] not in {"", "n/a"} for field in (
                "Triggering_Event_Number", "Date_And_Time_Image_Taken",
            ))
            if has_event:
                event_groups[json.dumps(group_key, ensure_ascii=False, sort_keys=True)].append(line_number)
            endpoint_results = {
                "first": _endpoint_match(
                    values["First_Image_Per_Triggering_Event"],
                    values["Image_Location_Folder_Name"], media_paths,
                ),
                "last": _endpoint_match(
                    values["Last_Image_Per_Triggering_Event"],
                    values["Image_Location_Folder_Name"], media_paths,
                ),
            }
            row = {
                "line_number": line_number, "fields": values,
                "source_identity_status": state,
                "source_identity_code": f"eidc_chornobyl:{lynx_id}" if state == "SOURCE_SPECIFIC_ID_CODE" else None,
                "event_candidate_key": group_key if has_event else None,
                "endpoint_matches": endpoint_results,
            }
            rows.append(row)

    references_by_media = defaultdict(dict)
    matched_endpoint_reference_count = 0
    for row in rows:
        for endpoint, result in row["endpoint_matches"].items():
            if result["status"] not in {"MATCHED_EXACT_FILENAME", "MATCHED_UNAMBIGUOUS_STEM"}:
                continue
            matched_endpoint_reference_count += 1
            path = result["matched_path"]
            reference = references_by_media[path].setdefault(row["line_number"], {
                "line_number": row["line_number"], "endpoints": [],
                "source_identity_status": row["source_identity_status"],
                "source_identity_code": row["source_identity_code"],
                "event_candidate_key": row["event_candidate_key"],
            })
            reference["endpoints"].append(endpoint)

    indexed_media = []
    for path in sorted(set(media_paths)):
        references = sorted(references_by_media[path].values(), key=lambda item: item["line_number"])
        for reference in references:
            reference["endpoints"].sort(key=("first", "last").index)
        indexed_media.append({
            "path": path,
            "association_status": "ENDPOINT_REFERENCE_ONLY" if references else "NO_ENDPOINT_REFERENCE",
            "source_references": references,
            "image_instance_identity_target_status": "UNAVAILABLE_NO_IMAGE_INSTANCE_EXPORT",
        })
    linked_media_file_count = sum(bool(item["source_references"]) for item in indexed_media)
    source_row_media_link_count = sum(len(item["source_references"]) for item in indexed_media)
    media_with_multiple_referenced_specific_codes = sum(
        len({reference["source_identity_code"] for reference in item["source_references"]
             if reference["source_identity_status"] == "SOURCE_SPECIFIC_ID_CODE"
             and reference["source_identity_code"]}) > 1
        for item in indexed_media
    )

    missing_endpoints = [
        {"line_number": row["line_number"], "endpoint": endpoint, **result}
        for row in rows for endpoint, result in row["endpoint_matches"].items()
        if not result["status"].startswith("MATCHED_") and result["status"] != "NOT_APPLICABLE"
    ]
    event_candidates = [
        {"key": json.loads(key), "row_count": len(line_numbers), "line_numbers": line_numbers}
        for key, line_numbers in sorted(event_groups.items())
    ]
    return {
        "encoding": "cp1252", "column_count": len(header), "columns": header,
        "row_count": len(rows), "rows": rows,
        "source_identity_state_counts": dict(sorted(state_counts.items())),
        "specific_source_id_code_count": len(specific_codes),
        "specific_source_id_codes": sorted(specific_codes),
        "event_candidate_grouping": {
            "fields": list(_EVENT_FIELDS), "group_count": len(event_candidates),
            "groups": event_candidates,
            "interpretation": "CANDIDATE_GROUPING_ONLY_NOT_INDEPENDENT_UNITS",
        },
        "endpoint_linkage": {
            "fields": ["First_Image_Per_Triggering_Event", "Last_Image_Per_Triggering_Event"],
            "linkage_rule": "EXACT_FILENAME_OR_UNAMBIGUOUS_STEM_ONLY",
            "identity_propagation": "NONE",
            "missing_endpoints": missing_endpoints,
            "missing_endpoint_count": len(missing_endpoints),
        },
        "media_reference_index": {
            "media_file_count": len(indexed_media),
            "linked_media_file_count": linked_media_file_count,
            "unlinked_media_file_count": len(indexed_media) - linked_media_file_count,
            "matched_endpoint_reference_count": matched_endpoint_reference_count,
            "source_row_media_link_count": source_row_media_link_count,
            "media_with_multiple_referenced_specific_codes": media_with_multiple_referenced_specific_codes,
            "source_references_not_identity_targets": True,
            "media": indexed_media,
        },
    }


def _zagreb_workbook(path: Path, relative_path: str) -> dict:
    digest = sha256_file(path)
    if digest != ZAGREB_WORKBOOK_SHA256:
        raise ValueError(f"{ZAGREB_WORKBOOK} SHA-256 did not match the registered source digest")

    namespace = f"{{{_XLSX_NS}}}"
    with ZipFile(path) as workbook:
        workbook_xml = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
        sheet_names = [
            sheet.get("name")
            for sheet in workbook_xml.findall(f"{namespace}sheets/{namespace}sheet")
        ]
        if "objedinjeno" not in sheet_names:
            raise ValueError(f"{ZAGREB_WORKBOOK} is missing the registered objedinjeno worksheet")
        shared_strings_xml = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
        shared_strings = [
            "".join(text.text or "" for text in item.iter(f"{namespace}t"))
            for item in shared_strings_xml.findall(f"{namespace}si")
        ]
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))

    sheet_data = sheet.find(f"{namespace}sheetData")
    if sheet_data is None:
        raise ValueError(f"{ZAGREB_WORKBOOK} worksheet has no sheet data")
    rows = sheet_data.findall(f"{namespace}row")
    header_row = next((row for row in rows if row.get("r") == "1"), None)
    if header_row is None:
        raise ValueError(f"{ZAGREB_WORKBOOK} worksheet has no source header row")

    def cell_value(cell):
        if cell.find(f"{namespace}f") is not None:
            raise ValueError(f"{ZAGREB_WORKBOOK} contains an unsupported formula cell")
        value = cell.findtext(f"{namespace}v")
        cell_type = cell.get("t")
        if cell_type == "s":
            if value is None:
                raise ValueError(f"{ZAGREB_WORKBOOK} contains a shared-string cell without a value")
            return shared_strings[int(value)]
        if cell_type not in {None, "n"}:
            raise ValueError(f"{ZAGREB_WORKBOOK} contains an unsupported cell type: {cell_type!r}")
        return value

    row_cells = {}
    for row in rows:
        row_number = row.get("r")
        if row_number is None or not row_number.isdecimal():
            raise ValueError(f"{ZAGREB_WORKBOOK} contains a row without an XML row number")
        cells = {}
        for cell in row.findall(f"{namespace}c"):
            reference = cell.get("r")
            match = re.fullmatch(r"([A-Z])([0-9]+)", reference or "")
            if not match or int(match.group(2)) != int(row_number):
                raise ValueError(f"invalid Zagreb workbook cell reference: {reference!r}")
            if reference in cells:
                raise ValueError(f"{ZAGREB_WORKBOOK} contains duplicate cell {reference}")
            cells[reference] = cell_value(cell)
        row_cells[int(row_number)] = cells

    # The pinned author sample spans A:Z, including blank and unheaded columns.
    columns = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    header_map = {
        column: row_cells[1].get(f"{column}1") for column in columns
    }
    records = []
    for row in rows:
        row_number = int(row.get("r"))
        if row_number == 1:
            continue
        values = {
            f"{column}{row_number}": row_cells[row_number].get(f"{column}{row_number}")
            for column in columns
        }
        if not any(value not in (None, "") for value in values.values()):
            continue
        reference_identity = values.get(f"N{row_number}")
        algorithm_identity = values.get(f"O{row_number}")
        records.append({
            "source_record_id": f"crolynx_zagreb:objedinjeno:row:{row_number}",
            "source_row_number": row_number,
            "source_cells": values,
            "source_reference_identity_value": reference_identity if reference_identity not in (None, "") else None,
            "source_algorithm_identity_value": algorithm_identity if algorithm_identity not in (None, "") else None,
        })

    return {
        "admission": "ACCEPTED_AS_PROVIDER_REPORTED",
        "reference_basis": "PROVIDER_REPORTED",
        "record_collection": "objedinjeno.rows",
        "unit": "AUTHOR_ANALYSIS_REVIEW_ROW",
        "record_count": len(records),
        "source_reference_identity_value_count": sum(
            record["source_reference_identity_value"] is not None for record in records
        ),
        "source_algorithm_identity_value_count": sum(
            record["source_algorithm_identity_value"] is not None for record in records
        ),
        "source_field_names": [header_map[column] for column in columns],
        "original_header_map": header_map,
        "provenance": {
            "source_url": ZAGREB_WORKBOOK_URL,
            "path": relative_path,
            "sha256": digest,
            "worksheet": "objedinjeno",
        },
        "records": records,
    }


def inspect_external_source(source_id: str, root: Path) -> dict:
    """Inventory source bytes and metadata without assigning scientific or training roles."""
    if source_id not in _SOURCE_IDS:
        raise ValueError(f"unknown external source ID: {source_id!r}")
    resolved, paths = _source_tree(Path(root))
    if source_id != "eidc_chornobyl":
        files = _file_inventory(resolved, paths, image_dimensions=True) if paths else []
        workbook_paths = (
            [path for path in paths if path.name == ZAGREB_WORKBOOK]
            if source_id == "crolynx_zagreb" else []
        )
        if len(workbook_paths) > 1:
            raise ValueError(f"multiple files are named {ZAGREB_WORKBOOK} in the Zagreb source package")
        workbook_path = workbook_paths[0] if workbook_paths else None
        source_annotations = (
            _zagreb_workbook(workbook_path, workbook_path.relative_to(resolved).as_posix())
            if workbook_path is not None else None
        )
        image_present = any(path.suffix.lower() in _IMAGE_SUFFIXES for path in paths)
        return {
            "source_id": source_id,
            "status": (
                "SOURCE_REVIEW_RECORDS_AVAILABLE" if source_annotations else
                "RAW_FILES_PRESENT_SCHEMA_UNQUALIFIED" if files else "AWAITING_AUTHOR_FILES"
            ),
            "root": str(resolved), "files": files, "file_count": len(files),
            "source_annotations": source_annotations,
            "scientific_admission": "HOLD",
            "native_input_status": (
                "UNAVAILABLE_NO_SOURCE_PHOTOS" if source_annotations and not image_present else
                "NOT_ASSESSED_SCHEMA_UNQUALIFIED" if files else "UNAVAILABLE_AWAITING_AUTHOR_FILES"
            ),
            "pair_evidence_labels_status": (
                "UNAVAILABLE_NO_IMAGE_INSTANCE_LINKAGE" if source_annotations else
                "NOT_ASSESSED_SCHEMA_UNQUALIFIED" if files else "UNAVAILABLE_AWAITING_AUTHOR_FILES"
            ),
            "source_statuses": (
                "ACCEPTED_AS_PROVIDER_REPORTED" if source_annotations else
                "NOT_ASSESSED_SCHEMA_UNQUALIFIED" if files else "UNAVAILABLE_AWAITING_AUTHOR_FILES"
            ),
            "training_role": "UNASSIGNED",
        }

    receipt_path = Path(root) / _RECEIPT
    receipt = None
    integrity_failures = []
    if receipt_path.exists():
        receipt, _ = _load_prior_receipt(Path(root))
        for record in receipt["files"]:
            relative = _safe_relative(record.get("path", ""))
            file_path = _safe_target(Path(root), relative, create_parents=False)
            if not file_path.is_file():
                integrity_failures.append({"path": relative, "status": "MISSING"})
            elif sha256_file(file_path) != record.get("sha256"):
                integrity_failures.append({"path": relative, "status": "SHA256_MISMATCH"})

    data_paths = [path for path in paths if path.name != _RECEIPT and _INDEX_ROOT not in path.relative_to(resolved).parts]
    data_files = _file_inventory(resolved, data_paths, image_dimensions=True) if data_paths else []
    for item in data_files:
        suffix = PurePosixPath(item["path"]).suffix.lower()
        item["file_classification"] = (
            "RAW_MEDIA" if suffix in _MEDIA_SUFFIXES else
            "METADATA_CSV" if suffix == ".csv" else "UNCLASSIFIED_FILE_TYPE"
        )
    file_by_relative = {item["path"]: item for item in data_files}
    catalogue_path = resolved / EIDC_CATALOGUE
    catalogue = None
    catalogue_error = None
    if catalogue_path.is_file():
        actual_sha = sha256_file(catalogue_path)
        if actual_sha != EIDC_CATALOGUE_SHA256:
            catalogue_error = f"{EIDC_CATALOGUE} SHA-256 did not match the registered source digest"
            integrity_failures.append({"path": EIDC_CATALOGUE, "status": "EXPECTED_SHA256_MISMATCH"})
        else:
            media_paths = sorted(
                item["path"] for item in data_files
                if PurePosixPath(item["path"]).suffix.lower() in _MEDIA_SUFFIXES
            )
            catalogue = _eidc_catalogue(catalogue_path, media_paths)

    camera = file_by_relative.get(EIDC_CAMERA_DETAILS)
    catalogue_file = file_by_relative.get(EIDC_CATALOGUE)
    if not camera:
        camera_status = "NOT_PRESENT"
    elif catalogue_file and camera["sha256"] == catalogue_file["sha256"]:
        camera_status = "DUPLICATE_IMAGE_CATALOGUE_BYTES"
    else:
        camera_status = "PRESENT_SCHEMA_UNQUALIFIED"
    acquisition_status = receipt.get("status") if receipt else "RECEIPT_UNAVAILABLE"
    status = "INTEGRITY_CONFLICT" if integrity_failures else (
        "PARTIAL_ACQUISITION" if receipt and receipt.get("status") != "COMPLETED" else (
            "RAW_METADATA_PRESENT" if catalogue else "AWAITING_PUBLIC_ACQUISITION"
        )
    )
    return {
        "source_id": source_id, "status": status, "root": str(resolved),
        "acquisition_status": acquisition_status,
        "acquisition_failure": receipt.get("failure") if receipt else None,
        "acquisition_receipt": {"path": str(receipt_path.resolve()), "sha256": sha256_file(receipt_path)} if receipt else None,
        "acquisition_file_count": len(receipt.get("files", [])) if receipt else 0,
        "acquisition_advertised_file_bytes": receipt.get("advertised_file_bytes") if receipt else None,
        "files": data_files, "file_count": len(data_files),
        "catalogue": catalogue, "catalogue_error": catalogue_error,
        "source_annotations": {
            "admission": "ACCEPTED_AS_PROVIDER_REPORTED",
            "reference_basis": "PROVIDER_REPORTED",
            "record_collection": "catalogue.rows",
            "unit": "PROVIDER_EVENT_INDIVIDUAL_RECORDS_AND_NO_LYNX_MONITORING_ROWS",
            "record_count": catalogue["row_count"],
            "source_field_names": catalogue["columns"],
            "source_identity_state_counts": catalogue["source_identity_state_counts"],
            "provenance": {
                "source_url": urljoin(EIDC_BASE, EIDC_CATALOGUE),
                "path": EIDC_CATALOGUE,
                "sha256": EIDC_CATALOGUE_SHA256,
            },
        } if catalogue else None,
        "camera_details_table_status": camera_status,
        "integrity_failures": integrity_failures,
        "scientific_admission": "HOLD",
        "native_input_status": "UNAVAILABLE_NO_PROVIDER_MASKS",
        "pair_evidence_labels_status": "UNAVAILABLE",
        "source_statuses": "ACCEPTED_AS_PROVIDER_REPORTED" if catalogue else "UNAVAILABLE",
        "training_role": "UNASSIGNED",
        "media_caveat": "Measuring poles may be present; media was not screened for their presence.",
    }


def _path_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def run_external_intake(
    config_path: Path,
    output_path: Path,
    *,
    fetch: bool = False,
    source_id: str | None = None,
) -> dict:
    """Generate the configured external-source inventory; optionally acquire public EIDC files."""
    config_path = Path(config_path).resolve(strict=True)
    project_root = config_path.parent.parent.resolve()
    config = load_config(config_path)
    sources = config.get("external_sources")
    if not isinstance(sources, dict):
        raise ValueError("resources config must define external_sources as a mapping")
    if any(source not in _SOURCE_IDS for source in sources):
        raise ValueError("resources config contains an unrecognized external source ID")
    selected = [source_id] if source_id else sorted(sources)
    if source_id is not None and source_id not in _SOURCE_IDS:
        raise ValueError(f"unknown external source ID: {source_id!r}")
    if any(item not in sources for item in selected):
        raise ValueError(f"external source is not configured: {source_id!r}")
    if fetch and "eidc_chornobyl" not in selected:
        raise ValueError("--fetch-eidc requires eidc_chornobyl in the selected sources")

    roots = {}
    for identifier, spec in sources.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("root"), str):
            raise ValueError(f"external source {identifier} must declare a root path")
        path = Path(spec["root"])
        roots[identifier] = path if path.is_absolute() else project_root / path

    output_path = Path(output_path)
    output_path = output_path if output_path.is_absolute() else project_root / output_path
    if output_path.is_symlink():
        raise ValueError(f"external intake output is a symlink: {output_path}")
    resolved_output = output_path.resolve(strict=False)
    resolved_roots = [root.resolve(strict=False) for root in roots.values()]
    if (resolved_output == config_path
            or any(_path_within(resolved_output, root) for root in resolved_roots)):
        raise ValueError("external intake output cannot overwrite the config or be inside an input source")

    if fetch:
        fetch_eidc(roots["eidc_chornobyl"])

    reports = {}
    for identifier in selected:
        reports[identifier] = {
            "spec": sources[identifier],
            "inventory": inspect_external_source(identifier, roots[identifier]),
        }
    implementation_root = Path(__file__).resolve().parents[3]
    entry_script = implementation_root / "scripts" / "import_resources.py"
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=implementation_root,
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    report = {
        "schema_version": "pferi.external_intake.1",
        "pipeline_version": "pferi.external_intake.1",
        "generated_utc": _utc_now(), "git_commit": commit,
        "project_root": str(project_root),
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "implementation": {
            "module": {"path": "src/pferi/data/external.py", "sha256": sha256_file(Path(__file__))},
            "entry_script": {"path": "scripts/import_resources.py", "sha256": sha256_file(entry_script)},
        },
        "admission": {
            "scientific": "HOLD", "training_role": "UNASSIGNED", "training_admission": "NOT_GRANTED",
        },
        "sources": reports,
    }
    _atomic_write_json(report, resolved_output)
    return report
