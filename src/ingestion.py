"""Deterministic, offline ingestion of an explicitly selected knowledge directory."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import stat

# Deliberately restrict formats and per-file memory exposure; no aggregate size cap.
SUPPORTED_EXTENSIONS = frozenset({'.txt', '.md'})
MAX_FILE_BYTES = 2 * 1024 * 1024


# Immutable document snapshot: original decoded source plus identity/provenance.
# Downstream chunk offsets refer to Unicode characters in this exact text.
@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    source_path: str  # POSIX-style path relative to the knowledge root
    text: str  # exact strict UTF-8 decoding; no newline conversion or stripping
    content_hash: str  # SHA-256 of original bytes
    size_bytes: int
    duplicate_of: str | None = None  # canonical document ID, if byte-identical


# Structured per-entry failure so the caller can decide whether to proceed.
@dataclass(frozen=True, slots=True)
class IngestionIssue:
    source_path: str
    reason: str


# Return valid documents and issues together; the RAG engine rejects any issues.
@dataclass(frozen=True, slots=True)
class IngestionResult:
    documents: tuple[Document, ...]
    issues: tuple[IngestionIssue, ...]
    ignored_unsupported: int


# Detect symlinks and Windows reparse points from lstat metadata, without
# assuming Windows-specific attributes exist on every platform.
def _is_link(info) -> bool:
    # Windows junctions and other reparse points are deliberately excluded.
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


# Ingestion pipeline: validate root -> discover regular files -> sort paths ->
# bounded binary read -> strict UTF-8 validation -> hash/mark duplicates -> result.
# No retrieval, embedding, or inference is performed here.
def load_documents(root: str | Path, *, max_file_bytes: int = MAX_FILE_BYTES) -> IngestionResult:
    """Read regular .md/.txt files recursively, retaining exact text and provenance.

    Root errors are fatal; individual invalid files/subdirectories are reported.
    Use a trusted, explicitly selected directory; this is not an OS sandbox.
    """
    # 1. Validate the configuration and selected knowledge root. Root failures are fatal.
    if type(max_file_bytes) is not int or max_file_bytes <= 0:
        raise ValueError('max_file_bytes must be a positive integer')
    # Check the root entry before resolving it, rather than silently following a link.
    root = Path(root).absolute()
    info = root.lstat()
    if _is_link(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError('Knowledge root must be a non-linked directory')
    root = root.resolve(strict=True)
    # 2. Discover candidate paths and record errors without reading document bodies.
    issues: list[IngestionIssue] = []
    candidates: list[Path] = []
    ignored = 0
    # Explicit depth-first discovery; collect paths before reading document contents.
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            # Filesystem enumeration order is not guaranteed; make traversal predictable.
            entries = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError:
            # An unreadable root is fatal; a failed subdirectory is reported and skipped.
            if directory == root:
                raise
            issues.append(IngestionIssue(directory.relative_to(root).as_posix(), 'unreadable_directory'))
            continue
        for path in entries:
            # Root-relative POSIX paths preserve identity across checkout locations and OSes.
            rel = path.relative_to(root).as_posix()
            try:
                info = path.lstat()
            except OSError:
                issues.append(IngestionIssue(rel, 'unreadable_entry'))
                continue
            # Check links before directories to avoid traversing linked subtrees.
            if _is_link(info):
                issues.append(IngestionIssue(rel, 'linked_entry'))
            elif stat.S_ISDIR(info.st_mode):
                pending.append(path)
            # Directory traversal is independent of suffix; only supported files are read.
            elif path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                ignored += 1
            elif not stat.S_ISREG(info.st_mode):
                issues.append(IngestionIssue(rel, 'not_regular_file'))
            else:
                candidates.append(path)
    # 3. Read files in global path order. Map content digest to first document ID.
    documents: list[Document] = []
    canonical_by_hash: dict[str, str] = {}
    # Global path order makes document ordering and canonical duplicate selection stable.
    for path in sorted(candidates, key=lambda p: p.relative_to(root).as_posix()):
        rel = path.relative_to(root).as_posix()
        try:
            # Recheck candidates just before reading; this is not a TOCTOU-proof sandbox.
            info = path.lstat()
            if _is_link(info) or not stat.S_ISREG(info.st_mode) or not path.resolve().is_relative_to(root):
                issues.append(IngestionIssue(rel, 'unsafe_entry'))
                continue
            # Metadata size check avoids opening obviously oversized files.
            if info.st_size > max_file_bytes:
                issues.append(IngestionIssue(rel, 'file_too_large'))
                continue
            # Binary mode preserves original bytes. Read one extra byte to detect
            # files that grew beyond the limit after the metadata check.
            with path.open('rb') as stream:
                raw = stream.read(max_file_bytes + 1)
        except OSError:
            issues.append(IngestionIssue(rel, 'unreadable_file'))
            continue
        # Check actual bytes as well: file size may change after lstat.
        if len(raw) > max_file_bytes:
            issues.append(IngestionIssue(rel, 'file_too_large'))
            continue
        # 4. Decode without newline translation or normalization. Strict UTF-8
        # preserves a byte-for-byte round trip for accepted documents.
        try:
            # Reject invalid encoding instead of changing text and source offsets.
            text = raw.decode('utf-8', errors='strict')
        except UnicodeDecodeError:
            issues.append(IngestionIssue(rel, 'invalid_utf8'))
            continue
        # Basic text sanity check: reject NUL-containing content, not a full binary detector.
        if '\x00' in text:
            issues.append(IngestionIssue(rel, 'nul_character'))
            continue
        # Strip only for the emptiness check; preserve BOM, whitespace and line endings.
        if not text.lstrip('\ufeff').strip():
            issues.append(IngestionIssue(rel, 'empty_document'))
            continue
        # 5. Identify the exact file version and stable logical source separately.
        # Renaming changes the path ID; editing bytes changes the content digest.
        # Separate content version (raw bytes) from logical identity (relative path).
        digest = hashlib.sha256(raw).hexdigest()
        document_id = hashlib.sha256(rel.encode('utf-8')).hexdigest()
        # 6. Average O(1) hash lookup after hashing the file bytes. setdefault
        # does not overwrite the canonical ID when a duplicate is encountered.
        # Keep the first sorted path as canonical, but retain every source's provenance.
        duplicate_of = canonical_by_hash.get(digest)
        canonical_by_hash.setdefault(digest, document_id)
        # Retain duplicates as separate documents; only mark their shared content.
        documents.append(Document(document_id, rel, text, digest, len(raw), duplicate_of))
    # 7. Freeze the accumulated results into tuples and sort issues for reproducibility.
    return IngestionResult(tuple(documents), tuple(sorted(issues, key=lambda i: (i.source_path, i.reason))), ignored)
