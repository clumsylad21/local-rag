# Document ingestion — Phase B

The loader accepts an explicit knowledge-base root, discovers regular `.txt` and `.md`
files recursively (case-insensitive extensions), and sorts relative POSIX paths before
reading. It uses only the Python standard library. It never calls the LLM or network.
Use `data/atlas_kb/` for the benchmark, not the repository or `data/` root.

## Representation and provenance

Each immutable Document contains a path-based SHA-256 ID, root-relative POSIX path,
original decoded text, raw-byte SHA-256, byte size and optional `duplicate_of` ID.
The ID remains stable across content edits and machine paths, but changes on rename;
IDs are scoped to a knowledge root. For Atlas evaluation, prepend `data/atlas_kb/`
to the source path to match repository-relative gold annotations. Text is strict
UTF-8, with BOM, CRLF, whitespace and Markdown syntax preserved. Offsets refer to
Python Unicode characters, not bytes. Chunking must retain original source intervals.
No normalization or Markdown rendering happens here.

Identical byte content is marked against the lexicographically first source path,
not deleted: this preserves provenance and later permits evidence deduplication.
Near-duplicate detection is intentionally deferred. Both copies remain in the result.

## Failure policy

Missing, unreadable or non-directory roots are fatal. Invalid individual entries are
reported with relative paths and stable reason codes; valid files remain usable.
Unsupported extensions are counted and ignored. Empty or whitespace-only documents,
invalid UTF-8, NUL-containing text and files over 2 MiB (configurable) are rejected.
Symbolic links and Windows reparse points are not followed; regular files are checked
again before opening. This is not a security sandbox or a defense against concurrent
malicious path replacement, hard links, or a user selecting the wrong root. The
application must restrict its configured root and surface issues. There is no aggregate
memory limit or persistent index yet. Documents are untrusted text, not instructions.

## Verification

From repository root: `python -m scripts.inspect_ingestion --verify-atlas`
checks the frozen inventory, source hashes, byte and word counts, and exact text
round-trip. `python -m scripts.inspect_ingestion --root PATH` inspects another directory.
The CLI returns nonzero on issues or zero loaded documents. It reports one wall-clock
measurement, not a controlled benchmark. `python -m unittest discover -s tests -v`
checks deterministic loading, exact Unicode, duplicate provenance and failure paths.
Symlink tests may skip if the operating system prohibits link creation.
