# Scientific data reading

File packaging is not a scientific verdict. Measurement, journal, review and
source-extraction paths accept material without a suffix whitelist or a fixed
file-size admission threshold. Context pages and short journal excerpts remain
delivery controls; omitted content stays available through verified references.

## Measurements and original data

```python
lab.compare([experiment_id], {
    "温度 (eV)": ["measurements.DAT", '["温度 (eV)"][1]'],
    "literal key": ["large-output.data", '["a.b"]'],
})
page = lab.read_data(experiment_id, "samples.npz", "temperature", max_bytes=16384)
# Continue with offset=page["next_offset"] until it is None.
```

Selectors support Unicode keys, dotted keys, quoted literal keys, nonnegative
array indices, JSON Pointer (`/a~1b/~0key`), and the root (`$` or an empty string).
Selectors never evaluate expressions. Names, metric counts, scalar-only values,
and the former 256 KiB JSON limit no longer determine evidence eligibility.
Large selections return `value_reference`; this is not a recorded null.

Readers detect JSON, JSONL, delimited tables, NPY, NPZ, HDF5, SQLite, PDF and
common images by their content. Plain text remains readable. Explicit `format`
supports text, JSON, JSONL, CSV, TSV, whitespace tables, YAML and raw arrays.
`encoding` can override UTF-8/BOM, UTF-16/BOM or GB18030 decoding. Detection and
encoding are reported so the researcher can resolve ambiguity. JSON text is
parsed in memory; row-wise array serialization and delivery paging avoid making
an additional complete Python list merely to display a large array.
Decoded pages stop after collecting the requested excerpt. `total_bytes` remains
`null` until the selected representation's end is reached; use `next_offset`
for continuation. Reading the first page no longer serializes the entire array.

```python
lab.read_data(experiment_id, "state.bin", "$", format="raw",
              dtype="<f8", shape=[40, 40, 10])
lab.read_data(experiment_id, "archive.zip", "temperature",
              member="results/data.json")
```

GZIP is decoded automatically. ZIP members are selected explicitly; an archive
index alone is not a reading of its contents. Raw arrays require a declared dtype
and, where needed, shape. Readers do not guess a physical layout from a filename
or load pickle/object pointers. Extra readers may require their optional runtime
dependencies; missing dependencies or unknown encodings are reader requests,
not findings that the physical hypothesis is false.

HDF5 external links, virtual sources and raw external storage are part of the
selected value's provenance. Experiment reads verify the actual dependencies
against retained input/output hashes, including nested links. An unavailable or
changed dependency affects that selection; independent datasets remain readable.
A frozen review object cannot resolve mutable external files as if they were
covered by the container's hash. Inspect separately retained dependency files
or provide a self-contained snapshot for that selection.

`null` remains `null`. Nonfinite values are represented explicitly, for example
`{"nonfinite":"nan"}`, and do not prevent reading a finite neighboring field.
Duplicate JSON/YAML/table keys retain all occurrences. Selecting an ambiguous
key requests disambiguation; reading its parent exposes `duplicate_key_values`.
No last-key-wins rule silently changes an observation. Negative or otherwise
physically questionable numbers remain observations for model assessment.

## On-demand review

Every local output can be supplied by an immutable SHA256 reference, including
binary outputs and large files. A compact UTF-8 result document is not required.
Unavailable worker files are identified for retrieval. Remote source identity
and local artifact hashes are still checked.

Ordinary reviewers use `read_review_asset(sha256, json_path=..., ...)` with the
same optional format, encoding, dtype, shape and ZIP-member arguments. PDF text
and arrays can be decoded without enabling mandatory full reading. To inspect a
PDF figure or scanned page, request `format="pdf_image", page=0`; original images
and rendered pages are delivered to the model as image messages. Text extraction
does not assert visual coverage or OCR completeness.

The built-in researcher has `read_research_data` with the same data arguments;
terminal/native clients use `lab.read_data`. Byte offsets in decoded selections
refer to their serialized view, not the compressed/binary source file.
Unselected UTF-8 review source pages retain original byte offsets.

Opt-in full-reading mode retains its actual-delivery and interpretation checks.
It also recognizes numerical arrays by content and decodes non-UTF-8 sources.
An unknown or unread binary object is never falsely marked as fully read.

## Source interpretation and scientific decisions

Source extraction retains source identity, a supporting passage when provided,
actual source context, a literal-match diagnostic, and
`semantic_status="unreviewed_model_extraction"`. A paraphrase can enter analysis;
an exact quote with a wrong number is still unreviewed. Reviewers must assess
numerical correspondence, units, conditions and scientific meaning against the
source. Frozen literature abstracts likewise remain available for semantic
assessment; quotation matching is not a novelty or correctness verdict.

Execution repairs retain their actual parent and search identities. A model
assesses equivalence of the scientific question, mechanism, observable and
necessary controls, allowing paraphrases and translated terminology. Changed
physical scope still requires the ordinary scientific revision process.

OED calibration accepts sample vectors, shared receipts and documented external
noise. Independence, transport of calibration conditions and Gaussian adequacy
remain explicit scientific assumptions. Undetermined variance requests a
predictive model instead of inventing uncertainty or blocking general research.
Probability normalization, numerical integrability, actual receipt identities,
execution status and independent scientific adjudication remain meaningful
checks. Control-protocol JSON remains separate from permissive scientific-data
reading.
