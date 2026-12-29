# ADR 0092: Seek local PyTorch streams and reuse verified prepared chunks

Status: accepted

## Context

Local PyTorch previously discarded every micro-batch up to the restored step.
The cost grew with the length of the run. A new run with a different learning
rate also prepared the same token stream again because the cache key includes
all parameters and the immutable Run BOM.

## Decision

Extend [ADR 0078](0078-cache-versioned-prepared-sequence-chunks.md) to local
PyTorch training with a configured cache and a valid Run BOM. Keep the
execution data plane local. The coordinator packs the stream as one rank on
one node and signals `prepared_stream` in the worker's begin frame. Go starts
the stream at `checkpoint step × global batch size`. Python restores the
checkpoint and trains on the first delivered micro-batch without skipping a
second prefix. The checkpoint format, training math and worker revisions stay
unchanged. Ordinary record streams still position themselves in Python.

Keep the existing exact run key and schema-3 manifest. A second, versioned
payload key normalizes only the Run BOM digest and base learning rate in that
key. It also pins ordered input metadata and tokenization mode. Local shard
filenames can differ. Node rank selects a separate entry under each key.

After publishing a new compact cache, atomically write a schema-1
`openwaldo-prepared-payload` reference to
`by-payload/<payload SHA-256>/node-<rank>.json`. It records the payload
SHA-256, source Run BOM SHA-256, learning rate and source manifest SHA-256.
On an exact miss, reconstruct the source run key using the requesting run's
preparation inputs and the reference's source BOM digest and learning rate.
Validate the source manifest and its binding, enforce the target byte limit,
hard-link chunks into a private directory and verify every linked chunk
against its size and SHA-256. Publish a separate manifest bound to the target
run by atomic directory rename. Neither Run BOM changes.

A nonblocking file lock serializes construction, derivation and cleanup for
each payload and node. Contending trainers can use the ordinary on-the-fly
stream. The first build runs concurrently with training, including after an
interruption that left no complete cache.

## Consequences

- Same-run resume skips indexed prefix chunks. Workers receive data from a
  suffix chunk only after its digest has been verified.
- First use by another run reads the entire payload for verification. Later
  retries use that run's own binding independently of the source reference.
- Existing caches without a reference remain usable by their original run.
  Only newly indexed schema-3 payloads participate in cross-run reuse.
- Missing entries, unsupported hard links and insufficient cache budgets
  retain deterministic preparation. Integrity mismatches fail closed.
  MLX and rank-zero broadcast retain record input.
