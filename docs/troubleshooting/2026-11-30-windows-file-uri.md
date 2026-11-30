# 2026-11-30 — `file://` model URIs fail on Windows

**Where**: PR #40 (model store), CI job `test (windows-latest)`; Linux passed.

## Symptom
`resolve_model_uri(path.as_uri())` raised `ConfigError: model file not found: \C:\Users\...\m.onnx` on Windows.

## Root cause
The resolver turned a `file:` URI into a path by stripping the `file://` prefix. On Windows,
`Path.as_uri()` produces `file:///C:/Users/...`; stripping the prefix leaves `/C:/Users/...`, which is not a valid
path (a leading separator before the drive letter). The ONNX Runtime backend had the same prefix-stripping code
before it was moved into the model store.

## Fix
`file_uri_to_path()` parses the URI with `urllib.parse.urlparse` and converts it with
`urllib.request.url2pathname`, which handles drive letters and percent-encoding on every OS. Remote `file://host/`
URIs are rejected explicitly instead of being misread.

## Prevention
- Tests build file URIs with `Path.as_uri()` instead of string concatenation, so the Windows CI job exercises the
  real Windows form.
- Engineering rule ER-4 (Windows compatibility) covers URIs as well as paths: never hand-parse paths or URIs.
