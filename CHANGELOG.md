# Changelog

All notable changes to Camleon are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-04

Metadata and documentation release (no plugin code changes).

### Added
- Project logo (`assets/logo-light.svg`, `assets/logo-dark.svg`) and `logoPath` in `ida-plugin.json`.
- Official documentation website at [camleon.apla.ce.it](https://camleon.apla.ce.it/) (English & Korean).
- Before/after comparison images (`assets/example-compose-light.png`, `assets/example-compose-dark.png`) in `README.md` and `README.ko.md`.
- `CHANGELOG.md`.

### Changed
- Updated `README.md` and `README.ko.md` to link to the documentation site, add `hcli` installation instructions, and remove sections duplicated in the docs.

## [0.1.0] - 2026-11-30

### Added
- Initial public release of Camleon for OCaml 5.0–5.5 (`ocamlopt`, x86-64, classic and flambda) on IDA Pro 9.0+ with Hex-Rays.
- Compilation unit identification, static data typing, OCaml prototype recovery, frametable annotation, and code repair (`Identify All Units`).
- Toggleable Hex-Rays decompiler views with Readable and Plain presets, plus the Camleon dock panel.
- Program explorer tools (units, user functions, unit init view, function folders, closure call xrefs) and pseudocode interactions (hover hints, double-click navigation, context menu actions).

[0.1.1]: https://github.com/Aplace0927/Camleon/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Aplace0927/Camleon/releases/tag/v0.1.0
