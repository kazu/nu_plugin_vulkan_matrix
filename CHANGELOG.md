# Changelog

Generated from the commit log by [git-cliff](https://git-cliff.org). Do not edit it by hand: the
next release overwrites it. What belongs in a release note belongs in a commit message.

The crate's tags (`v*`) mark releases.

## [0.2.0] - 2026-12-13

### Changed

- refactor: extract matrix validation and file transfer helpers
- nu_plugin_vulkan_matrix: support inference and file-backed pipelines
- refactor: share tensor, file transfer and inference operations
- validation: share the Q8 projection row size calculation
- examples: validate KV history at the transformer boundary
- file_io: protect published NPY files across interrupted writes
- file_io: recover interrupted NPY cursor updates
- refactor: separate NPY restart and resume paths

### Fixed

- matrix: fix Q8 intermediate overflow and bound Nu list depth

## [0.1.3] - 2026-11-12

### Changed

- Update to Nushell 0.117.0
- release: v0.1.3

### Fixed

- fix: avoid unintended Vulkan debug flags
- fix: specify float type for Rust 1.97

## [0.1.2] - 2026-10-19

### Changed

- update READMME
- release: v0.1.2

## [0.1.1] - 2026-10-17

### Changed

- release: v0.1.1

## [0.1.0] - 2026-10-17

### Changed

- Initial public release
- release: publish crates in order and create GitHub releases
- release: bundle the backend and manage versions with release tags
- release: v0.1.0
- release: require an explicit version and remove the publish shortcut
- release: identify crates.io API requests with the application user agent
- release: follow the seekzstdsep release flow
- release: v0.1.0

### CI

- ci: share build caches and add publishing preflight targets

