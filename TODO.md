# Project improvement plan

This file tracks the improvements identified during the project review. Update
the status and evidence here as each item is implemented and checked.

## Pending

- [ ] **Benchmark real counting accuracy.** Use manually reviewed drone flights
  to report mean absolute count error, signed bias, peak-count error, and
  detection precision/recall/mAP. Compare candidates on identical held-out
  footage. Do not claim model improvement without measured results.
- [ ] **Reset tracking state between videos.** Keep tracker state within each
  video while ensuring batch processing a video second gives the same result as
  processing it alone. Add a regression test and verify on two real videos.
- [ ] **Validate dataset splits before export.** Reject insufficient source
  groups and zero-positive datasets with actionable errors. Stage output so a
  failed preparation can be safely retried. Preserve group-level splits and
  provenance in the manifest.
- [ ] **Add batch reports aligned with cow counts.** The saved photo annotations
  now draw only cow boxes and the focused counter tests pass. Add a machine-
  readable per-file report with model, confidence threshold, count, and count
  type. Video annotation output still needs review.
- [ ] **Verify packaged installation.** Include the default tracker config in
  the distribution and add CI smoke coverage for installed commands invoked
  outside the source checkout.

## Progress log

- 2026-12-06: Added pre-export validation for group count, positive labels, and
  image size. Two focused tests pass and confirm failure occurs before output
  directory creation.
- 2026-12-06: Photo output now draws only cow detections. Five counter tests
  pass, including a check that only cow boxes are drawn.
