# Dataset agent

The `cattle-dataset` Codex skill is installed at
`/home/gabriel/.codex/skills/cattle-dataset/SKILL.md`.
It packages this project's collection, annotation, training and evaluation workflow.

## Use in Codex

Open the project and invoke the skill:

```text
Use $cattle-dataset to expand the drone cattle dataset. Find new independent
drone videos, record sources and licenses, extract varied frames, check duplicates,
and generate draft cow annotations on the remote RTX 3060. Prepare images for review.
```

If the skill is not listed in the current conversation, start a new conversation
or explicitly ask Codex to read the installed `SKILL.md` at the path above.

After correcting annotations in your annotation editor, save the corrected YOLO
labels in `reviewed_labels/GROUP/`. Set `reviewed: true` and `reviewed_by` for each
actually reviewed record in `manifesto.json`. Check empty labels carefully: a model
that missed cows must not create false negative training examples.

Then request the next stage:

```text
Use $cattle-dataset to validate my reviewed annotations, prepare a versioned dataset
with independent flights kept in separate splits, and train one candidate on the
RTX 3060. Compare it against the existing baseline on the same evaluation data,
reporting recall, per-frame counting MAE, inference FPS and full-pipeline FPS.
```

The workflow reports missing review or insufficient evaluation data before it
claims training readiness or model improvement. It preserves the baseline model.

## Existing package

`dados/dataset/revisao_drone_v1/` contains 56 original-resolution frames from two
videos, draft labels, previews and contact sheets. These annotations need review.
Two independent source videos are insufficient for independent three-way splits.

Audit duplicate candidates:

```bash
.venv/bin/python /home/gabriel/.codex/skills/cattle-dataset/scripts/audit_review.py \
  dados/dataset/revisao_drone_v1 \
  --output dados/dataset/revisao_drone_v1/audit.json
```

Check training readiness after actual correction/review:

```bash
.venv/bin/python /home/gabriel/.codex/skills/cattle-dataset/scripts/audit_review.py \
  dados/dataset/revisao_drone_v1 --require-reviewed
```

The audit checks recorded review evidence and YOLO label validity; it cannot
establish annotation accuracy by inspecting metadata. Perceptual similarity flags
are candidates for visual review and do not automatically remove source images.
