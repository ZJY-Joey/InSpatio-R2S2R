## What and why

<!-- One concern per pull request: a task, a module change, a contract change, or a layout change. -->

## Area

<!-- List the affected directories and manually request review from the owners in section 9.1 of the directory conventions. -->

## Checklist

- [ ] Files sit where the directory conventions say (sections 4 and 5) and respect each directory README
- [ ] Imports follow the five layers; heavy dependencies are imported lazily
- [ ] Station code imports neither torch, `r2s2r.policies` nor `r2s2r.serve`
- [ ] Files meet the size limits in section 7. The limits are 25 MiB for the report, 27 MiB for the PiPER robot and 9 MiB per pinned tabletop texture.
- [ ] No `.pkl` files were added. Recorded datasets, trained weights and reference assets stay outside Git. New external artifacts are registered in `manifests/`.
- [ ] New third-party code, weights, data or assets are registered in `third_party.yaml`
- [ ] Tests carry an environment marker (`fast`, `mujoco`, `isaac`, `gpu`, `real`)
- [ ] Success rates state successes, attempts and test conditions
- [ ] Layout changes are applied everywhere listed in section 10 of the directory conventions
- [ ] Nothing internal or personal is committed
- [ ] Every CI job passes, and no check was weakened (no skipped or re-marked tests, no new ignores, no gate changes mixed in)

## How it was verified

<!-- Commands you ran and what they printed. Write "not run" for anything you did not run. -->
