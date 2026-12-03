# Figure: The Run Folder over Two Launches

## Where It Stands

`concepts/run-folder.md`, section "Launches and Continuation", after its first paragraph.

## Purpose

Show what a continuation finds and what it does not.

## The One Message

Only finished iterations are kept; a continuation starts from the last one that was recorded.

## What It Shows

Two bands with a shared time axis.

Upper band, the time line: launch 1 runs iterations 1, 2 and 3; it is stopped in the middle of iteration 3, which is drawn broken and marked as lost. Launch 2 starts from iteration 2, repeats iteration 3 and goes on to 4.

Lower band, the folder as a short list that grows under the time line: settings and first gains at the start; after each finished iteration a record in `iterations/`, a saved policy in `checkpoints/` and a saved state in `s/`; the summary, which always points at the last finished iteration.

## Data

None. This is a diagram.

## Labels

- `Launch 1`
- `Launch 2`
- `1`
- `2`
- `3`
- `4`
- `iteration`
- `lost`
- `continues from here`
- `settings.json`
- `first_gains.json`
- `iterations/`
- `checkpoints/`
- `s/`
- `summary.json`

## What a Reviewer Looks For

- The lost iteration is plainly not kept, and launch 2 plainly starts after the last kept one.
- File names are in a monospaced face and spelled as the package writes them.
- The folder band stays aligned with the time line.

## Caption

Two launches of one run and what the folder keeps.

## Alternative Text

Time line of two launches above the contents of the run folder. Launch 1 finishes iterations 1 and 2 and is stopped during iteration 3, which is lost. Launch 2 continues from iteration 2, repeats iteration 3 and adds iteration 4. The folder keeps a record, a policy and a state for each finished iteration.
