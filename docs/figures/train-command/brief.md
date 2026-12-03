# Figure: What the Train Command Does

## Where It Stands

`get-started/first-training.md`, section "Train for One Iteration", before the list of files.

## Purpose

Take the mystery out of one command that does three things and writes a folder.

## The One Message

The command prepares the case, trains in iterations of many short episodes, and judges the saved policy.

## What It Shows

A time line from left to right with three blocks.

1. Prepare: the case is loaded and each candidate is scored once.
2. Train: a block that holds a small repeated shape for iterations; inside one iteration several short episodes, each a row of two choices with a reward after each. After each iteration a small disk says that the policy is saved.
3. Judge: the saved policy builds plans, drawn as three short rows of different kinds, and a table comes out.

Under the time line a thin strip names what lands in the run folder at each stage.

## Data

None. This is a diagram.

## Labels

- `Prepare`
- `Train`
- `Judge`
- `iteration`
- `episode`
- `policy saved`
- `first gains`
- `iteration records`
- `table of plans`

## What a Reviewer Looks For

- The three blocks read in order without the caption.
- Episodes sit inside an iteration and iterations inside training; the nesting is plain.
- The strip under the time line does not compete with the blocks.

## Caption

What one run of the train command does, and what it writes.

## Alternative Text

Time line of the train command in three blocks. Prepare loads the case and scores each candidate once. Train runs iterations, each made of short episodes, and saves the policy after each iteration. Judge lets the saved policy build plans and prints a table.
