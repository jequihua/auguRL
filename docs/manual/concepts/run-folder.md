# The Run Folder

The run folder tells you how far training got and which policy each
finished iteration produced. You can [judge an earlier policy](../guides/train.md#judge-a-saved-policy)
even after training has moved on.

## What a Case Run Keeps

The folder made in [A First Training](../get-started/first-training.md)
keeps the settings alongside the results they produced. The [run-folder
reference](../reference/run-folder.md) lists the files and their fields.

The settings and software versions tell you how the run began. Each
finished iteration adds a record of the work it did and saves both a
policy for judging and a training state for continuation. The summary
shows how far the run got. Judging records the plans, their scores and
the polygons of the preferred plan.

For a [problem family of your own](../guides/own-problem.md), [`train_run`][augurl.rl.run_training.train_run]
writes the same settings, iteration records, policies, continuation state
and summary. Case runs also keep the results from judging. A new case run
scores candidates on their own and saves their gains for reuse only when
`feature_groups` includes `first_gain`. If there are at least two candidates
available and at least two sampling workers, the trainer divides the scoring among
extra processes, up to the number of sampling workers. They keep their files in `first-gains-work`
inside the run folder. The trainer removes this folder when scoring ends.
If you press `Ctrl+C` while the extra processes score, the trainer stops them
and removes the folder before it exits. This can take a few seconds on Windows,
and pressing `Ctrl+C` again during cleanup has no effect. If a kill or another
signal ends the trainer, as when a scheduler ends a job, a later launch removes
the folder and, outside a scheduler, the extra processes finish scoring.

## Launches and Continuation

A launch is one start of the training program. The setting `iterations`
counts finished iterations across launches. The setting `hours` limits the time allowed for one launch. Before starting another iteration, the trainer estimates
whether there is time to finish it, using the longest iteration recorded so
far and a margin. If a training step runs past `hours`, the trainer stops it at the
deadline; the iteration is lost, and the launch ends as finished. Saving
the policy and scoring the preferred plan are not stopped and can still
run over time.

<figure markdown="span">
  ![Time line of two launches above the contents of the run folder. Launch 1 finishes iterations 1 and 2 and is stopped during iteration 3, which is lost. Launch 2 continues from iteration 2, repeats iteration 3 and adds iteration 4. The folder keeps a record, a policy and a state for each finished iteration.](../figures/run-folder.svg){ width="720" }
  <figcaption>Two launches of one run and what the folder keeps.</figcaption>
</figure>

The trainer saves the policy, state and iteration record before it advances
the summary. If the first launch stops while preparing the case, before
it saves `first_gains.json`, a continuation with the same settings prepares
the case again and trains from the beginning. Once the file is saved, a
continuation starts from the last iteration recorded in the summary, or from
the beginning if none finished. Any iteration still in
progress at the stop must be done again. A lock allows only one trainer
to write the folder at a time.

A continuation may change the [launch settings](../reference/settings.md#the-launch), such as the total iteration
target or the number of sampling workers. The only other settings you can
change are `graphab_jar` and `java`. Each launch seeds sampling anew, so a continued training
can produce a different policy from an uninterrupted one.

## Scoring Effort and the Best Policy

Use `scores_total` in the [run summary](../reference/run-folder.md#score-requests-on-continuation)
to compare how often training asked for a score. A request counts even
when the scorer reuses a saved reading or updates an earlier score.
You cannot infer the number of new evaluations or the elapsed time from
the total. The number of sampled steps can differ too. With `end_only`,
an episode can take several steps and request just one score for the
complete plan.

The total covers preparation and the requests recorded for finished
iterations, including checks of the preferred plan. It excludes lost
iterations and separate judging.

Suppose two extra processes score four candidates for their first gains.
The main process and both extra processes each request the empty plan,
bringing the total to seven. If the launch stops just after saving
`first_gains.json`, the summary can still show zero. A retry recovers
the seven requests. Its own empty-plan request brings the total to
eight, even with no sampling workers. A second retry brings it to nine
if both retries save their counts and stop before training.

If the first launch stops before saving the file, the retry prepares the
case again. The trainer cannot count the lost work or other attempts
that left no record. In an older run without a feature table, a retry
after this file was saved may have omitted the original empty-plan
requests. If that low total is already in the summary, a continuation
cannot correct it.

The preferred plan takes the policy's highest-rated available choice at
each step. With [periodic scoring](../guides/train.md#judge-a-saved-policy),
the trainer scores it at the chosen interval. In the summary, `best`
identifies the earliest checked policy that achieved the highest objective.
