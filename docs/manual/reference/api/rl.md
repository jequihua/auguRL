# augurl.rl

[Train a policy](../../concepts/training.md) to choose sites and judge the plans it produces. To check how
closely the training scorer agrees with Graphab, compare their rankings of
random plans.

::: augurl.rl.case_settings.CaseTrainingSettings

::: augurl.rl.case_table.FeatureTable

::: augurl.rl.case_training.train_case

::: augurl.rl.case_training.train_from_yaml

::: augurl.rl.case_judging.judge_case

::: augurl.rl.case_agreement.agree_case

::: augurl.rl.run_training.train_run

::: augurl.rl.selftest.run_self_test

::: augurl.rl.env.AugurlEnv

Check the names in `columns` before you pass a `UnitFeatures` instance
as the `feature_function` for the environment and training. Start each
name with an ASCII letter and use only ASCII letters, digits and
underscores. Names must differ even when you ignore case. Avoid preset
names and the reserved names `unit_id`, `id`, `candidate_`, `action_mask`
and `unit_valid_mask`. Convert durations to numbers in a stated unit
before returning them.

::: augurl.rl.named.UnitFeatures

::: augurl.rl.named.Columns

::: augurl.rl.named.PlanView

::: augurl.rl.train.build_training_config

::: augurl.rl.train.training_session

::: augurl.rl.models.RasterContextModule

::: augurl.rl.models.UnitScorerModule
