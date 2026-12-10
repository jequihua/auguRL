# Package unit tests

Import only augurl, its declared dependencies, the Python standard library
and pytest. Read and write test inputs, outputs and caches only inside
pytest's temporary folder (`tmp_path`). Each test must run without the case
data, Graphab or files from the external studies.

Keep each test under one second. Any exception must be named in this README.
The slow test `test_self_test_without_graphab` trains one short PPO iteration
on the generated case, restores it for a second iteration, and judges the last
checkpoint.
The test `test_block_patch_training` trains two short PPO iterations on a
generated case with block patches and judges the last checkpoint.
The test `test_impala_saves_learner_policy_across_continuation` trains two
IMPALA iterations, continues for a third and judges the last checkpoint. It
compares each saved policy with the learner's weights for that iteration.
The test `test_every_step_counts_and_best_policy_after_continuation` trains one
iteration, continues for a second, and judges the preferred plan of the best
checkpoint. The test `test_end_only_counts_without_best_policy` trains one
iteration to count episode-end scores.
The test `test_external_producer_in_second_process` starts a fresh Python
interpreter in a temporary working folder and builds a case with the named
test producer.
The test `test_case_agreement_import_avoids_learning_libraries` imports the
agreement module in a fresh interpreter to check its dependencies.
The test `test_successive_restorations_match_full_scores` compares 600
restoration steps with fresh scores. The test
`test_cost_windows_match_full_differences_and_tight_windows_can_fail` checks
2,000 small landscapes against two full scores and tries a smaller window on
each landscape.
The tests `test_first_gains_from_processes_match_serial_gains`,
`test_failed_first_gain_process_ends_its_busy_sibling`,
`test_first_gain_processes_set_only_their_own_thread_limits` and
`test_first_gain_summary_counts_each_process_empty_plan_once` start scoring
processes on a generated case. When run on its own,
`test_only_the_caller_scores_singletons_for_features` also loads the training
library to copy the environment configuration.
The tests `test_first_gain_process_finds_modules_where_the_caller_finds_them`,
`test_first_gain_processes_start_outside_the_main_thread` and
`test_first_gain_processes_use_a_work_folder_that_is_still_there` start scoring
processes without a case.
The tests `test_start_limit_ends_the_launch`,
`test_iteration_limit_ends_the_launch`, `test_deadline_stops_a_stage`,
`test_no_limit_outside_the_main_thread`,
`test_cleanup_that_hangs_ends_the_process`,
`test_a_sigint_from_outside_goes_to_the_handler_before`,
`test_an_interrupt_on_its_way_lands_before_the_record`,
`test_an_iteration_error_before_the_limit_keeps_its_message`,
`test_an_iteration_error_survives_a_slow_scorer_close`,
`test_a_start_error_before_the_limit_keeps_its_message`,
`test_the_exit_timer_does_not_cut_the_copy_of_the_logs` and
`test_the_last_resort_stays_after_the_limit_until_ray_has_shut_down` of
`test_run_limits.py` each take one to three seconds, because they wait
past time limits of about one second.
Test one behaviour per test. Use a table of cases when setup and assertions
have the same shape.
