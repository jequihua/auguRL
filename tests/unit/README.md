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
The test `test_every_step_counts_and_best_policy_after_continuation` trains one
iteration, continues for a second, and judges the preferred plan of the best
checkpoint. The test `test_end_only_counts_without_best_policy` trains one
iteration to count episode-end scores.
The test `test_external_producer_in_second_process` starts a fresh Python
interpreter in a temporary working folder and builds a case with the named
test producer.
The test `test_case_agreement_import_avoids_learning_libraries` imports the
agreement module in a fresh interpreter to check its dependencies.
Test one behaviour per test. Use a table of cases when setup and assertions
have the same shape.
