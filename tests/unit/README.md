# Package unit tests

Import only augurl, its declared dependencies, the Python standard library
and pytest. Read and write test inputs, outputs and caches only inside
pytest's temporary folder (`tmp_path`). Each test must run without the case
data, Graphab or files from the external studies.

Keep each test under one second. Any exception must be named in this README.
The slow test `test_self_test_without_graphab` trains one short PPO iteration
on the generated case, restores it for a second iteration, and judges the last
checkpoint.
The test `test_external_producer_in_second_process` starts a fresh Python
interpreter in a temporary working folder and builds a case with the named
test producer.
Test one behaviour per test. Use a table of cases when setup and assertions
have the same shape.
