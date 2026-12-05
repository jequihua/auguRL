# Documentation Tests

Run the documentation tests from the package folder with
`python -m pytest tests/docs -q -p no:cacheprovider`. Each test locates the
package from its own file. Tests write only in pytest's temporary folder.

| Test | Child process |
| --- | --- |
| `test_strict_build`, `test_built_resources_are_local`, `test_glossary_terms`, `test_glossary_anchor`, `test_public_api_entry`, `test_built_site_lives_under_its_address` | Share one strict Zensical build per module. The fixture copies the site inputs into a temporary folder before it builds. |
| `test_example_output` | Runs each example from an empty temporary folder and compares its output with the accompanying `.out` file. |
| `test_example_output[train_tiles.py]`, `test_example_output[train_designation.py]` | The tile example starts the training library twice, training for two iterations and continuing to a third. The designation example starts it once for two iterations. Each example has 240 seconds. The other examples have 60 seconds each. |
| `test_examples_ruff` | Runs Ruff from the package folder to check the examples' code and formatting with the cache disabled. |
| `test_figures.py` | Checks each drawing against its brief and page, including the colours and type sizes specified in the style guide. Reproduces the data supplied by the package and runs Ruff on the drawing code. |
| `first_training` in `conftest.py` | Runs the four Python commands from A First Training in a temporary folder. The initial training and its continuation start the training library twice in total. The command, summary and plan-file tests share this session fixture with `test_run_keys_match_training_records` and `test_run_names_match_training_folder` in `test_reference.py`. |
