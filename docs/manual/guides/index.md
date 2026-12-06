# How-To Guides

The first six guides work with connectivity cases, mostly at the command
line. The guides on solvers, designation, scorers, problems of your own and
planning for several aims use Python. You can also export a plan to your GIS.

- [Prepare a Case Folder](case-folder.md) checks that the rasters and candidate polygons fit together.
- [Train, Continue and Judge](train.md) takes a case from its settings file to a saved policy and scored plans.
- [Score with Graphab](graphab.md) sets up the comparison and checks whether two scorers rank plans alike.
- [Use Block Patches](block-patches.md) shows how patch size and minimum area affect the score.
- [Restore within a Money Budget](money-budget.md) prices candidates from a cost raster and keeps plans within a budget in money.
- [Run on a Cluster Node](cluster.md) fits a training run into a Slurm job.
- [Solve Without Learning](solvers.md) compares search methods and shows how to resume a greedy search.
- [Designation: Choose Sites to Protect](designation.md) finds a protection plan, bounds how much further you could reduce its shortfall and trains a policy to choose sites.
- [Write a Scorer](scorer.md) measures a plan with a Python class or an external program.
- [Define a Problem of Your Own](own-problem.md) builds a three-tile problem and trains a policy for it.
- [Plan for Several Aims](several-aims.md) compares plans when the choice depends on how you value each outcome.
- [Write a Plan as a Shapefile](plan-file.md) exports selected polygons for use in a GIS.
- [Troubleshooting](troubleshooting.md) matches a message or failed command to a recovery step.
