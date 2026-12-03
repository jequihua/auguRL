# Kinds of Problems

You can match a planning question to one of three kinds of problem by
asking what you want to change on the landscape and how you will judge a plan.

<figure markdown="span">
  ![Three columns compare the kinds of problem. Restoration for connectivity chooses polygons on a raster and measures connectivity; it works from the command line and from Python. Designation chooses sites from a table and measures unmet targets. A problem of your own chooses what you define. The last two are used from Python, with solvers and training.](../figures/kinds-of-problems.svg){ width="720" }
  <figcaption>The three kinds of problem and how each is used today.</figcaption>
</figure>

## Restoration for Habitat Connectivity

A restoration plan selects candidate polygons on a raster to add habitat.
The scorers measure [how well the resulting habitat patches connect](connectivity.md).
By default, the objective is to maximise the probability of connectivity.
You can solve restoration problems and train policies for them in Python.
Only connectivity cases have [command-line training and judging](../guides/train.md).

## Designation

A table gives the amount of each feature, such as meadow or marsh, at
each site. A plan chooses which sites to protect within the budget.
The protected amounts count towards a target for each feature. The
objective is to minimise the weighted mean of the fractions of those
targets left unmet. In Python you can [solve a designation
problem](../guides/designation.md) or train a policy for it.

## A Problem of Your Own

You define the sites, the interventions, what the scorer measures and
which result the objective favours. In the [three-tile problem](../guides/own-problem.md),
the budget lets you clear up to two tiles. The scorer adds the signed
weights of the uncleared tiles, and the objective is to maximise that sum.
You can solve a problem of your own and train a policy for it in Python.

## What the Three Share

Each kind is a [`Problem`][augurl.problem.Problem] with a landscape,
units, interventions, a budget, a scorer and an objective. The scorer
measures the result of a plan, and the objective gives it a value.
A [solver](../guides/solvers.md) uses the problem's choices and scores.
A [policy learns to choose](training.md) from rewards based on the same objective.
