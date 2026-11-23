# The shape of a problem

20 November 2026. For someone who wants to know what auguRL plans with,
before defining a problem of their own. The next page,
`DEFINING_A_PROBLEM.md`, builds one from nothing.

## The parts

A problem is one object, `augurl.problem.Problem`. Every solver and the
training receive the same object. It holds:

| Part | What it is | Where it comes from |
| --- | --- | --- |
| Landscape | A grid of square cells with named layers, each a raster of numbers on that grid. | `augurl.core.Landscape` |
| Units | What can be chosen: single cells, or polygons with the cells each covers. | `augurl.core.Units` |
| Interventions | What can be done to a unit, by name. Each says where it is allowed, what it changes and what it costs. | `augurl.core.SetLayers`, `augurl.core.Protect`, or a class of yours |
| Budget | Named accounts with limits. "Two choices" is the account `selections` with limit 2; money is another account. | `augurl.core.Budget` |
| Producer | Software that measures a landscape and returns named numbers, the signals. One or several. | See `CHOOSING_A_PRODUCER.md` |
| Objective | Turns the signals and the account balances of a plan into one number. More is better. | `augurl.objective.Objective`, or a class of yours |

The package knows no layer by name. Habitat and resistance are layers of
the connectivity family, declared there, not in the core.

## From a plan to a score

A plan is a set of choices, each a pair of an intervention's name and a
unit. Choices are only added, and the order does not matter.

1. **Render.** The plan is applied to a copy of the landscape. The result
   is a state: the layers after the plan, the balances left, and which
   units are protected.
2. **Measure.** Each producer measures the state and returns its signals.
   The package checks every result: finite numbers, units given, and the
   rules that the owner of a signal stated for it.
3. **Combine.** The objective turns signals and balances into one number.
4. **Reward.** In training, the reward of a choice is the change of the
   objective, divided by one fixed number per problem, the scale.

`problem.score(plan)` does steps 1 to 3 and returns the state, the
signals and the objective.

## A problem family

A family is everything that belongs to one kind of problem:

- the layers and the rules they must meet;
- the interventions that change them;
- one or more producers and the names of their signals;
- the checks on those signals and, where there is one, a reference value;
- an objective;
- for training, what the policy sees.

The package brings two families, as examples to follow:

| Family | Folder | Layers | Signals | Objective |
| --- | --- | --- | --- | --- |
| Connectivity | `augurl.families.connectivity` | `habitat`, `resistance` | PC, EC, N | Weighted sum, PC unless told otherwise |
| Designation | `augurl.families.designation` | none | `habitat:<feature>`, the amount of each feature protected | Shortfall against targets |

A family of yours lives in your own code. The package is not edited for
it.

## The scale of a reward

The scale keeps rewards of similar size on problems of different size.
There are two:

- `initial_objective`: the objective of the empty plan. It needs no more
  than the problem itself, and it must be above zero.
- `static`: a reference value of a signal, stated by its family. For PC it
  is the value if every cell that is habitat or could be restored were
  perfectly connected.

A reference is a yardstick. It is computed from what the interventions
state about themselves and is not checked against what they do. A signal
without a reference has no static scale, and a training that asks for one
is refused with a message that names `initial_objective`.

## What the solvers and the training need

- **Greedy, local search, enumeration** need only `problem.score`. They
  work on any family.
- **The integer programme** belongs to the designation family.
- **Training** needs an observation. For a grid, the family names the
  layers to show and how each is turned into numbers that are not
  negative; the package adds a layer of the cells that can still be
  chosen. For polygons, the family gives a function that describes each
  unit by a row of numbers.
