# Glossary

account {#account}
:   An [account](../concepts/problem.md#the-six-parts-of-a-problem) tracks one resource, such as money or the number of choices left.

algorithm {#algorithm}
:   The [algorithm](../concepts/training.md#from-episodes-to-a-policy) is the method RLlib uses to update the policy from sampled episodes. PPO is the default, and `algorithm: impala` selects IMPALA.

anchors {#anchors}
:   Each criterion has a [low and a high anchor](../concepts/several-outcomes.md#criteria-and-anchors). They set the scale for comparing gains across criteria.

best policy {#best-policy}
:   The [best policy](../concepts/run-folder.md#scoring-effort-and-the-best-policy) produced the highest-scoring preferred plan among those checked during training. The earliest iteration wins a tie.

block patch {#block-patch}
:   A [block patch](../guides/block-patches.md#choose-the-block-size) consists of habitat cells connected by sides or corners within one square of a fixed grid. Habitat across the square's edge belongs to another patch.

budget {#budget}
:   A [budget](../concepts/problem.md#the-six-parts-of-a-problem) sets a spending limit on each named account.

candidate {#candidate}
:   A [candidate](../guides/case-folder.md#check-the-candidates) is a polygon in the case's candidates file, with its own identifier.

capacity {#capacity}
:   [Capacity](../concepts/connectivity.md#what-n-pc-and-ec-measure) is the weight a cell or patch contributes to connectivity. By default, a habitat cell contributes its area.

case folder {#case-folder}
:   A [case folder](../guides/case-folder.md#name-and-align-the-files) holds the habitat raster, resistance raster and candidate polygons for one restoration problem.

cell {#cell}
:   A [cell](../guides/case-folder.md#name-and-align-the-files) is one square at the same row and column in every landscape layer.

checkpoint {#checkpoint}
:   A [checkpoint](../concepts/run-folder.md#what-a-case-run-keeps) is a saved policy or training state. Judging loads a policy checkpoint. A continuation loads the training state.

choice {#choice}
:   A [choice](../concepts/problem.md#from-choices-to-a-score) pairs an intervention with the identifier of the unit where it acts.

complete plan {#complete-plan}
:   The problem allows no further choice in a [complete plan](api/problem.md#augurl.problem.Problem.is_complete), even if some budget remains.

cost unit {#cost-unit}
:   A [cost unit](../concepts/connectivity.md#patches-and-travel-cost) measures travel across the grid in steps weighted by resistance. The cost is independent of cell size in metres.

criterion {#criterion}
:   A [criterion](../concepts/several-outcomes.md#criteria-and-anchors) names an objective on which to compare plans. Larger values are better.

cutoff {#cutoff}
:   The [cutoff](../concepts/connectivity.md#the-cutoff) is the minimum dispersal probability the Python scorer retains. Setting it to zero keeps all pairs.

dispersal distance {#dispersal-distance}
:   The [dispersal distance](../concepts/connectivity.md#patches-and-travel-cost) is the travel cost at which movement between patches has the probability you specify.

draw {#draw}
:   A [draw](../guides/train.md#judge-a-saved-policy) is one plan sampled from the policy's choice probabilities.

EC {#ec}
:   [Equivalent connectivity](../concepts/connectivity.md#what-n-pc-and-ec-measure) is the square root of N. With habitat area as capacity, it is the area of a single patch that would give the same connectivity.

empty plan {#empty-plan}
:   The [empty plan](../get-started/first-plan.md#measure-connectivity-before-restoration) contains no choices and supplies the starting score.

environment {#environment}
:   The [environment](../concepts/training.md#one-plan-per-episode) accepts the policy's choice and returns a new observation, a reward and whether the episode has ended.

episode {#episode}
:   An [episode](../concepts/training.md#one-plan-per-episode) is one attempt to build a plan, starting empty and adding one choice at each step.

feature group {#feature-group}
:   A [feature group](../concepts/training.md#one-plan-per-episode) is a set of related measurements the policy can see for each candidate, such as its shape or the habitat around it.

first gains {#first-gains}
:   A [first gain](run-folder.md#first-gains) measures the change in objective from restoring one available candidate alone. Case training records the change as a fraction of the empty plan's objective, or in objective units if the empty plan scores zero.

front {#front}
:   An outcome belongs to the [front](../concepts/several-outcomes.md#the-front-and-what-a-search-reaches) if, among the outcomes compared, every improvement on one criterion costs something on another. The front is also called the Pareto front.

gain {#gain}
:   A [gain](../get-started/first-plan.md#read-the-result) is the change in objective from a starting plan. Across criteria, gains measure progress from low to high anchors, with zero at the low end and one at the high end.

Graphab {#graphab}
:   [Graphab](../guides/graphab.md) is a separate Java program that scores habitat connectivity. Judging can score the same plans with Graphab and the training scorer.

habitat {#habitat}
:   [Habitat](../guides/case-folder.md#name-and-align-the-files) consists of the cells marked as suitable for the species in the habitat layer.

intervention {#intervention}
:   An [intervention](../concepts/problem.md#the-six-parts-of-a-problem) specifies what a choice does to a unit, where it is eligible and which accounts it charges.

iteration {#iteration}
:   In a [training iteration](../concepts/training.md#from-episodes-to-a-policy), the algorithm collects steps from episodes. The target for the run is `iterations` finished iterations across all launches, with a target of `train_batch_size` sampled steps per iteration. With IMPALA the step target is a minimum and an iteration can include several learner updates or none.

judging {#judging}
:   In [judging](../concepts/training.md#judging-a-policy), a saved policy builds its preferred plan by taking its highest-rated choices. It also draws plans using its choice probabilities. Their scores show how the policy's plans compare with plans chosen at random on the same case.

landscape {#landscape}
:   The [landscape](../concepts/problem.md#the-six-parts-of-a-problem) is a grid of square cells and the layers describing them before any choices.

launch {#launch}
:   A [launch](../concepts/run-folder.md#launches-and-continuation) is one start of the training program. Continuing a training starts another launch in the same run folder.

layer {#layer}
:   A [layer](../concepts/problem.md#the-six-parts-of-a-problem) is a named raster with one value per landscape cell, such as resistance.

N {#n}
:   [N](../concepts/connectivity.md#what-n-pc-and-ec-measure) sums a contribution from each ordered pair of patches, including each patch paired with itself. Each contribution multiplies the two capacities by the dispersal probability between them.

objective {#objective}
:   The [objective](../concepts/problem.md#the-six-parts-of-a-problem) combines signals and account balances into the number a solver seeks to increase.

observation {#observation}
:   An [observation](../concepts/training.md#one-plan-per-episode) is the information the environment gives the policy for its next choice. It includes which choices are available.

outcome {#outcome}
:   A plan's [outcome](../concepts/several-outcomes.md#criteria-and-anchors) gives its values on all the criteria, in the order you named them.

patch {#patch}
:   A [patch](../concepts/connectivity.md#patches-and-travel-cost) is the piece of habitat that counts as one node when a scorer measures connectivity.

PC {#pc}
:   The [probability of connectivity](../concepts/connectivity.md#what-n-pc-and-ec-measure) measures how well habitat connects across the landscape. Its value is N divided by the squared area of the whole grid.

pixel patch {#pixel-patch}
:   A [pixel patch](../concepts/connectivity.md#patches-and-travel-cost) consists of one habitat cell, even when another habitat cell touches it.

plan {#plan}
:   A [plan](../concepts/problem.md#from-choices-to-a-score) is a set of choices. Two sequences that make the same choices give the same plan.

policy {#policy}
:   A [policy](../concepts/training.md#one-plan-per-episode) uses the observation to assign probabilities to the available choices.

preference {#preference}
:   A [preference](../concepts/several-outcomes.md#three-ways-to-express-a-preference) gives each outcome a number, with higher values for outcomes you prefer.

preferred plan {#preferred-plan}
:   The policy builds its [preferred plan](../guides/train.md#judge-a-saved-policy) by taking its highest-rated available choice at every step.

problem family {#problem-family}
:   A [problem family](../concepts/problem.md#what-a-problem-family-supplies) defines the layers, interventions, scoring rules and observations for a kind of planning problem, such as restoration for connectivity.

protect {#protect}
:   To [protect a unit](../guides/designation.md#set-the-targets-and-budget) is to mark it as protected. The designation scorer counts the amounts of each feature on protected units.

recipe {#recipe}
:   A [recipe](../concepts/connectivity.md#recipes-and-scorers) specifies how to score connectivity, including what counts as a patch, how patches connect and how travel cost affects dispersal.

reference value {#reference-value}
:   A [reference value](../concepts/training.md#rewards-and-their-scale) gives a signal a point of comparison. For PC it assumes perfect connection across existing and restorable habitat.

resistance {#resistance}
:   [Resistance](../concepts/connectivity.md#patches-and-travel-cost) measures how costly movement through a cell is.

restore {#restore}
:   To [restore a candidate](../guides/case-folder.md#check-the-candidates) in a case is to turn cells it covers by at least half into habitat and set their resistance to one.

reward {#reward}
:   With a positive reward scale, divide the change in objective by that scale to get the [reward](../concepts/training.md#rewards-and-their-scale). The environment can return a reward at each choice or give the whole plan's reward at the last choice.

reward scale {#reward-scale}
:   The [reward scale](../concepts/training.md#rewards-and-their-scale) is a fixed, nonnegative number for a problem. A static connectivity scale can be zero when there is no existing or restorable habitat. At zero scale, an unchanged objective earns zero reward and any change raises an error.

run folder {#run-folder}
:   A [run folder](../concepts/run-folder.md#what-a-case-run-keeps) holds the settings, iteration records, checkpoints and judging results for one training run.

sampling worker {#sampling-worker}
:   A [sampling worker](../concepts/training.md#from-episodes-to-a-policy) collects steps by running episodes. The setting `num_env_runners` counts remote workers. With zero, the main process samples.

score {#score}
:   A [score](../concepts/problem.md#from-choices-to-a-score) records a plan, the resulting state, the signals measured there and the value of the objective.

scorer {#scorer}
:   A [scorer](../guides/scorer.md#write-and-check-a-scorer-class) measures the state and returns named signals. In the settings the scorer is the `producer`, and in the code it is an evaluator. The Python scorer that comes with the package measures connectivity and has the short name `reference` in the settings.

seed {#seed}
:   A [seed](../concepts/training.md#from-episodes-to-a-policy) is the integer that sets the starting point for a sequence of random choices.

settings file {#settings-file}
:   A [settings file](settings.md) specifies the case, run folder and training parameters in YAML.

shortfall {#shortfall}
:   A [shortfall](../guides/designation.md#set-the-targets-and-budget) is the share of a positive target that a plan leaves unmet. Once the protected amount reaches the target, the shortfall is zero.

signal {#signal}
:   A [signal](../guides/scorer.md#write-and-check-a-scorer-class) is a named number a scorer returns, such as the amount of protected habitat. The code calls it an indicator.

solver {#solver}
:   A [solver](../guides/solvers.md#choose-a-solver) searches for a feasible plan using the problem's scoring rules.

state {#state}
:   The [state](../concepts/problem.md#from-choices-to-a-score) describes the landscape after applying a plan, along with the account balances and the units under protection.

target {#target}
:   In a designation problem, a [target](../guides/designation.md#set-the-targets-and-budget) is the amount of a particular feature you aim to protect.

unit {#unit}
:   A [unit](../concepts/problem.md#the-six-parts-of-a-problem) is a site for an intervention, either a cell or a polygon with a footprint on the grid. Conservation planners call these sites planning units.
