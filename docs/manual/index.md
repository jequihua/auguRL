# Home

auguRL is a framework for spatial planning problems with a focus on
conservation planning. You can work with three kinds of problem. The package
includes restoration for habitat connectivity and designation of sites to
protect. You can also define a problem of your own.

At the centre of auguRL is a policy that learns to choose sites within a
budget through deep reinforcement learning. Solvers choose sites without
training and give you plans to compare with the policy's. The example below
uses a solver to make a first plan by choosing two sites to restore for
habitat connectivity.

Training runs on [Ray RLlib](https://docs.ray.io/en/releases-2.60.0/rllib/index.html),
an open-source library for reinforcement learning at scale. With sampling
workers, auguRL uses it to play many episodes at once on the processors of
one machine. RLlib's [PPO](concepts/training.md#from-episodes-to-a-policy)
trains the policy unless you choose IMPALA.

<figure markdown="span">
  ![Diagram in three stages. A planning problem, made of sites, interventions, a budget and an objective, goes to one of two routes, a solver or a policy trained from scored plans. Either route gives a plan, and each plan gets a score.](figures/problem-to-plan.svg){ width="720" }
  <figcaption>From a planning problem to a scored plan, by a solver or by a trained policy.</figcaption>
</figure>

## Choose Two Sites to Restore

The made-up case has four candidate polygons. The greedy solver chooses the
polygon with the largest immediate gain in connectivity. With that polygon
restored, it scores the remaining candidates to choose the second. The
percentage compares connectivity after both choices with connectivity before
restoration.

```python
--8<-- "examples/home.py"
```

```text
--8<-- "examples/home.out"
```

## Find Your Starting Point

- [Get Started](get-started/index.md) for installation, your first plan and your first training.
- [Concepts](concepts/index.md) to compare the [kinds of problems](concepts/kinds.md) and understand how a scorer measures a plan.
- [How-To Guides](guides/index.md) for a task such as preparing your own case folder.
- [Reference](reference/index.md) to look up a command, setting or Python name, or find a term in the [glossary](reference/glossary.md).
