# Figure: From a Problem to a Plan

## Where It Stands

`index.md`, directly before the heading "Choose Two Sites to Restore". It is the first picture a visitor sees.

## Purpose

Give a newcomer the whole of auguRL at one glance, before any term is explained.

## The One Message

You describe a planning problem once; a solver or a trained policy then chooses the sites, and every plan is measured the same way.

## What It Shows

A diagram that reads from left to right in three stages.

1. The problem: a small landscape grid with a few marked sites, and beside it the four things a planner sets: sites, interventions, budget, objective.
2. Two ways to choose, drawn as two parallel routes of equal weight: a solver, and a policy trained by reinforcement learning. The policy's route has a small loop that says it learns from many scored plans first.
3. The plan: the same grid with the chosen sites marked, and under it a score.

One arrow, from the plan back to both routes, shows that the scorer and the objective measure every plan. Nothing about connectivity appears: the grid is neutral.

## Data

None. This is a diagram.

## Labels

- `Your problem`
- `Sites`
- `Interventions`
- `Budget`
- `Objective`
- `Solver`
- `Trained policy`
- `learns from scored plans`
- `Plan`
- `Score`

## What a Reviewer Looks For

- The two routes have the same visual weight; neither looks like the main one.
- The eye lands on the problem first and ends on the plan.
- Every label is one of the list, spelled as there, and no other text stands in the figure.
- It reads at 720 pixels wide without zooming.

## Caption

From a planning problem to a scored plan, by a solver or by a trained policy.

## Alternative Text

Diagram in three stages. A planning problem, made of sites, interventions, a budget and an objective, goes to one of two routes, a solver or a policy trained from scored plans. Either route gives a plan, and each plan gets a score.
