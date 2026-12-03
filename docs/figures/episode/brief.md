# Figure: One Episode

## Where It Stands

`concepts/training.md`, section "One Plan per Episode", after its first paragraph.

## Purpose

Show what the policy sees, what it does and what it gets back, step by step.

## The One Message

An episode builds one plan: at each step the policy rates the available choices, one is taken, and the change in the objective comes back as the reward.

## What It Shows

A loop drawn as a short strip of two steps, since the lessons use a budget of two.

For each step: on the left the observation, a small stack of layers with a mask that greys out choices that are not available; in the middle the policy, which gives a rating to each available choice, drawn as small bars; on the right the choice taken and the reward, the change in the objective.

After the second step the budget is spent and the episode ends with a complete plan. A thin arrow from the end back to the start says that the next episode begins from the empty plan.

## Data

None. This is a diagram.

## Labels

- `Observation`
- `Mask`
- `Policy`
- `Ratings`
- `Choice`
- `Reward`
- `Step 1`
- `Step 2`
- `Plan complete`
- `next episode`

## What a Reviewer Looks For

- In step 2 the choice taken in step 1 is masked.
- The reward is tied to the change in the objective, not to the objective itself.
- Two steps are enough; a third is not drawn.

## Caption

One episode with a budget of two choices.

## Alternative Text

Diagram of one training episode in two steps. At each step the policy receives an observation with a mask of available choices, rates the choices, one choice is taken, and a reward that follows the change in the objective comes back. After two steps the plan is complete and the next episode starts.
