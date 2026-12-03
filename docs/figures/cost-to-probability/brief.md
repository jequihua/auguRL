# Figure: From Travel Cost to Probability

## Where It Stands

`concepts/connectivity.md`, at the end of the section "Patches and Travel Cost", directly before the heading "What N, PC and EC Measure".

## Purpose

Make the two ideas of the section visible: the cost of a path, and how that cost becomes a probability.

## The One Message

The dearer the cheapest path between two patches, the less likely the movement, and it falls fast.

## What It Shows

Two panels.

Left: a row of four cells, habitat at both ends, with the resistance written in each cell. The three steps between neighbours carry their costs, and the sum stands under the row.

Right: the curve of the dispersal probability against the travel cost for the same dispersal distance and probability. Two points are marked: the dispersal distance itself, where the curve passes through the chosen probability, and the cost of the path of the left panel, with its probability.

## Data

The row of the example `connectivity_by_hand.py`: resistances 1, 3, 3, 1, a dispersal distance of 3 and a probability of 0.5.

- `resistance`: the four values.
- `step_costs`: the three costs between neighbours.
- `path_cost`: their sum.
- `distance`, `probability`: the two settings.
- `path_probability`: rounded to three decimal places.
- `curve`: pairs of cost and probability from cost 0 to 12 in steps of 0.5, the probability rounded to four decimal places.

## Labels

- `Travel cost`
- `Dispersal probability`
- `Habitat`
- `Resistance`
- `cost of the path`
- `dispersal distance`

## What a Reviewer Looks For

- The step costs are the means of the neighbouring resistances and add up to the path cost.
- The curve passes through probability 0.5 at cost 3 and through the marked path point.
- Both axes start at zero and are labelled.

## Caption

The cost of the cheapest path sets the dispersal probability.

## Alternative Text

Two panels. On the left a row of four cells with habitat at both ends and resistances 1, 3, 3 and 1; the path between the ends costs 7. On the right a falling curve of dispersal probability against travel cost, which passes through 0.5 at the dispersal distance 3 and gives about 0.2 at cost 7.
