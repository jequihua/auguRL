# Figure: The Front

## Where It Stands

`concepts/several-outcomes.md`, section "The Front and What a Search Reaches", after its first paragraph.

## Purpose

Show what a front is, on a problem small enough to list every plan.

## The One Message

Most plans are beaten on both aims by some other plan; the few that are not form the front, and choosing among them is a matter of preference.

## What It Shows

A scatter of every feasible plan of the example in the plane of the two aims, the first on the horizontal axis and the second on the vertical, both growing towards the upper right. Plans that are beaten are small and muted. The plans of the front are larger, joined by a stepped line. Front points that no weights can pick are drawn with a second mark. The two anchors of each aim are shown as fine lines at the low and the high value.

## Data

From the names that the example `two_aims.py` gives: `criteria`, `build_problem`, `list_front` and `find_anchors`.

- `aims`: the two names.
- `plans`: for each feasible plan the two outcomes, rounded to one decimal place.
- `front`: the outcomes of the front, each with `supported` true or false.
- `low`, `high`: the anchors.

## Labels

- `Every feasible plan`
- `The front`
- `on the front, yet picked by no weights`
- `best for one aim alone`

## What a Reviewer Looks For

- No point lies above and to the right of a front point.
- The number of front points and of unsupported ones equals the example's output.
- Both axes are labelled with the names of the aims and start where the low anchors are.
- Beaten plans stay visible but do not crowd the front.

## Caption

Every feasible plan of the twelve sites of the guide, and the front.

## Alternative Text

Scatter chart of every feasible plan of a small problem by two aims. Most points lie below and to the left of a stepped line that joins the plans of the front. Two points of the front are marked as ones that no weights would pick.
