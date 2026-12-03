# Figure Style

Draw each figure on its own rounded, light surface. Use a 720-unit-wide
`viewBox`. Work in units of four for spacing, with a 20-unit outside margin
and at least 8 units between neighbouring labels. Grids preserve the aspect
ratio of the landscape. On a map, the top row of the raster is at the top.

## Palette and Marks

| Role | Colour | Mark or use |
| --- | --- | --- |
| Surface | `#faf8f2` | Rounded panel behind the drawing and solid badge behind a label on a cell. |
| Neutral ink | `#172c32` | Main labels, outlines and arrowheads. |
| Muted ink | `#455d61` | Supporting labels, including the ends of a scale. |
| Rule | `#8e9c96` | Fine dividing lines and ties between parts. |
| Habitat | `#31775f` | A dark outline and two light diagonal strokes inside a cell. |
| Low resistance | `#f2e9d4` | Light end of the ordered scale, labelled `low`. |
| High resistance | `#9b7962` | Dark end of the ordered scale, labelled `high`. Interpolate between the ends in sRGB. |
| Candidate | `#a4421e` | An outlined site, with its identifier on a round badge where the map gives identifiers. |
| Chosen site | `#087477` | A filled diamond, repeated beside its label in the key. |
| Protected site | `#416d36` | A square with a check mark. |
| Solver | `#345c86` | A square marker or a box labelled with the solver's name. |
| Policy | `#804c79` | A round marker or a box labelled with the policy's name. |

The tests allow only the colours in this table and the shades between the
two ends of the resistance scale. Style text stays plain. A `style` attribute holds declarations
and a `style` element holds rules of a selector and braces, with property
names in small letters out of the list that the tests keep and values of
letters, digits, spaces and `# . , % -`; the tests refuse any other style
text.

Place all text on the surface colour. The contrast ratios against that ground
are 13.71 to 1 for neutral ink and 6.61 to 1 for muted ink. Repeat a mark in
the key when its meaning depends on its shape. Pair a ramp with labels at its
two ends.

## Type and Geometry

Use `system-ui, sans-serif` for labels. The plotting library may append its
own fallback. Numbers and file names may use `ui-monospace, monospace`.
Use 16 units for ordinary labels, 14 for small labels and numbers, and 18
for emphasis. Use a semibold or bold weight to distinguish the main labels.
Keep text as SVG text, including tick labels.

Round the surface corners to a radius of 16 units and the corners of boxes
to 6. Draw grid lines and separators at 1 unit, ties at 1.5, and outlines
that mark sites or carry an arrow at 2.5. Each tie between two boxes is
one straight line. End an arrow with a filled triangle 8 units long and
6 wide. Draw a badge under a number on a shaded cell and leave room around
the badge for the boundary of the cell.
