# Write a Plan as a Shapefile

You can map the polygons a policy chose alongside your case rasters, or
write a shapefile for a plan you chose yourself.

## Find the Judged Policy's Plan

After judging, open `results.json` in the run folder. Its `plan_file`
field names the `plan-….shp` for the judged policy's preferred plan.
Load that file alongside the case rasters and keep the matching `.shx`,
`.dbf` and `.prj` files with it. The polygons retain the candidates'
geometry and projection. Each record has two integer columns.

| Column | Meaning |
| --- | --- |
| `id` | Candidate ID in the case |
| `order` | Position in the selection, starting at 1 |

## Write Your Own Selection

Pass the case folder, the candidate IDs in the order you chose them and
a new `.shp` path to [`write_plan`][augurl.io.write_plan]. Choose an
existing output folder. The function refuses to overwrite any of the
four files.

Run the example from the package folder. It makes a case in a temporary
folder, writes candidates 3 and 0 in that order and reads their records
back with PyShp.

```bash
python examples/plan_file.py
```

```python
--8<-- "examples/plan_file.py"
```

```text
--8<-- "examples/plan_file.out"
```

The example removes its temporary folder when it finishes. To keep your
plan, pass your case folder and a destination of your own. The package
authors read the shapefile back with PyShp, the library that wrote it.
They have not opened it in a desktop GIS.

## Where Next

- Follow [Train, Continue and Judge](train.md#judge-a-saved-policy) to write the preferred plan from a saved policy.
- [Run Folder Files](../reference/run-folder.md) lists the files saved alongside the shapefile.
