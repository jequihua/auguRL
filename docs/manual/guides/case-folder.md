# Prepare a Case Folder

You can check the grid, cell size and candidate identifiers that auguRL
reads before you spend time training a policy. Prepare two rasters and a
polygon shapefile, then load them together.

## Name and Align the Files

Use the folder name as the prefix of each input file. For a folder called
`my_case`, prepare these files in your GIS.

| File | Contents |
| --- | --- |
| `my_case_habitat.tif` | A single band with `1` for habitat and `0` for other land. Mask cells outside the study area as missing. |
| `my_case_resistance.tif` | A single band with a positive, finite cost for crossing each cell. On land outside habitat, missing, non-finite or nonpositive values mark a barrier. The loader sets every habitat cell's resistance to one, whatever value the raster holds there. |
| `my_case_cost.tif` | A single band with the cost of restoring each cell. You need it only for a [budget in money](money-budget.md). |
| `my_case_candidates.shp` | The candidate polygons, with matching `.shx`, `.dbf` and `.prj` files. If the table uses an encoding other than UTF-8, supply its name in a `.cpg` file. |

Use the same projected coordinate system in metres for all the inputs.
Align the rasters on one north-up grid with square cells, the same dimensions
and origin, and no rotation.

## Check the Candidates

Each polygon needs a unique, nonnegative integer identifier. The loader
first looks for a column named `candidate_`. If that column is absent,
it uses `id`. If neither exists, it uses the zero-based shapefile record
number.
A row marked deleted in the `.dbf` table is skipped. Rows after it keep
their original identifiers.

Complete numeric columns with finite values become unit attributes. When
the loader leaves a column out, its warning names the column and gives the
reason. You can use the attributes as inputs to the policy.

Check polygon boundaries against the grid. A candidate's footprint records
every cell it covers by a positive area. Restoring that candidate turns
cells at least half covered into habitat, including a cell covered by
exactly half. The loader refuses a polygon with an empty grid footprint or
a restoration that would enter a cell outside the study area.

## Compare a Known Case with Your Own

From the package folder, run the example to see what a valid case looks
like to the loader.

```bash
python examples/check_case.py
```

[`write_synthetic_case`][augurl.io.synthetic.write_synthetic_case] writes
three rasters and four candidates in a temporary folder.
[`load_problem`][augurl.io.load_problem] reads the habitat and resistance
rasters and the candidates using a connectivity recipe and a budget of two
selections.

```python
--8<-- "examples/check_case.py"
```

```text
--8<-- "examples/check_case.out"
```

To check your own files, pass the path to your case folder as the first
argument of `load_problem`. Compare the printed shape, cell width, count
and identifiers with the grid and attribute table in your GIS.

If you load a large case repeatedly, pass a folder as `cache_dir`. The
loader keeps the polygon intersections and fractions there and reads the
identifiers and attributes again on each load. A change to the grid shape
or transform, or to any of the shapefile components, makes it calculate the
footprints again. Without a cache folder it calculates them on every load.

## Where Next

- [Train, Continue and Judge](train.md) shows how to use your checked case in a training run.
- [Use Block Patches](block-patches.md) to group habitat cells on your grid before scoring restoration plans.
