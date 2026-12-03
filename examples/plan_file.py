"""Write the selected candidate polygons and read their attributes back."""

from pathlib import Path
from tempfile import TemporaryDirectory

import shapefile

from augurl.io import write_plan
from augurl.io.synthetic import write_synthetic_case

with TemporaryDirectory() as folder:
    root = Path(folder)
    case = write_synthetic_case(root / "my_case", size=12, seed=1)
    path = write_plan(case, [3, 0], root / "my_plan.shp")
    with shapefile.Reader(str(path)) as reader:
        for row in reader.iterRecords():
            print(f"id={row['id']} order={row['order']}")
