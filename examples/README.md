# Examples

Ready-to-use sample inputs and outputs so you can try the tools without
capturing objects from scratch first.

## Included here

- [`drawers.json`](drawers.json) — sample drawer list (6 drawers in whole
  Gridfinity cells) for `floorplan_gui.py --drawers examples/drawers.json`.
- [`floorplan.json`](floorplan.json) — saved resumable floorplan session (8
  utensils across 4 bins placed into the 6 drawers above). Open it directly
  with:
  ```
  .venv/bin/python3 floorplan_gui.py --session examples/floorplan.json
  ```
- [`spoons.svg`](spoons.svg) and [`spoons.pdf`](spoons.pdf) — sample
  single-bin export of three spoons packed into a 5x2 Gridfinity bin
  (`1.0 mm` pocket offset): true-scale preview sheets (solid pocket
  outlines, dashed object outlines). Regenerate with:
  ```
  .venv/bin/python3 layout_cli.py \
      test_data/big_spoon.svg test_data/medium_spoon.svg test_data/small_spoon.svg \
      --out examples/spoons --no-scad
  ```

## Ready-to-print calibration sheet & sample captures

- [`../aruco_calibration_sheet.pdf`](../aruco_calibration_sheet.pdf) —
  pre-generated US Letter ArUco calibration sheet ready to print at 100% scale
  (regenerable with `generate_aruco_sheet.py`).
- [`../test_data/`](../test_data/) — sample photographs
  ([`IMG_SPOON.JPG`](../test_data/IMG_SPOON.JPG),
  [`screwdriver.jpg`](../test_data/screwdriver.jpg)) for `silhouette_gui.py`,
  and 18 captured utensil and tool contours (`.svg`) ready to pass to
  `layout_cli.py`, `layout_gui.py`, `floorplan_gui.py`, or `field_gui.py`.
