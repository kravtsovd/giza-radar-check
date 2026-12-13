#!/usr/bin/env python3
"""Recalculate vertical readings from the survey-section pixel picks.

All image coordinates are zero based, from each raster's top left. The
readings track the boundary of the illustrated section through the rocks.
See zed_test.py for sources, exact raster digests and limits. Print the CSV to stdout.
"""
import csv
import sys

CHAMBERS = ("Davison", "Wellington", "Nelson", "Lady Arbuthnot", "Campbell")

# Perring and later survey compiled in Maragioglio and Rinaldi, Tav. 7 Fig. 1.
# At x=760 for the horizontal section surfaces. The inner ridge is (774, 445).
# The image is mildly skewed. Use the same-column floor and the 21.10 m bracket.
MR_FLOOR_Y = 2524
MR_RIDGE_Y = 445
MR_BAR_PX = 1840 - 1353
MR_SCALE = 21.10 / (MR_FLOOR_Y - MR_RIDGE_Y)
MR_CLEAR_KC = 1951
MR_VOID_Y = ((1749, 1658), (1509, 1387), (1165, 1110), (907, 838), (652, 445))

# Monnier et al., Fig. 8. A common 5 m bar is embedded in the same raster.
# The cuts are near the east and west end surfaces. Horizontal profiles are
# sampled at the mid-width of each cut. The roof line in Campbell slopes.
LASER_BAR_PX = 1088 - 741
LASER_SCALE = 5 / LASER_BAR_PX
MODERN = {
    "2026 Fig. 8 looking east": {
        "x": 405, "floor": 1703, "kc_ceiling": 1297,
        "void_y": ((1171, 1100), (959, 916), (804, 719), (614, 522), (424, 244)),
    },
    "2026 Fig. 8 looking west": {
        "x": 1411, "floor": 1703, "kc_ceiling": 1296,
        "void_y": ((1172, 1100), (982, 915), (781, 720), (589, 522), (423, 244)),
    },
}


def intervals(label, x, floor, kc_ceiling, void_y, scale):
    previous_ceiling = kc_ceiling
    for number, (chamber, (bottom, top)) in enumerate(zip(CHAMBERS, void_y), 1):
        if not floor >= previous_ceiling > bottom > top:
            raise ValueError(f"Invalid surface order in {label} at {chamber}")
        yield (
            label, f"Z{number}", chamber, x, floor, bottom, top,
            f"{(floor - bottom) * scale:.3f}",
            f"{(floor - top) * scale:.3f}",
            f"{(bottom - top) * scale:.3f}",
            f"{(previous_ceiling - bottom) * scale:.3f}",
        )
        previous_ceiling = top


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((
        "source", "level", "name", "section_x_px", "kc_floor_y_px",
        "void_floor_y_px", "void_ceiling_y_px", "void_floor_z_m",
        "void_ceiling_z_m", "vertical_clearance_m", "granite_below_m",
    ))
    for name, readings in MODERN.items():
        writer.writerows(intervals(name, scale=LASER_SCALE, **readings))
    writer.writerows(intervals(
        "1965 Tav. 7 Fig. 1 looking west", 760, MR_FLOOR_Y, MR_CLEAR_KC,
        MR_VOID_Y, MR_SCALE,
    ))


if __name__ == "__main__":
    main()
