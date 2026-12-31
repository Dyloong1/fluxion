"""Train / validation / test runs of the three field-scale datasets.

DikeBreach-Mesh (100 synthetic dike-ring simulations, run ids 1-100): the validation runs are the 20 of the original data release;
the test runs are 20 runs drawn once (numpy default_rng(91)) from the remaining runs 1-80; the other 40 runs of 1-80 and runs
81-100 are the 60 training runs.
DikeBreach-Grid (run ids = simulation seeds): validation = 20 seeds drawn once (numpy default_rng(78)) from 1-80, training = the
other 60; three test sets: test (64 x 64, corner breach) 500-519, test_breach (64 x 64, random boundary breach) 10000-10020,
test_big (128 x 128, 120 h) 15001-15010.
Guadalupe: inflow scenarios on one river mesh, named by their hydrograph; the run file of scenario "guad_<name>" is <name>.npz.
"""
import numpy as np

MESH_VAL = [9, 15, 18, 21, 26, 27, 29, 34, 35, 45, 49, 55, 58, 61, 62, 64, 65, 68, 69, 70]
MESH_TEST = [5, 6, 10, 13, 17, 19, 31, 32, 40, 44, 48, 50, 52, 53, 57, 59, 63, 71, 74, 77]
MESH_TRAIN = [1, 2, 3, 4, 7, 8, 11, 12, 14, 16, 20, 22, 23, 24, 25, 28, 30, 33, 36, 37, 38, 39, 41, 42, 43, 46, 47, 51, 54, 56,
              60, 66, 67, 72, 73, 75, 76, 78, 79, 80] + list(range(81, 101))

GRID_VAL = [3, 6, 10, 13, 25, 26, 27, 29, 30, 35, 41, 42, 45, 46, 51, 54, 57, 59, 67, 76]
GRID_TRAIN = [i for i in range(1, 81) if i not in GRID_VAL]
GRID_TEST = {"test": list(range(500, 520)), "test_breach": list(range(10000, 10021)), "test_big": list(range(15001, 15011))}

GUAD_TRAIN = ["guad_toce_broad", "guad_toce_multi_peak", "guad_toce_new_late_02", "guad_toce_new_late_04", "guad_toce_new_pulse_00",
              "guad_toce_new_pulse_01", "guad_toce_new_pulse_04", "guad_toce_new_pulse_05", "guad_toce_new_pulse_06",
              "guad_toce_new_pulse_10", "guad_toce_new_random_00", "guad_toce_new_random_01", "guad_toce_new_random_04",
              "guad_toce_new_random_06", "guad_toce_new_twin_00", "guad_toce_new_twin_01", "guad_toce_new_twin_02",
              "guad_toce_new_twin_03", "guad_toce_plateau"]
GUAD_VAL = ["guad_toce_new_late_01", "guad_toce_new_pulse_03", "guad_toce_new_pulse_11", "guad_toce_new_random_03",
            "guad_toce_new_twin_05", "guad_toce_sharp"]
GUAD_TEST = ["guad_fresh_t1_trapezoid", "guad_fresh_t2_biglate_0", "guad_fresh_t2_biglate_1", "guad_fresh_t2_bigpulse_0",
             "guad_fresh_t2_bigpulse_1", "guad_fresh_t2_bigtwin_0", "guad_fresh_t2_plateau_0", "guad_fresh_t3_low_50",
             "guad_fresh_t3_pulses_6", "guad_fresh_t3_steep_0", "guad_fresh_t4_twin300", "guad_toce_double_peak",
             "guad_toce_new_late_00", "guad_toce_new_pulse_02", "guad_toce_new_pulse_07", "guad_toce_new_pulse_09",
             "guad_toce_new_random_02", "guad_toce_new_random_05", "guad_toce_new_twin_04", "guad_toce_toce_like"]

SPLITS = {
    "dikebreach_mesh": {"train": MESH_TRAIN, "val": MESH_VAL, "test": MESH_TEST},
    "dikebreach_grid": {"train": GRID_TRAIN, "val": GRID_VAL, **GRID_TEST},
    "guadalupe": {"train": GUAD_TRAIN, "val": GUAD_VAL, "test": GUAD_TEST},
}
TEST_SPLITS = {"dikebreach_mesh": ["test"], "dikebreach_grid": ["test", "test_breach", "test_big"], "guadalupe": ["test"]}


def _check():
    """The lists above are the documented draws; disjoint roles."""
    first = [i for i in range(1, 81) if i not in MESH_VAL]
    draw = sorted(int(i) for i in np.random.default_rng(91).choice(np.array(first), 20, replace=False))
    assert draw == MESH_TEST and sorted(MESH_TRAIN) == sorted([i for i in first if i not in MESH_TEST] + list(range(81, 101)))
    assert GRID_VAL == sorted(int(i) for i in np.random.default_rng(78).choice(np.arange(1, 81), 20, replace=False))
    for ds, sp in SPLITS.items():
        names = list(sp)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                assert not set(sp[a]) & set(sp[b]), (ds, a, b)


_check()
