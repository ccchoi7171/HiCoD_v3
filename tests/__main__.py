"""Run all V3 checks or just the three mandatory architecture invariants."""

import argparse
import logging
import sys
import unittest

CRITICAL = (
    "tests.test_oaca.OACATest.test_zero_initialization",
    "tests.test_observation.ObservationTest.test_no_gt_leakage",
    "tests.test_temporal.TemporalTest.test_depth_transition",
)


def _test_ids(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from _test_ids(test)
        else:
            yield test.id()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--critical", action="store_true", help="run only the three mandatory checks")
    args = parser.parse_args()
    logging.disable(logging.INFO)
    loader = unittest.defaultTestLoader
    if args.critical:
        suite = loader.loadTestsFromNames(CRITICAL)
    else:
        suite = loader.discover("tests", top_level_dir=".")
    missing = set(CRITICAL).difference(_test_ids(suite))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if missing:
        print("Missing required checks", *sorted(missing), sep="\n", file=sys.stderr)
    if result.skipped:
        print("Skipped checks invalidate this run.", file=sys.stderr)
    return int(not result.wasSuccessful() or bool(result.skipped) or bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
