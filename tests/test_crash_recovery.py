"""Child-process crash-recovery tests across all three split-write boundaries (Package 3)."""

from __future__ import annotations

import unittest

from llm_optimizer.crash_recovery import format_crash_report, run_all_crash_boundaries


class CrashRecoveryTests(unittest.TestCase):
    def test_all_three_split_write_crash_boundaries_recover_cleanly(self) -> None:
        reports = run_all_crash_boundaries()
        self.assertEqual(len(reports), 3)
        for rep in reports:
            self.assertEqual(rep.crash_exit_code, 99, f"{rep.boundary} did not hard-crash")
            self.assertTrue(
                rep.passed,
                f"{rep.boundary} failed:\n{format_crash_report((rep,))}",
            )
            # Every boundary must finish with exactly 1 provider dispatch/bill and 1 ticket
            self.assertEqual(rep.final_audit["provider_dispatches"], 1)
            self.assertEqual(rep.final_audit["provider_bills"], 1)
            self.assertEqual(rep.final_audit["tickets"], 1)


if __name__ == "__main__":
    unittest.main()
