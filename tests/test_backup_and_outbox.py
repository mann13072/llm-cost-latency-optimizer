"""Tests for Step 5: online SQLite backup/restore, retention pruning, outbox dead-letter, and schema migration."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path

from llm_optimizer.backup import DB_FILENAMES, create_backup, prune_backups, restore_backup
from llm_optimizer.review_app import TicketReviewBackend, read_outbox_stats, requeue_outbox_event_db


class BackupAndOutboxTests(unittest.TestCase):
    def test_backup_while_under_load_and_restore_integrity_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "src_data"
            out_dir = root / "backups"
            restored_dir = root / "restored_data"

            app = TicketReviewBackend(data_dir)
            backup_path: Path | None = None
            write_errors: list[Exception] = []
            started_writing = threading.Event()

            def _writer_loop() -> None:
                try:
                    for i in range(20):
                        rec, _ = app.submit_ticket(
                            f"Charged twice on invoice #{5000 + i}",
                            submission_id=f"bk_load_{i}",
                        )
                        app.review_ticket(rec["ticket_id"], "billing")
                        app.reconcile_ticket_billing(rec["ticket_id"])
                        if i == 5:
                            started_writing.set()
                except Exception as exc:
                    write_errors.append(exc)

            try:
                th = threading.Thread(target=_writer_loop)
                th.start()
                self.assertTrue(started_writing.wait(timeout=10.0))
                backup_path = create_backup(data_dir, out_dir)
                th.join(timeout=15.0)
                self.assertFalse(write_errors, f"Write errors during backup: {write_errors}")
            finally:
                app.close()

            assert backup_path is not None
            self.assertTrue((backup_path / "backup_manifest.json").is_file())

            restore_backup(backup_path, restored_dir)

            for db_name in DB_FILENAMES:
                conn = sqlite3.connect(str(restored_dir / db_name))
                try:
                    rows = conn.execute("PRAGMA integrity_check").fetchall()
                    self.assertEqual(rows, [("ok",)], f"integrity_check failed for {db_name}")
                finally:
                    conn.close()

            src_conn = sqlite3.connect(str(data_dir / "support_app.db"))
            dst_conn = sqlite3.connect(str(restored_dir / "support_app.db"))
            try:
                src_count = src_conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
                dst_count = dst_conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
                self.assertEqual(src_count, 20)
                self.assertGreater(dst_count, 0)
                self.assertLessEqual(dst_count, src_count)
            finally:
                src_conn.close()
                dst_conn.close()

    def test_restore_refuses_non_empty_dir_and_corrupted_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "src_data"
            out_dir = root / "backups"
            non_empty_dir = root / "existing_data"
            corrupt_target = root / "corrupt_restore"

            app = TicketReviewBackend(data_dir)
            try:
                app.submit_ticket("Invoice #111 double charge", submission_id="bk_refuse_1")
            finally:
                app.close()

            bk_dir = create_backup(data_dir, out_dir)

            # 1. Refuses non-empty data_dir containing any .db file
            non_empty_dir.mkdir(parents=True)
            (non_empty_dir / "support_app.db").write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                restore_backup(bk_dir, non_empty_dir)
            self.assertEqual((non_empty_dir / "support_app.db").read_bytes(), b"existing")

            # 2. Corrupt one byte in a backup copy -> restore refuses
            target_db = bk_dir / "support_app.db"
            raw = bytearray(target_db.read_bytes())
            raw[-1] ^= 0xFF
            target_db.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                restore_backup(bk_dir, corrupt_target)
            self.assertFalse(corrupt_target.exists())

    def test_prune_backups_keeps_newest_n_and_preserves_other_folders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            stamps = [
                "backup_20261201T000001Z",
                "backup_20261201T000002Z",
                "backup_20261201T000003Z",
                "backup_20261201T000004Z",
                "backup_20261201T000005Z",
            ]
            for name in stamps:
                (out_dir / name).mkdir()
            other_1 = out_dir / "keep_me_notes"
            other_2 = out_dir / "backup_custom_manual"
            other_1.mkdir()
            other_2.mkdir()

            deleted = prune_backups(out_dir, keep=2)
            self.assertEqual([p.name for p in deleted], stamps[:3])

            remaining = sorted(p.name for p in out_dir.iterdir())
            self.assertEqual(
                remaining,
                sorted([stamps[3], stamps[4], "keep_me_notes", "backup_custom_manual"]),
            )

    def test_outbox_dead_letter_and_requeue_delivery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = TicketReviewBackend(
                tmp,
                outbox_retry_interval_s=0.05,
                outbox_retry_min_age_s=0.0,
                outbox_max_attempts=3,
            )
            try:
                rec, _ = app.submit_ticket("Refund invoice #9001", submission_id="dlq_sub_1")
                tid = rec["ticket_id"]

                real_ingest = app.workflow.ingest_reviewer_label
                calls = {"n": 0}

                def always_fail(**kwargs):
                    calls["n"] += 1
                    raise RuntimeError("sensitive customer payload must not be stored")

                app.workflow.ingest_reviewer_label = always_fail
                try:
                    app.review_ticket(tid, "billing", expected_review_version=0)
                except RuntimeError:
                    pass

                # Wait until retry loop hits max_attempts=3 and marks dead=1
                deadline = time.time() + 5.0
                row = None
                while time.time() < deadline:
                    with app._read_lock:
                        row = app._app_read_conn.execute(
                            "SELECT event_id, delivered, attempts, last_error, dead FROM review_outbox WHERE ticket_id = ?",
                            (tid,),
                        ).fetchone()
                    if row is not None and row["dead"] == 1:
                        break
                    time.sleep(0.05)

                assert row is not None
                event_id = row["event_id"]
                self.assertEqual(row["dead"], 1)
                self.assertEqual(row["attempts"], 3)
                self.assertEqual(row["delivered"], 0)
                self.assertEqual(row["last_error"], "RuntimeError")
                self.assertEqual(app.outbox_stats(), {"pending": 0, "dead": 1})
                self.assertEqual(read_outbox_stats(tmp), {"pending": 0, "dead": 1})

                # Confirm retry thread stops touching the dead-lettered row
                calls_at_dead = calls["n"]
                time.sleep(0.25)
                self.assertEqual(calls["n"], calls_at_dead)

                # Restore working delivery and requeue the exact event_id
                app.workflow.ingest_reviewer_label = real_ingest
                self.assertTrue(requeue_outbox_event_db(tmp, event_id))

                deadline = time.time() + 5.0
                delivered = 0
                while time.time() < deadline:
                    with app._read_lock:
                        delivered = app._app_read_conn.execute(
                            "SELECT delivered FROM review_outbox WHERE event_id = ?",
                            (event_id,),
                        ).fetchone()["delivered"]
                    if delivered == 1:
                        break
                    time.sleep(0.05)

                self.assertEqual(delivered, 1)
                self.assertEqual(app.outbox_stats(), {"pending": 0, "dead": 0})
                self.assertTrue(app.store.has_outcome(event_id))
            finally:
                app.close()

    def test_legacy_outbox_schema_migration_adds_dead_letter_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "support_app.db"
            conn = sqlite3.connect(str(db_path))
            try:
                conn.executescript(
                    """
                    CREATE TABLE review_outbox (
                        event_id TEXT PRIMARY KEY,
                        ticket_id TEXT NOT NULL,
                        predicted_queue TEXT NOT NULL,
                        confirmed_queue TEXT NOT NULL,
                        is_correct INTEGER NOT NULL,
                        confirmed_at REAL NOT NULL,
                        review_version INTEGER NOT NULL,
                        delivered INTEGER NOT NULL DEFAULT 0,
                        delivered_at REAL
                    );
                    INSERT INTO review_outbox (
                        event_id, ticket_id, predicted_queue, confirmed_queue,
                        is_correct, confirmed_at, review_version, delivered, delivered_at
                    ) VALUES ('rev_legacy_v1', 'tkt_legacy', 'billing', 'billing', 1, 1700000000.0, 1, 1, 1700000001.0);
                    """
                )
                conn.commit()
            finally:
                conn.close()

            app = TicketReviewBackend(tmp)
            try:
                with app._read_lock:
                    cols = {
                        r["name"]
                        for r in app._app_read_conn.execute("PRAGMA table_info(review_outbox)").fetchall()
                    }
                    self.assertTrue({"attempts", "last_error", "dead"}.issubset(cols))
                    row = app._app_read_conn.execute(
                        "SELECT attempts, last_error, dead FROM review_outbox WHERE event_id = 'rev_legacy_v1'"
                    ).fetchone()
                    self.assertEqual(row["attempts"], 0)
                    self.assertIsNone(row["last_error"])
                    self.assertEqual(row["dead"], 0)
            finally:
                app.close()


if __name__ == "__main__":
    unittest.main()
