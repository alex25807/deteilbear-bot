import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from paths import (
    ensure_data_dirs,
    migrate_legacy_data,
    resolve_data_dir,
)


class ResolveDataDirTest(unittest.TestCase):
    def test_default_is_cwd(self):
        self.assertEqual(resolve_data_dir({}), Path("."))

    def test_data_dir_wins(self):
        self.assertEqual(
            resolve_data_dir({
                "DATA_DIR": "/data",
                "RAILWAY_VOLUME_MOUNT_PATH": "/volume",
            }),
            Path("/data"),
        )

    def test_railway_volume_when_data_dir_unset(self):
        self.assertEqual(
            resolve_data_dir({"RAILWAY_VOLUME_MOUNT_PATH": "/data"}),
            Path("/data"),
        )

    def test_blank_data_dir_falls_through_to_railway(self):
        self.assertEqual(
            resolve_data_dir({
                "DATA_DIR": "   ",
                "RAILWAY_VOLUME_MOUNT_PATH": "/data",
            }),
            Path("/data"),
        )

    def test_strips_whitespace(self):
        self.assertEqual(resolve_data_dir({"DATA_DIR": " /data "}), Path("/data"))


class EnsureAndMigrateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.legacy_logs = self.root / "legacy_logs"
        self.legacy_reports = self.root / "legacy_reports"
        self.data_dir = self.root / "data"

    def tearDown(self):
        self._tmp.cleanup()

    def test_creates_logs_and_reports(self):
        ensure_data_dirs(self.data_dir)
        self.assertTrue((self.data_dir / "logs").is_dir())
        self.assertTrue((self.data_dir / "reports").is_dir())

    def test_migrates_when_destination_empty(self):
        self.legacy_logs.mkdir()
        self.legacy_reports.mkdir()
        (self.legacy_logs / "consents.csv").write_text("user_id,timestamp\n1,now\n", encoding="utf-8")
        (self.legacy_reports / "report_2026-03.xlsx").write_bytes(b"xlsx")

        copied = migrate_legacy_data(
            self.data_dir,
            legacy_logs=self.legacy_logs,
            legacy_reports=self.legacy_reports,
        )

        dest_consents = self.data_dir / "logs" / "consents.csv"
        dest_report = self.data_dir / "reports" / "report_2026-03.xlsx"
        self.assertTrue(dest_consents.is_file())
        self.assertTrue(dest_report.is_file())
        self.assertEqual(dest_consents.read_text(encoding="utf-8"), "user_id,timestamp\n1,now\n")
        self.assertIn(str(dest_consents), copied)
        self.assertIn(str(dest_report), copied)

    def test_does_not_overwrite_existing_destination_files(self):
        self.legacy_logs.mkdir()
        (self.legacy_logs / "consents.csv").write_text("legacy\n", encoding="utf-8")
        dest_logs = self.data_dir / "logs"
        dest_logs.mkdir(parents=True)
        (dest_logs / "consents.csv").write_text("already-there\n", encoding="utf-8")

        copied = migrate_legacy_data(
            self.data_dir,
            legacy_logs=self.legacy_logs,
            legacy_reports=self.legacy_reports,
        )

        self.assertEqual(copied, [])
        self.assertEqual((dest_logs / "consents.csv").read_text(encoding="utf-8"), "already-there\n")

    def test_skips_when_legacy_is_the_data_dir(self):
        logs = self.data_dir / "logs"
        logs.mkdir(parents=True)
        (logs / "consents.csv").write_text("same\n", encoding="utf-8")

        copied = migrate_legacy_data(
            self.data_dir,
            legacy_logs=logs,
            legacy_reports=self.data_dir / "reports",
        )
        self.assertEqual(copied, [])

    def test_no_legacy_is_a_noop(self):
        copied = migrate_legacy_data(
            self.data_dir,
            legacy_logs=self.legacy_logs,
            legacy_reports=self.legacy_reports,
        )
        self.assertEqual(copied, [])
        self.assertFalse((self.data_dir / "logs").exists())


class AnalyticsUsesLogsDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logs = Path(self._tmp.name) / "logs"
        self.logs.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_consent_roundtrip_uses_configured_logs_dir(self):
        import analytics

        with patch.object(analytics, "LOGS_DIR", str(self.logs)):
            analytics.log_consent(42, timestamp="2026-01-01T00:00:00")
            self.assertTrue(analytics.has_consent(42))
            self.assertFalse(analytics.has_consent(99))
            self.assertTrue((self.logs / "consents.csv").is_file())


if __name__ == "__main__":
    unittest.main()
