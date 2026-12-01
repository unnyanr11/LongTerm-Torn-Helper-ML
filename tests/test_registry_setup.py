import unittest
from unittest.mock import MagicMock, patch

from long_term.algorithm_registry import ensure_algorithm_registry


class RegistrySetupTests(unittest.TestCase):
    def test_current_registry_needs_no_lock_or_ddl(self):
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        with patch("long_term.algorithm_registry._registry_is_current", return_value=True):
            ensure_algorithm_registry(conn)
        cur.execute.assert_not_called()

    def test_concurrent_upgrade_is_rechecked_after_lock(self):
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        with (
            patch("long_term.algorithm_registry._registry_is_current", side_effect=[False, True]),
            patch("long_term.algorithm_registry._upgrade_algorithm_registry") as upgrade,
        ):
            ensure_algorithm_registry(conn)
        cur.execute.assert_called_once_with("select pg_advisory_xact_lock(909999)")
        upgrade.assert_not_called()

    def test_missing_registry_is_upgraded_in_setup_transaction(self):
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        with (
            patch("long_term.algorithm_registry._registry_is_current", return_value=False),
            patch("long_term.algorithm_registry._upgrade_algorithm_registry") as upgrade,
        ):
            ensure_algorithm_registry(conn)
        upgrade.assert_called_once_with(cur)
        conn.transaction.return_value.__exit__.assert_called_once_with(None, None, None)
