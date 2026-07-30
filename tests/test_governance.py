"""
Tests for governance/policy.py.

All tests point DB_PATH at a fresh temp file per test (via the isolated_db
fixture) so tests never touch or depend on the real governance/access_log.db,
and tests don't leak state into each other.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import governance.policy as policy


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    """Point the module's DB_PATH at a throwaway file for this test only."""
    db_file = tmp_path / "test_access_log.db"
    monkeypatch.setattr(policy, "DB_PATH", str(db_file))
    policy.init_db()
    return str(db_file)


# ---------------------------------------------------------------------------
# Birthright access
# ---------------------------------------------------------------------------

class TestBirthrightAccess:
    def test_retrieval_is_always_granted(self, isolated_db):
        granted, reason = policy.check_access("session-1", "retrieval", "retrieve_context")
        assert granted is True
        assert "birthright" in reason.lower()

    def test_retrieval_granted_regardless_of_prior_usage(self, isolated_db):
        # Call it many times - birthright access has no cap.
        for _ in range(50):
            granted, _ = policy.check_access("session-1", "retrieval", "retrieve_context")
            assert granted is True


# ---------------------------------------------------------------------------
# Elevated access + per-session limits
# ---------------------------------------------------------------------------

class TestElevatedAccessLimits:
    def test_first_code_execution_request_is_granted(self, isolated_db):
        granted, reason = policy.check_access("session-2", "code_execution", "execute_candidate_code")
        assert granted is True
        assert "1/" in reason

    def test_requests_within_limit_are_granted(self, isolated_db, monkeypatch):
        monkeypatch.setattr(policy, "_LIMITS", {**policy._LIMITS, "code_execution": 3})
        for i in range(3):
            granted, reason = policy.check_access("session-3", "code_execution", "execute_candidate_code")
            assert granted is True

    def test_request_beyond_limit_is_denied(self, isolated_db, monkeypatch):
        monkeypatch.setattr(policy, "_LIMITS", {**policy._LIMITS, "code_execution": 3})
        for _ in range(3):
            policy.check_access("session-4", "code_execution", "execute_candidate_code")
        granted, reason = policy.check_access("session-4", "code_execution", "execute_candidate_code")
        assert granted is False
        assert "limit reached" in reason.lower()

    def test_denied_request_does_not_count_toward_future_grants(self, isolated_db, monkeypatch):
        # Denials shouldn't themselves consume budget - only GRANTED calls
        # count in _current_usage, per the module's own query.
        monkeypatch.setattr(policy, "_LIMITS", {**policy._LIMITS, "code_execution": 1})
        policy.check_access("session-5", "code_execution", "execute_candidate_code")  # granted (1/1)
        denied, _ = policy.check_access("session-5", "code_execution", "execute_candidate_code")  # denied
        assert denied is False
        # Usage should still read 1 (the single grant), not 2.
        assert policy._current_usage("session-5", "code_execution") == 1

    def test_web_search_has_independent_limit_from_code_execution(self, isolated_db, monkeypatch):
        monkeypatch.setattr(
            policy, "_LIMITS", {"code_execution": 1, "web_search": 1}
        )
        policy.check_access("session-6", "code_execution", "execute_candidate_code")
        granted, _ = policy.check_access("session-6", "web_search", "verify_technical_claim")
        assert granted is True  # separate budget, unaffected by code_execution usage

    def test_unknown_tool_is_denied(self, isolated_db):
        granted, reason = policy.check_access("session-7", "shell_access", "some_node")
        assert granted is False
        assert "not in any defined privilege tier" in reason


# ---------------------------------------------------------------------------
# Zero-trust re-validation
# ---------------------------------------------------------------------------

class TestZeroTrustRevalidation:
    def test_current_usage_reads_fresh_from_disk_each_call(self, isolated_db, monkeypatch):
        monkeypatch.setattr(policy, "_LIMITS", {**policy._LIMITS, "code_execution": 5})
        assert policy._current_usage("session-8", "code_execution") == 0
        policy.check_access("session-8", "code_execution", "execute_candidate_code")
        # A second, independent read must reflect the just-written grant -
        # there is no in-memory cache that could go stale.
        assert policy._current_usage("session-8", "code_execution") == 1

    def test_usage_is_isolated_per_session(self, isolated_db, monkeypatch):
        monkeypatch.setattr(policy, "_LIMITS", {**policy._LIMITS, "code_execution": 1})
        policy.check_access("session-A", "code_execution", "execute_candidate_code")
        # A different session should have its own, independent budget.
        granted, _ = policy.check_access("session-B", "code_execution", "execute_candidate_code")
        assert granted is True


# ---------------------------------------------------------------------------
# Access certification (audit trail)
# ---------------------------------------------------------------------------

class TestCertificationReport:
    def test_grants_and_denials_are_both_logged(self, isolated_db, monkeypatch):
        monkeypatch.setattr(policy, "_LIMITS", {**policy._LIMITS, "code_execution": 1})
        policy.check_access("session-9", "code_execution", "execute_candidate_code")  # GRANTED
        policy.check_access("session-9", "code_execution", "execute_candidate_code")  # DENIED

        report = policy.certification_report(session_id="session-9")
        decisions = {row["decision"] for row in report["breakdown"]}
        assert "GRANTED" in decisions
        assert "DENIED" in decisions

    def test_report_filters_by_session_when_given(self, isolated_db):
        policy.check_access("session-X", "retrieval", "retrieve_context")
        policy.check_access("session-Y", "retrieval", "retrieve_context")

        report_x = policy.certification_report(session_id="session-X")
        total_x = sum(row["count"] for row in report_x["breakdown"])
        assert total_x == 1  # only session-X's single call, not session-Y's

    def test_report_without_session_id_covers_all_sessions(self, isolated_db):
        policy.check_access("session-X", "retrieval", "retrieve_context")
        policy.check_access("session-Y", "retrieval", "retrieve_context")

        report_all = policy.certification_report()
        assert report_all["session_id"] == "all sessions"
        total = sum(row["count"] for row in report_all["breakdown"])
        assert total == 2
