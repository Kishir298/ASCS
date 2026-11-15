"""ASCS loopback approval client."""
from __future__ import annotations

import json

import agent.approval as approval


class Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit):
        return self.payload


def test_no_broker_without_environment(monkeypatch):
    monkeypatch.delenv("RISARMS_APPROVAL_URL", raising=False)
    monkeypatch.delenv("RISARMS_APPROVAL_TOKEN", raising=False)
    assert approval.broker_approver() is None


def test_broker_approver_posts_signed_request(monkeypatch):
    seen = []

    def fake_urlopen(request, timeout):
        seen.append((request, timeout))
        return Response({"decision": "allow_once"})

    monkeypatch.setenv("RISARMS_APPROVAL_URL", "http://127.0.0.1:9999/approve")
    monkeypatch.setenv("RISARMS_APPROVAL_TOKEN", "token-123")
    monkeypatch.setenv("RISARMS_APPROVAL_JOB", "job-7")
    monkeypatch.setattr(approval, "urlopen", fake_urlopen)

    assert approval.broker_approver()("write_file {}") is True
    request, timeout = seen[0]
    assert request.get_header("X-risarms-approval-token") == "token-123"
    payload = json.loads(request.data)
    assert payload["service"] == "ascs"
    assert payload["command"] == "write_file {}"
    assert payload["details"]["job"] == "job-7"
    assert timeout == 125


def test_broker_failure_denies(monkeypatch):
    def fail(_request, timeout):
        raise OSError("offline")

    monkeypatch.setenv("RISARMS_APPROVAL_URL", "http://127.0.0.1:9999/approve")
    monkeypatch.setenv("RISARMS_APPROVAL_TOKEN", "token-123")
    monkeypatch.setattr(approval, "urlopen", fail)
    assert approval.broker_approver()("run_command") is False
