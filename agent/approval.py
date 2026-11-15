"""Loopback approval client used when RISARMS-ui launches ASCS locally."""
from __future__ import annotations

import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen


def broker_approver():
    url = os.environ.get("RISARMS_APPROVAL_URL", "").strip()
    token = os.environ.get("RISARMS_APPROVAL_TOKEN", "").strip()
    if not url or not token:
        return None

    def approve(description: str) -> bool:
        body = json.dumps({
            "service": "ascs",
            "action": "tool",
            "command": str(description)[:4000],
            "workspace": os.getcwd(),
            "details": {"job": os.environ.get("RISARMS_APPROVAL_JOB", "")},
        }).encode("utf-8")
        request = Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-RISARMS-Approval-Token": token,
            },
        )
        try:
            with urlopen(request, timeout=125) as response:
                result = json.loads(response.read(8192))
        except (URLError, OSError, ValueError):
            return False
        return result.get("decision") in ("allow_once", "allow_session")

    return approve
