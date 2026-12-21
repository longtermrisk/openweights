"""Exercise the installed RunPod SDK down to the HTTP boundary, without real pods."""

import json
from argparse import ArgumentParser

import pytest
import requests
import runpod

from openweights.cli.deploy import add_deploy_parser, handle_deploy
from openweights.cluster.costs import terminate_worker_pod
from openweights.cluster.runpod_credits import RunpodCreditMonitor, fetch_runpod_balance
from openweights.cluster.start_runpod import (
    RunpodHardwareRegistry,
    get_ip_and_port,
    start_worker,
)
from openweights.images import OW_CLUSTER_IMAGE


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(runpod, "api_key", "test-key")
    monkeypatch.setenv("RUNPOD_API_BASE_URL", "https://runpod.invalid")
    calls = []
    replies = []

    def request(session, method, url, **kwargs):
        calls.append((method, url, kwargs["headers"]["Authorization"], kwargs["json"]))
        response = requests.Response()
        response.status_code, data = replies.pop(0)
        response._content = json.dumps(data).encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    return calls, replies


def test_balance_tracks_current_key_and_billing_mode(api, monkeypatch):
    calls, replies = api
    replies.extend(
        [
            (200, {"billingMode": "PREPAID", "balanceAmount": 0}),
            (200, {"billingMode": "PREPAID", "balanceAmount": 50}),
            (200, {"billingMode": "POSTPAID", "balanceAmount": 0}),
            (403, {"detail": "No billing access"}),
        ]
    )
    monitor = RunpodCreditMonitor(
        lambda: fetch_runpod_balance(runpod), min_balance_usd=5
    )
    assert not monitor.can_provision()
    assert monitor.can_provision()
    monkeypatch.setattr(runpod, "api_key", "other-key")
    assert monitor.refresh(force=True) is None
    assert monitor.can_provision()
    assert monitor.refresh(force=True) is None
    assert calls == [
        ("GET", "https://runpod.invalid/v2/billing/balance", f"Bearer {key}", None)
        for key in ["test-key", "test-key", "other-key", "other-key"]
    ]


def test_worker_lifecycle(api, monkeypatch):
    calls, replies = api
    replies.extend(
        [
            (200, {"gpus": [{"id": "NVIDIA A100 80GB PCIe", "memory": 80}]}),
            (201, {"id": "pod1", "cost": 2.5}),
            (200, {"status": "STARTING", "ssh": {"direct": None}}),
            (
                200,
                {
                    "status": "RUNNING",
                    "ssh": {"direct": {"host": "example.org", "port": 1234}},
                },
            ),
            (204, None),
        ]
    )
    monkeypatch.setattr("time.sleep", lambda _: None)
    assert RunpodHardwareRegistry().refresh(runpod) == {75: ["1x A100"]}
    pod = start_worker(
        "A100", "image", name="test", count=2, worker_id="w", runpod_client=runpod
    )
    assert pod["cost"] == 2.5
    assert get_ip_and_port(pod["id"], runpod) == ("example.org", 1234)
    terminate_worker_pod(pod["id"], runpod)
    assert [(method, url) for method, url, *_ in calls] == [
        ("GET", "https://runpod.invalid/v2/catalog/gpus"),
        ("POST", "https://runpod.invalid/v2/pods"),
        ("GET", "https://runpod.invalid/v2/pods/pod1"),
        ("GET", "https://runpod.invalid/v2/pods/pod1"),
        ("DELETE", "https://runpod.invalid/v2/pods/pod1"),
    ]
    body = calls[1][3]
    assert body["gpu"]["count"] == 2
    assert body["gpu"]["allowedCudaVersions"]
    assert body["ports"] == ["8000/http", "10101/http", "22/tcp"]
    assert body["startSsh"] and body["env"]["WORKER_ID"] == "w"


@pytest.mark.parametrize("setting", ["COUNTRY_CODE", "MIN_UPLOAD", "MIN_DOWNLOAD"])
def test_unsupported_constraint_is_never_silently_discarded(api, monkeypatch, setting):
    monkeypatch.setenv("OW_RUNPOD_" + setting, "value")
    with pytest.raises(ValueError, match=setting):
        start_worker("A100", "image", name="test")
    assert not api[0]


def test_deploy_cluster(api, monkeypatch):
    calls, replies = api
    replies.append((201, {"id": "cluster"}))
    for key in [
        "OPENWEIGHTS_API_KEY",
        "HF_ORG",
        "HF_TOKEN",
        "HF_USER",
        "RUNPOD_API_KEY",
    ]:
        monkeypatch.setenv(key, "deploy-key")
    parser = ArgumentParser()
    add_deploy_parser(parser)
    assert handle_deploy(parser.parse_args(["--super"])) == 0
    method, url, auth, body = calls[0]
    assert (method, url, auth) == (
        "POST",
        "https://runpod.invalid/v2/pods",
        "Bearer deploy-key",
    )
    assert body["cpu"] == {"id": "cpu3c", "vcpuCount": 4}
    assert body["image"] == OW_CLUSTER_IMAGE
    assert body["env"]["OW_CLUSTER_FLAGS"] == "--super"
