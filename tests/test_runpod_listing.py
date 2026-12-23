"""Reading the RunPod account: all pages of its pods, and its id."""

from types import SimpleNamespace

import pytest
from runpod.error import QueryError

from openweights.cluster import org_manager

CLIENT = SimpleNamespace(api_key="rpa_key_long_ABCD")


def test_all_pages_of_the_pod_list_are_read(monkeypatch):
    pages = {
        None: {
            "pods": [{"id": "a"}],
            "pagination": {"hasNextPage": True, "nextCursor": "c1"},
        },
        "c1": {
            "pods": [{"id": "b"}],
            "pagination": {"hasNextPage": False, "nextCursor": None},
        },
    }

    def request(method, path, api_key, params):
        assert (method, path, api_key) == ("GET", "/v2/pods", "rpa_key_long_ABCD")
        return pages[params.get("cursor")]

    monkeypatch.setattr(org_manager, "run_rest_request", request)
    assert [pod["id"] for pod in org_manager.list_pods(CLIENT)] == ["a", "b"]


def test_the_account_id_belongs_to_the_clients_key(monkeypatch):
    monkeypatch.setattr(
        org_manager, "run_rest_request", lambda *_args, api_key: {"id": api_key + "-id"}
    )
    assert org_manager.fetch_runpod_account_id(CLIENT) == "rpa_key_long_ABCD-id"


@pytest.mark.parametrize("status, answer", [(403, "key-ABCD"), (500, None)])
def test_a_restricted_key_stands_in_for_its_account(monkeypatch, status, answer):
    def request(*_args, **_kwargs):
        error = QueryError("refused")
        error.status_code = status
        raise error

    monkeypatch.setattr(org_manager, "run_rest_request", request)
    if answer:
        assert org_manager.fetch_runpod_account_id(CLIENT) == answer
    else:
        with pytest.raises(QueryError):
            org_manager.fetch_runpod_account_id(CLIENT)
