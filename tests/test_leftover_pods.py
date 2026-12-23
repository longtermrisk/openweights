"""A pod must not be left running because the manager lost track of it.

Three ways this happened in December 2026: a failed read of the secrets put the manager
on the RunPod key of its own environment for one cycle; a pod in another RunPod account
was "not found" and counted as terminated; a pod whose id was never saved was skipped.
"""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from postgrest.exceptions import APIError
from test_credential_safety import (
    ORG,
    FakeRunpodClient,
    FakeSupabase,
    make_manager,
    pending_job,
    scaling_manager,
    worker_row,
)

from openweights.cluster import org_manager as org_manager_module
from openweights.cluster.org_manager import (
    OrganizationManager,
    SecretsUnavailableError,
)

SAVED_KEY, START_KEY = "rpa_saved_key_AAAA", "rpa_start_key_BBBB"
REQUESTED = {"termination_requested_at": datetime.now(timezone.utc).isoformat()}


# --- Secrets that cannot be read ------------------------------------------------


class SecretsTable:
    """organization_secrets, failing with the errors in `errors` before it answers."""

    def __init__(self, errors=()):
        self.errors, self.reads = list(errors), 0

    def table(self, _name):
        return self

    select = eq = lambda self, *_args: self

    def execute(self):
        self.reads += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(data=[{"name": "RUNPOD_API_KEY", "value": SAVED_KEY}])


def secrets_manager(monkeypatch, errors=()):
    monkeypatch.setenv("RUNPOD_API_KEY", START_KEY)
    refreshes = []
    manager = OrganizationManager.__new__(OrganizationManager)
    manager.org_id = ORG
    manager._ow = SimpleNamespace(
        _supabase=SecretsTable(errors), _refresh_jwt=lambda: refreshes.append(1)
    )
    return manager, refreshes


def expired_login():
    return APIError({"code": "PGRST301", "message": "JWT expired"})


def test_an_expired_login_is_renewed_and_the_saved_key_is_used(monkeypatch):
    """The login expires every hour, and this is the first query of a cycle."""
    manager, refreshes = secrets_manager(monkeypatch, [expired_login()])
    assert manager.get_secrets()["RUNPOD_API_KEY"] == SAVED_KEY
    assert refreshes == [1]


def test_a_failed_read_keeps_the_last_key_not_the_one_of_the_environment(monkeypatch):
    manager, _ = secrets_manager(monkeypatch)
    manager.get_secrets()
    manager._ow._supabase.errors = [ValueError("database is down")]
    assert manager.get_secrets()["RUNPOD_API_KEY"] == SAVED_KEY


def test_a_failed_secret_store_keeps_the_last_key(monkeypatch):
    manager, _ = secrets_manager(monkeypatch)
    manager._ow._supabase = FakeSupabase()  # the key is in the store, not in a row
    answers = [{"RUNPOD_API_KEY": SAVED_KEY}, ValueError("store is down")]

    def read(_supabase, _org_id):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    manager.managed_secrets = SimpleNamespace(read=read)
    assert manager.get_secrets()["RUNPOD_API_KEY"] == SAVED_KEY
    assert manager.get_secrets()["RUNPOD_API_KEY"] == SAVED_KEY
    assert not answers


def test_without_any_successful_read_there_are_no_secrets(monkeypatch):
    manager, _ = secrets_manager(monkeypatch, [ValueError("database is down")])
    with pytest.raises(SecretsUnavailableError, match="database is down"):
        manager.get_secrets()


def test_a_cluster_without_saved_secrets_uses_its_environment(monkeypatch):
    """`ow cluster --env-file`: the read works, there is just nothing saved."""
    manager, _ = secrets_manager(monkeypatch)
    manager._ow._supabase = FakeSupabase()
    assert manager.get_secrets()["RUNPOD_API_KEY"] == START_KEY


def test_the_manager_skips_cycles_until_the_secrets_can_be_read(monkeypatch):
    manager, _ = secrets_manager(monkeypatch, [ValueError("down"), ValueError("down")])
    manager.shutdown_flag = False
    keys, sleeps = [], []
    runpod = SimpleNamespace(api_key=START_KEY)
    monkeypatch.setattr(org_manager_module, "runpod", runpod)
    monkeypatch.setattr(org_manager_module.time, "sleep", sleeps.append)

    def enforce_spending_limits():
        keys.append(runpod.api_key)
        manager.shutdown_flag = True

    manager.enforce_spending_limits = enforce_spending_limits
    manager._ow.org_name = "org"
    manager.get_running_workers = manager.get_pending_jobs = lambda: []
    manager.manage_cluster()
    assert keys == [SAVED_KEY] and len(sleeps) == 3


# --- Terminating pods -----------------------------------------------------------


class Account(FakeRunpodClient):
    """A RunPod account with some pods ({id: name}) and the key that reaches it."""

    def __init__(self, pods, api_key=SAVED_KEY):
        super().__init__()
        self.pods, self.api_key = dict(pods), api_key

    def terminate_pod(self, pod_id):
        if pod_id not in self.pods:
            raise RuntimeError("not found")
        self.terminated.append(pod_id)
        del self.pods[pod_id]

    def get_pod(self, pod_id):
        return {"id": pod_id} if pod_id in self.pods else None

    def get_pods(self):
        return [{"id": id, "name": name} for id, name in self.pods.items()]


@pytest.fixture(autouse=True)
def runpod_api(monkeypatch):
    """The two RunPod calls that go past the client: the account's id and its pods."""
    monkeypatch.setattr(
        org_manager_module,
        "fetch_runpod_account_id",
        lambda client: "account-" + client.api_key[-4:],
    )
    monkeypatch.setattr(org_manager_module, "list_pods", lambda c: c.get_pods())


def clean_up(monkeypatch, account, **worker):
    monkeypatch.setattr(org_manager_module, "runpod", account)
    supabase = FakeSupabase()
    manager = make_manager(supabase)
    terminated = manager.clean_up_workers(
        [worker_row("shutdown", **REQUESTED, **worker)]
    )
    marked = ("worker", {"status": "terminated"}, {"id": "worker-1"})
    assert (marked in supabase.updates) is bool(terminated)
    return manager, terminated


def test_a_pod_in_another_account_is_not_marked_terminated(monkeypatch, caplog):
    manager, terminated = clean_up(
        monkeypatch, Account({}), runpod_account_id="account-BBBB"
    )
    assert terminated == []
    assert "ALERT" in caplog.text and "pod-1" in caplog.text and "BBBB" in caplog.text
    # It must not use up one of the organization's worker slots.
    assert manager.unreachable_workers == {"worker-1"}


@pytest.mark.parametrize("started_with", ["account-AAAA", None])
def test_a_pod_missing_from_its_own_account_is_gone(monkeypatch, started_with):
    _, terminated = clean_up(monkeypatch, Account({}), runpod_account_id=started_with)
    assert terminated == ["worker-1"]


def test_a_pod_whose_id_was_not_saved_is_found_by_its_exact_name(monkeypatch):
    account = Account({"a": "org-1.5-ow-1day", "b": "org-1.55-ow-1day", "c": "other"})
    _, terminated = clean_up(
        monkeypatch, account, pod_id=None, pod_name="org-1.5-ow-1day"
    )
    assert terminated == ["worker-1"]
    assert account.terminated == ["a"]  # the account is shared: nothing else


def test_a_pod_is_not_given_up_when_the_pods_cannot_be_listed(monkeypatch):
    for pods in ({"a": None}, None):  # names missing from the answer; listing fails
        account = Account(pods or {})
        if pods is None:
            account.get_pods = lambda: (_ for _ in ()).throw(RuntimeError("down"))
        _, terminated = clean_up(monkeypatch, account, pod_id=None, pod_name="org-1")
        assert terminated == [] and account.terminated == []


# --- Starting pods --------------------------------------------------------------


def start(monkeypatch, account, fail_update=None):
    manager, supabase, started = scaling_manager(monkeypatch, lambda _id: "token")
    supabase.fail_update = fail_update
    monkeypatch.setattr(org_manager_module, "runpod", account)
    manager.scale_workers([], [pending_job("job-1", "nielsrolf/ow-vllm:v0.16.0")])
    return manager, supabase, started


def test_name_and_account_are_saved_before_the_pod_is_created(monkeypatch):
    _, supabase, started = start(monkeypatch, Account({}))
    ((_, row),) = supabase.inserts
    assert row["pod_name"] == started[0]["name"] and row["pod_name"].endswith(
        "-ow-1day"
    )
    assert row["runpod_account_id"] == "account-AAAA"


def test_a_pod_whose_id_cannot_be_saved_is_terminated_at_once(monkeypatch):
    account = Account({"pod-1": "x"})
    manager, supabase, started = start(
        monkeypatch, account, lambda data: "pod_id" in data and ValueError("down")
    )
    assert len(started) == 1  # not one more for the next hardware type
    assert manager.hardware_registry.failures == []
    assert account.terminated == ["pod-1"]
    assert supabase.updates[-1][1] == {"status": "terminated"}


def test_if_that_fails_too_the_worker_stays_open(monkeypatch):
    account = Account({"pod-1": "x"})
    account.terminate_pod = lambda _id: (_ for _ in ()).throw(RuntimeError("down"))
    _, supabase, started = start(
        monkeypatch, account, lambda data: "pod_id" in data and ValueError("down")
    )
    assert len(started) == 1
    assert not [u for u in supabase.updates if u[1] == {"status": "terminated"}]


def test_an_expired_login_does_not_lose_the_pod_id(monkeypatch):
    errors = [expired_login()]
    manager, supabase, started = scaling_manager(monkeypatch, lambda _id: "token")
    supabase.fail_update = lambda data: "pod_id" in data and errors and errors.pop()
    manager._ow._refresh_jwt = lambda: None
    manager.scale_workers([], [pending_job("job-1", "nielsrolf/ow-vllm:v0.16.0")])
    assert len(started) == 1
    assert supabase.updates[-1][1]["pod_id"] == "pod-1"


def test_a_database_without_the_new_columns_still_works(monkeypatch):
    manager = make_manager()
    monkeypatch.setattr(org_manager_module, "runpod", Account({}))
    inserted = []

    class Table:
        def insert(self, row):
            def execute():
                if "pod_name" in row:
                    raise APIError({"code": "PGRST204", "message": "no such column"})
                inserted.append(row)

            return SimpleNamespace(execute=execute)

    manager._ow._supabase = SimpleNamespace(table=lambda _name: Table())
    manager.insert_worker({"id": "w1"}, "name-1")
    manager.insert_worker({"id": "w2"}, "name-2")
    assert inserted == [{"id": "w1"}, {"id": "w2"}]


def test_a_second_pod_of_a_retried_request_is_terminated_too(monkeypatch):
    account = Account({"pod-1": "org-1.5-ow-1day", "pod-2": "org-1.5-ow-1day"})
    _, terminated = clean_up(monkeypatch, account, pod_name="org-1.5-ow-1day")
    assert terminated == ["worker-1"] and account.terminated == ["pod-1", "pod-2"]


def test_a_new_key_of_the_same_account_is_no_alert(monkeypatch, caplog):
    monkeypatch.setattr(
        org_manager_module, "fetch_runpod_account_id", lambda _client: "account-1"
    )
    _, terminated = clean_up(monkeypatch, Account({}), runpod_account_id="account-1")
    assert terminated == ["worker-1"] and "ALERT" not in caplog.text


def test_a_missing_pod_is_not_given_up_while_the_account_is_unknown(monkeypatch):
    def down(_client):
        raise RuntimeError("down")

    monkeypatch.setattr(org_manager_module, "fetch_runpod_account_id", down)
    _, terminated = clean_up(monkeypatch, Account({}), runpod_account_id="account-1")
    assert terminated == []


def test_an_unreachable_pod_alerts_once_and_is_retried(monkeypatch, caplog):
    manager, _ = clean_up(monkeypatch, Account({}), runpod_account_id="account-BBBB")
    row = worker_row("shutdown", **REQUESTED, runpod_account_id="account-BBBB")
    assert manager.clean_up_workers([row]) == []
    assert caplog.text.count("ALERT") == 1
    assert manager.fetch_and_save_worker_logs.call_count == 1
    # The organization's key is put back to the account the pod is in.
    account = Account({"pod-1": "x"}, api_key=START_KEY)
    monkeypatch.setattr(org_manager_module, "runpod", account)
    assert manager.clean_up_workers([row]) == ["worker-1"]
    assert account.terminated == ["pod-1"] and not manager.unreachable_workers


def failing_start(monkeypatch, account):
    """RunPod creates the pod, but every create request ends in an error."""

    def start_worker(**kwargs):
        account.pods["lost"] = kwargs["name"]
        raise RuntimeError("timeout")

    manager, supabase, _ = scaling_manager(monkeypatch, lambda _id: "token")
    monkeypatch.setattr(org_manager_module, "runpod", account)
    monkeypatch.setattr(org_manager_module, "runpod_start_worker", start_worker)
    monkeypatch.setattr(org_manager_module, "list_pods", lambda c: c.get_pods())
    manager.scale_workers([], [pending_job("job-1", "nielsrolf/ow-vllm:v0.16.0")])
    return [u for u in supabase.updates if u[1] == {"status": "terminated"}]


def test_a_pod_whose_creation_answer_was_lost_is_terminated(monkeypatch):
    account = Account({"other": "someone-else"})
    assert failing_start(monkeypatch, account)
    assert account.terminated == ["lost"]


def test_the_worker_stays_open_if_that_cannot_be_checked(monkeypatch):
    account = Account({})
    account.get_pods = lambda: (_ for _ in ()).throw(RuntimeError("down"))
    assert not failing_start(monkeypatch, account)
