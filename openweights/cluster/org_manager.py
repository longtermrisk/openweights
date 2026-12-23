"""
Organization-specific cluster manager.
"""

import io
import logging
import os
import re
import signal
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import requests
import runpod
from postgrest.exceptions import APIError
from dotenv import load_dotenv
from runpod.api.rest import run_rest_request

from openweights.client import (
    _SUPABASE_ANON_KEY,
    _SUPABASE_URL,
    ApiTokenError,
    OpenWeights,
)
from openweights.client.decorators import supabase_retry
from openweights.client.jobs import JOB_SELECT, priority_sort_key, with_priority
from openweights.broker import HF_PREFIX, LITELLM_PREFIX, hf_stand_in_token
from openweights.secret_store import (
    MANAGED_SECRETS,
    SECRETS_STILL_PASSED_TO_WORKERS,
    ManagedSecretReader,
    last_four,
    secret_store_from_env,
)
from openweights.cluster.costs import terminate_worker_pod, worker_cost_fields
from openweights.cluster.runpod_credits import (
    RunpodCreditMonitor,
    fetch_runpod_balance,
)
from openweights.cluster.start_runpod import (
    HARDWARE_REGISTRY,
    is_spending_limit_error,
    normalize_hardware_type,
    parse_hardware_config,
    populate_hardware_config,
)
from openweights.cluster.start_runpod import start_worker as runpod_start_worker

# Load environment variables
load_dotenv()

# Constants
POLL_INTERVAL = 15
IDLE_THRESHOLD = 300
STARTUP_THRESHOLD = 600
UNRESPONSIVE_THRESHOLD = 120
MAX_WORKERS = os.environ.get("MAX_WORKERS", 8)

# Configure logging
logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# The first worker image that asks the manager for termination (by setting
# worker.termination_requested_at) instead of calling RunPod itself. Older official
# images were built to hold the organization's RunPod key; no worker gets that key,
# so jobs that name them are refused (unsupported_worker_image).
KEYLESS_WORKER_IMAGE_VERSION = (0, 16, 0)
# A worker's own OpenWeights token outlives the pod's TTL (24 hours for the pods the
# manager starts) by a margin; the database revokes it when the worker is terminated.
WORKER_TOKEN_LIFETIME_HOURS = 25
# After a worker token could not be created, wait this long before trying to start
# workers again: every attempt leaves a (terminated) worker row behind.
WORKER_TOKEN_RETRY_SECONDS = 60
# Organization credentials that never go into a worker's environment, whatever the
# image and whatever else fails: the RunPod key can terminate every pod of the
# account, and the organization's OpenWeights key is an admin of the organization.
NEVER_IN_WORKER_ENV = ("RUNPOD_API_KEY", "OPENWEIGHTS_API_KEY")
_OFFICIAL_IMAGE_VERSION = re.compile(
    r"(?:(?:index\.|registry-1\.)?docker\.io/)?nielsrolf/ow-[a-z0-9-]+:v(\d+)\.(\d+)(?:\.(\d+))?"
)


class WorkerTokenError(RuntimeError):
    """No token of its own could be created for a worker, so it must not be started."""


class SecretsUnavailableError(RuntimeError):
    """The organization's secrets could not be read, and never were by this process."""


def fetch_runpod_account_id(runpod_client) -> str:
    """The id of the RunPod account that the client's key belongs to.

    A restricted key may not read it. The end of the key stands in for the account
    then: another key of the same account looks like another account, which leads to an
    alert too many instead of a forgotten pod.
    """
    key = runpod_client.api_key
    try:
        return run_rest_request("GET", "/v2/account", api_key=key)["id"]
    except runpod.error.QueryError as e:
        if e.status_code != 403:
            raise
        return f"key-{last_four(key)}"


def list_pods(runpod_client) -> List[dict]:
    """Every pod of the account. runpod.get_pods() returns the first page only."""
    pods, params = [], {}
    while True:
        page = run_rest_request(
            "GET", "/v2/pods", api_key=runpod_client.api_key, params=params
        )
        pods += page["pods"]
        pagination = page.get("pagination") or {}
        if not (pagination.get("hasNextPage") and pagination.get("nextCursor")):
            return pods
        params = {"cursor": pagination["nextCursor"]}


def broker_url() -> str:
    """Where workers reach the credential broker; empty on a deployment without one."""
    return os.environ.get("OW_BROKER_URL", "").rstrip("/")


def unsupported_worker_image(image: Optional[str]) -> Optional[str]:
    """Why the manager refuses to start a worker from this image, or None if it does.

    Official images older than KEYLESS_WORKER_IMAGE_VERSION terminate their own pod
    with the organization's RunPod key, which the manager used to pass to them. Job
    authors choose the image, so that gave them the key. No worker gets it any more,
    and those images cannot end their pod without it (their TTL monitor cannot
    either), so a job that names one is failed with this message.

    Everything else is started, without the key: current official images, and custom
    images, which are assumed to be built on a current official image. (A custom
    image built on an old one fails to terminate itself, and the manager terminates
    its pod when the pings stop.)
    """
    match = _OFFICIAL_IMAGE_VERSION.match((image or "").strip())
    if not match:
        return None
    # Tags up to v0.11 have two parts (nielsrolf/ow-vllm:v0.11).
    if tuple(int(part or 0) for part in match.groups()) >= KEYLESS_WORKER_IMAGE_VERSION:
        return None
    minimum = "v" + ".".join(str(part) for part in KEYLESS_WORKER_IMAGE_VERSION)
    return (
        f"Worker image {image.strip()} is no longer supported: official OpenWeights "
        f"images older than {minimum} need the organization's RunPod API key, which "
        f"is not given to workers any more. Upgrade the openweights package "
        f"(pip install -U openweights) and submit the job again, or pass a "
        f"docker_image tagged {minimum} or newer."
    )


def format_cooldown_remaining(until: float, now: Optional[float] = None) -> str:
    """Format human-readable time remaining until epoch ``until``.

    Args:
        until: Unix timestamp (seconds) when the cooldown ends.
        now: Reference ``time.time()``; defaults to the current wall time.

    Returns:
        A short duration string such as ``42m15s`` or ``3h0m0s``.
    """
    t_now = time.time() if now is None else now
    rem = max(0.0, until - t_now)
    whole = int(rem)
    if whole >= 3600:
        h, r = divmod(whole, 3600)
        m, s = divmod(r, 60)
        return f"{h}h{m}m{s}s"
    if whole >= 60:
        m, s = divmod(whole, 60)
        return f"{m}m{s}s"
    if rem >= 1.0:
        return f"{whole}s"
    return f"{rem:.1f}s"


def determine_gpu_type(required_vram, allowed_hardware=None, runpod_client=None):
    """Determine the best GPU type and count for the required VRAM.

    Args:
        required_vram: Required VRAM in GB
        allowed_hardware: List of allowed hardware configurations (e.g. ['2x A100', '4x H100'])

    Returns:
        Tuple of (gpu_type, count)
    """
    candidates = HARDWARE_REGISTRY.get_candidate_hardware(
        required_vram,
        allowed_hardware,
        runpod_client=runpod_client,
    )
    if candidates:
        count, gpu = parse_hardware_config(candidates[0])
        return gpu, count
    raise ValueError(
        f"No suitable GPU configuration found for VRAM requirement {required_vram}"
    )


class OrganizationManager:
    def __init__(self):
        self._ow = OpenWeights()
        self.org_id = self._ow.organization_id
        print("org name", self._ow.org_name)
        self.shutdown_flag = False

        # Secrets kept outside the database, if the deployment has a secret store.
        store = secret_store_from_env()
        self.managed_secrets = ManagedSecretReader(store) if store else None

        # Set up RunPod client
        runpod.api_key = os.environ["RUNPOD_API_KEY"]
        self.hardware_registry = HARDWARE_REGISTRY
        # Reads runpod.api_key at call time: manage_cluster() sets it every cycle.
        self.credit_monitor = RunpodCreditMonitor(lambda: fetch_runpod_balance(runpod))
        populate_hardware_config(runpod, force=True)

        # Register signal handlers
        signal.signal(signal.SIGTERM, self.handle_shutdown)
        signal.signal(signal.SIGINT, self.handle_shutdown)

    @property
    def worker_env(self):
        secrets = self.get_secrets()
        # Remove SUPABASE_URL and SUPABASE_ANON_KEY from secrets if present
        # to avoid duplicate keyword argument error
        secrets.pop("SUPABASE_URL", None)
        secrets.pop("SUPABASE_ANON_KEY", None)
        return dict(
            SUPABASE_URL=_SUPABASE_URL,
            SUPABASE_ANON_KEY=_SUPABASE_ANON_KEY,
            **secrets,
        )

    # Set by get_secrets(): which secrets came from the secret store. Only those can
    # be served by the broker, which reads the store and nothing else.
    managed_secrets = None
    secrets_from_store = frozenset()
    # Set when a worker token could not be created: no worker is started before it.
    worker_token_retry_at = 0.0

    def create_worker_token(self, worker_id: str) -> str:
        """An OpenWeights token for one worker, to stand in for the organization's key.

        The token expires shortly after the pod's TTL and the database revokes it when
        the worker is marked terminated. It is not an organization admin: it cannot
        read settings or create tokens.

        Raises if there is no token (WorkerTokenError on a database that predates
        worker tokens, the database's own error otherwise). The caller must not start
        the worker then: there is no fallback to the organization's key.
        """
        expires_at = datetime.now(timezone.utc) + timedelta(
            hours=WORKER_TOKEN_LIFETIME_HOURS
        )
        params = {
            "org_id": self.org_id,
            "for_worker_id": worker_id,
            "expires_at": expires_at.isoformat(),
        }
        settings = self.broker_settings()
        attempts = [{**params, "broker_settings": settings}] if settings else []
        attempts.append(params)  # also what a database before broker settings takes
        for attempt in attempts:
            try:
                result = self._ow._supabase.rpc(
                    "create_worker_token", attempt
                ).execute()
            except APIError as error:
                if (
                    error.code != "PGRST202"
                ):  # function (with these arguments) not found
                    raise
                continue
            token = (result.data[0] if result.data else {}).get("token")
            if not token:
                raise WorkerTokenError("create_worker_token() returned no token")
            return token
        raise WorkerTokenError(
            "The database has no create_worker_token(); apply "
            "supabase/migrations/20261122000000_worker_tokens.sql"
        )

    def broker_settings(self) -> Optional[Dict[str, str]]:
        """What the broker needs to serve this organization's workers, or None.

        Written onto each worker token, which is where the broker reads it. Today:
        where the organization's LiteLLM proxy is, if its key is in the secret store.
        """
        if not broker_url():
            return None
        secrets = self.get_secrets()
        litellm_url = (secrets.get("LITELLM_BASE_URL") or "").strip().rstrip("/")
        if "LITELLM_API_KEY" in self.secrets_from_store and litellm_url.startswith(
            "https://"
        ):
            return {"litellm_base_url": litellm_url}
        return None

    def worker_env_for(self, worker_token: str) -> Dict[str, str]:
        """The environment of a new worker pod: the manager's, minus what is not for it.

        The same for every image, because the job's author chooses the image. Never
        in it: the RunPod key, which can terminate every pod of the account and which
        only the manager uses, and the organization's OpenWeights key. In place of
        the latter the worker gets ``worker_token``; without one there is no
        environment (WorkerTokenError) and so no worker.
        """
        if not worker_token:
            raise WorkerTokenError("A worker is not started without a token of its own")
        env = self.worker_env
        # Secrets a worker has no use for. (The one it still gets, the Hugging Face
        # token, is replaced by a stand-in below where there is a broker.)
        for name in (MANAGED_SECRETS - SECRETS_STILL_PASSED_TO_WORKERS) | set(
            NEVER_IN_WORKER_ENV
        ):
            env.pop(name, None)
        env["OPENWEIGHTS_API_KEY"] = worker_token
        broker = broker_url()
        if broker and "HF_TOKEN" in self.secrets_from_store:
            # The organization's Hugging Face token stays in the secret store.
            # The worker reaches the Hub through the broker, which accepts the
            # worker's own token and puts in the real one (openweights/broker).
            env["HF_TOKEN"] = hf_stand_in_token(worker_token)
            env["HF_ENDPOINT"] = broker + HF_PREFIX
        if broker and "LITELLM_API_KEY" in self.secrets_from_store:
            # Same for the organization's LiteLLM proxy. The broker forwards to
            # the address in the organization's LITELLM_BASE_URL setting, which
            # create_worker_token() wrote onto the worker's token.
            if env.get("LITELLM_BASE_URL", "").strip().startswith("https://"):
                env["LITELLM_API_KEY"] = worker_token
                env["LITELLM_BASE_URL"] = broker + LITELLM_PREFIX
        return env

    # The result of the last successful read_secrets(), for get_secrets().
    _last_secrets: Optional[Dict[str, str]] = None

    def get_secrets(self) -> Dict[str, str]:
        """The organization's secrets; if they cannot be read now, the last ones read.

        Never the environment this process was started with in place of a failed read:
        its RUNPOD_API_KEY can belong to another RunPod account than the saved one.
        Pods started with it are not found in the right account afterwards, and so
        are never terminated.
        """
        try:
            secrets = self.read_secrets()
        except Exception as e:
            if self._last_secrets is None:
                raise SecretsUnavailableError(
                    f"Could not read the organization's secrets: {e}"
                ) from e
            logger.warning(
                "Could not read the organization's secrets, keeping the last ones "
                "read: %s",
                e,
            )
            return dict(self._last_secrets)
        self._last_secrets = dict(secrets)
        return secrets

    @supabase_retry()
    def read_secrets(self) -> Dict[str, str]:
        """Read organization secrets: local environment, overridden by saved values.

        When running a self-managed cluster, secrets from the local environment
        are used as base values, and saved secrets (if any) override them.
        This allows users to run their own cluster without submitting secrets to the service.

        Errors are raised, not handled here: supabase_retry only sees raised ones, and
        it is what renews the login (JWT) that expires every hour.
        """
        # Start with local environment variables
        secrets = {}

        # Common secret keys that might be needed
        secret_keys = [
            "RUNPOD_API_KEY",
            "HF_TOKEN",
            "WANDB_API_KEY",
            "MAX_WORKERS",
            "OPENAI_API_KEY",
            "OPENWEIGHTS_API_KEY",
        ]

        # If custom env vars were provided via env file, add them to the list
        # This is communicated via the _OW_CUSTOM_ENV_VARS environment variable
        if "_OW_CUSTOM_ENV_VARS" in os.environ:
            custom_vars = os.environ["_OW_CUSTOM_ENV_VARS"].split(",")
            # Add custom vars to secret_keys, avoiding duplicates
            for var in custom_vars:
                if var and var not in secret_keys:
                    secret_keys.append(var)

        for key in secret_keys:
            if key in os.environ:
                secrets[key] = os.environ[key]

        # Override with database values if present
        result = (
            self._ow._supabase.table("organization_secrets")
            .select("name, value")
            .eq("organization_id", self.org_id)
            .execute()
        )
        for secret in result.data:
            secrets[secret["name"]] = secret["value"]

        if self.managed_secrets is not None:
            # The store wins over a row left from before the secret moved there.
            stored = self.managed_secrets.read(self._ow._supabase, self.org_id)
            secrets.update(stored)
            self.secrets_from_store = frozenset(stored)

        return secrets

    def handle_shutdown(self, _signum, _frame):
        """Handle shutdown signals gracefully."""
        logger.info(
            f"Received shutdown signal, cleaning up organization {self.org_id}..."
        )
        self.shutdown_flag = True

    @supabase_retry()
    def get_running_workers(self):
        """Get all active and starting workers for this organization."""
        return (
            self._ow._supabase.table("worker")
            .select("*")
            .eq("organization_id", self.org_id)
            .in_("status", ["active", "starting", "shutdown"])
            .execute()
            .data
        )

    @supabase_retry()
    def get_pending_jobs(self):
        """Get all pending jobs for this organization, in scheduling order:
        highest priority first, so that those jobs get workers first when the
        number of workers is limited."""
        jobs = (
            self._ow._supabase.table("jobs")
            .select(JOB_SELECT)
            .eq("organization_id", self.org_id)
            .eq("status", "pending")
            .execute()
            .data
        )
        return sorted((with_priority(job) for job in jobs), key=priority_sort_key)

    @supabase_retry()
    def get_idle_workers(self, running_workers):
        """Returns a list of idle workers."""
        idle_workers = []
        current_time = time.time()

        for worker in running_workers:
            # Skip if the worker is not a pod
            if not worker.get("pod_id"):
                continue
            # If the worker was started less than STARTUP_THRESHOLD minutes ago, skip it
            worker_created_at = datetime.fromisoformat(
                worker["created_at"].replace("Z", "+00:00")
            ).timestamp()
            if current_time - worker_created_at < STARTUP_THRESHOLD:
                continue

            # Find the latest run associated with the worker
            runs = (
                self._ow._supabase.table("runs")
                .select("*")
                .eq("worker_id", worker["id"])
                .execute()
                .data
            )
            if runs:
                # Sort by created_at to get the most recent run
                last_run = max(runs, key=lambda r: r["updated_at"])
                last_run_updated_at = datetime.fromisoformat(
                    last_run["updated_at"].replace("Z", "+00:00")
                ).timestamp()
                if (
                    last_run["status"] != "in_progress"
                    and current_time - last_run_updated_at > IDLE_THRESHOLD
                ):
                    idle_workers.append(worker)
            else:
                # If no runs found for this worker, consider it idle
                idle_workers.append(worker)

        return idle_workers

    @supabase_retry()
    def fetch_and_save_worker_logs(self, worker):
        """Fetch logs from a worker and save them to a file."""
        try:
            if not worker["pod_id"]:
                return None

            # Fetch logs from worker
            response = requests.get(
                f"https://{worker['pod_id']}-10101.proxy.runpod.net/logs"
            )
            if response.status_code != 200:
                logger.error(
                    f"Failed to fetch logs for worker {worker['id']}: HTTP {response.status_code}"
                )
                return None

            # Save logs to a file using OpenWeights client
            logs = response.text
            file_id = self._ow.files.create(
                file=io.BytesIO(logs.encode("utf-8")), purpose="logs"
            )

            # Update worker record with logfile ID
            self._ow._supabase.table("worker").update({"logfile": file_id}).eq(
                "id", worker["id"]
            ).execute()

            return file_id
        except Exception as e:
            logger.error(f"Error saving logs for worker {worker['id']}: {e}")
            return None

    def termination_reason(self, worker, now: Optional[datetime] = None):
        """Why this worker's pod must be terminated now, or None if it must not.

        Two cases: the worker asked for it (termination_requested_at, set by a worker
        that has shut down or whose TTL expired), or it stopped pinging. The second
        also covers every worker that dies without asking: a crashed or killed
        process, a pod that never came up, and workers from images that still set
        only status='shutdown'.
        """
        if worker.get("termination_requested_at"):
            return "worker requested termination"

        now = now or datetime.now(timezone.utc)
        try:
            last_ping = datetime.fromisoformat(
                worker["ping"].replace("Z", "+00:00")
            ).astimezone(timezone.utc)
            time_since_ping = (now - last_ping).total_seconds()
        except Exception:
            # If parsing ping time fails, treat worker as unresponsive
            return "no valid ping"
        # Fresh pods can spend several minutes pulling large images before
        # the worker process starts pinging. Reuse STARTUP_THRESHOLD here
        # so cold boots are not killed as "unresponsive" prematurely.
        threshold = (
            STARTUP_THRESHOLD
            if worker["status"] == "starting"
            else UNRESPONSIVE_THRESHOLD
        )
        if time_since_ping > threshold:
            return f"no ping for {int(time_since_ping)} seconds"
        return None

    def terminate_worker(self, worker, reason: str) -> bool:
        """Revert the worker's running jobs, terminate its pod and mark it terminated.

        Returns False if the pod could not be terminated; the worker then stays in
        its current state (and keeps accruing cost) and is retried next cycle.
        """
        logger.info(f"Terminating worker {worker['id']}: {reason}")

        # Save worker logs before termination. A worker that asked for termination
        # has usually uploaded its own log already.
        # Not again for a pod that an earlier cycle could not reach.
        if worker["id"] not in self.unreachable_workers and not (
            worker.get("termination_requested_at") and worker.get("logfile")
        ):
            self.fetch_and_save_worker_logs(worker)

        # 1) Find any runs currently 'in_progress' for this worker.
        runs = (
            self._ow._supabase.table("runs")
            .select("*")
            .eq("worker_id", worker["id"])
            .eq("status", "in_progress")
            .execute()
            .data
        )

        # 2) For each run, set run to 'failed', and revert the job to 'pending'
        #    *only if* it's still in_progress for THIS worker.
        for run in runs:
            self._ow._supabase.table("runs").update({"status": "failed"}).eq(
                "id", run["id"]
            ).execute()

            try:
                self._ow._supabase.rpc(
                    "update_job_status_if_in_progress",
                    {
                        "_job_id": run["job_id"],
                        "_new_status": "pending",  # Must be valid enum label
                        "_worker_id": worker["id"],
                        "_job_outputs": None,
                        "_job_script": None,
                    },
                ).execute()
            except Exception as e:
                logger.error(f"Error reverting job {run['job_id']} to pending: {e}")

        # 3) If this worker has a RunPod pod, terminate it
        try:
            if not self.terminate_pods_of(worker):
                return False
        except Exception as e:
            logger.error(f"Failed to terminate the pod of worker {worker['id']}: {e}")
            return False  # Keep accruing cost and retry termination next cycle.

        # 4) Finally, mark the worker as 'terminated' in the DB
        self._ow._supabase.table("worker").update({"status": "terminated"}).eq(
            "id", worker["id"]
        ).execute()
        return True

    # The account id of every RunPod key used so far.
    _account_ids: Dict[str, str] = {}

    def current_runpod_account(self) -> Optional[str]:
        """The id of the RunPod account in use, or None if it cannot be read.

        The account, not the key: a key may be replaced by another one of the same
        account, and the pods are still found then.
        """
        key = getattr(runpod, "api_key", None)
        if not isinstance(key, str):
            return None
        if key not in self._account_ids:
            try:
                account = fetch_runpod_account_id(runpod)
            except Exception as e:
                logger.warning("Could not read the id of the RunPod account: %s", e)
                return None
            self._account_ids = {**self._account_ids, key: account}
        return self._account_ids[key]

    # Workers whose pod is in a RunPod account the current key does not reach. They do
    # not count against MAX_WORKERS, which would block the organization's jobs.
    unreachable_workers = frozenset()

    def pods_named(self, pod_name: str) -> List[str]:
        """Ids of the account's pods with exactly this name.

        A pod's name is unique to its worker and saved before the pod is created. Only
        an exact match counts: the account is shared with other organizations.
        """
        pods = list_pods(runpod)
        if pods and not any(pod.get("name") for pod in pods):
            raise RuntimeError("RunPod listed the pods without their names")
        return [pod["id"] for pod in pods if pod.get("name") == pod_name]

    def terminate_pods_of(self, worker) -> bool:
        """Terminate the worker's pods. False if one must be somewhere we cannot see.

        Pods are looked up by name as well as by the saved id: the id may never have
        been saved, and a retried create request can leave a second pod behind.

        "Not found" only means that the pod is gone if we look in the account it was
        started in. In another account it keeps running and billing, so the worker is
        not marked terminated then, and is retried with every cycle.
        """
        pod_id, pod_name = worker.get("pod_id"), worker.get("pod_name")
        if not pod_id and not pod_name:
            logger.warning(
                "Worker %s has neither a pod id nor a pod name; if a pod was started "
                "for it, it has to be found and terminated by hand",
                worker["id"],
            )
            return True

        found = False
        if pod_id:
            logger.info(f"Terminating pod {pod_id}")
            found = terminate_worker_pod(pod_id, runpod)
        if pod_name:
            for other in self.pods_named(pod_name):
                if other != pod_id:
                    logger.warning(
                        "Terminating pod %s of worker %s, found by its name",
                        other,
                        worker["id"],
                    )
                    found = terminate_worker_pod(other, runpod) or found
        if found:
            self.unreachable_workers = self.unreachable_workers - {worker["id"]}
            return True

        started_in = worker.get("runpod_account_id")
        current = self.current_runpod_account()
        if started_in and not current:
            raise RuntimeError(
                f"Pod {pod_id or pod_name} is not found, and the RunPod account in use "
                "cannot be compared with the one it was started in"
            )
        if started_in and started_in != current:
            if worker["id"] not in self.unreachable_workers:  # once, not every cycle
                logger.error(
                    "ALERT: pod %s of worker %s was started in the RunPod account %s "
                    "and is not found in the current one, %s. It may still be running "
                    "and billing there. Terminate it there, then set the worker's "
                    "status to 'terminated'.",
                    pod_id or pod_name,
                    worker["id"],
                    started_in,
                    current,
                )
            self.unreachable_workers = self.unreachable_workers | {worker["id"]}
            return False
        self.unreachable_workers = self.unreachable_workers - {worker["id"]}
        logger.info(
            "Pod %s of worker %s was not found; it is already gone",
            pod_id or pod_name,
            worker["id"],
        )
        return True

    # False once the database turned out not to have the columns of
    # supabase/migrations/20261222000000_worker_pod_identity.sql.
    pod_identity_columns = True

    def insert_worker(self, row, pod_name: str) -> None:
        """Insert a worker row that says which pod it is about to get, and where.

        This is saved before the pod is created, so that the pod can be found and
        terminated even if its id is never saved.
        """
        table = self._ow._supabase.table("worker")
        if self.pod_identity_columns:
            identity = {
                "pod_name": pod_name,
                "runpod_account_id": self.current_runpod_account(),
            }
            try:
                table.insert({**row, **identity}).execute()
                return
            except APIError as error:
                # PGRST204: column not in PostgREST's schema cache; 42703: undefined.
                if error.code not in ("PGRST204", "42703"):
                    raise
            self.pod_identity_columns = False
            logger.warning(
                "The worker table has no pod_name and runpod_account_id; apply "
                "supabase/migrations/20261222000000_worker_pod_identity.sql. Until "
                "then a pod whose id is not saved cannot be found again."
            )
        self._ow._supabase.table("worker").insert(row).execute()

    @supabase_retry()
    def save_worker_pod(self, worker_id: str, fields) -> None:
        """Save a new pod's id and price on its worker's row."""
        self._ow._supabase.table("worker").update(fields).eq("id", worker_id).execute()

    @supabase_retry()
    def close_worker_without_pod(self, worker_id: str, pod_name: Optional[str]) -> None:
        """Mark a worker terminated for which no pod could be started.

        RunPod may have created the pod although the request failed (a timeout, a lost
        answer), so a pod named ``pod_name`` is terminated first. If that cannot
        be checked now, the worker stays open: it never pings, so clean_up_workers
        tries again after STARTUP_THRESHOLD.
        """
        try:
            for pod_id in self.pods_named(pod_name) if pod_name else []:
                logger.warning(
                    "Terminating pod %s of worker %s: it was created although RunPod "
                    "answered with an error",
                    pod_id,
                    worker_id,
                )
                terminate_worker_pod(pod_id, runpod)
        except Exception as e:
            logger.error(
                "Could not check whether worker %s has a pod, trying again later: %s",
                worker_id,
                e,
            )
            return
        self._ow._supabase.table("worker").update({"status": "terminated"}).eq(
            "id", worker_id
        ).execute()

    @supabase_retry()
    def clean_up_workers(self, workers):
        """Terminate the pods of workers that asked for it or stopped pinging.

        Workers hold no RunPod key, so this is the only place where worker pods are
        terminated.
        Returns the ids of the workers that are now terminated.
        """
        terminated = []
        for worker in workers:
            if not self.termination_reason(worker):
                continue
            # `workers` was read at the start of the cycle, and starting pods in
            # between can take minutes (every failed RunPod attempt costs about ten
            # seconds). Judged by that list, every healthy worker "has not pinged"
            # for as long as the cycle took: on 2026-11-25 this terminated all 47
            # workers of one organization at once, three times in two hours. So the
            # decision is made on the worker's row as it is now.
            current = self.get_worker(worker["id"])
            if current is not None:
                if current.get("status") == "terminated":
                    continue
                worker = current
            reason = self.termination_reason(worker)
            if reason and self.terminate_worker(worker, reason):
                terminated.append(worker["id"])
        return terminated

    def get_worker(self, worker_id):
        """The worker's row as it is now, or None if it has none (any more)."""
        rows = (
            self._ow._supabase.table("worker")
            .select("*")
            .eq("id", worker_id)
            .execute()
            .data
        )
        return rows[0] if rows else None

    def normalize_allowed_hardware(self, pending_jobs):
        """Rewrite allowed_hardware aliases to canonical names; fail jobs with unknown GPUs.

        Jobs can reach the queue without going through the client's validation (older
        clients, direct inserts). An unknown hardware string would otherwise crash
        provisioning and put perfectly fine GPU types on a failure cooldown, and a
        worker would never match an alias like '1x A100 80GB' against its '1x A100'.
        """
        valid_jobs = []
        for job in pending_jobs:
            allowed_hardware = job.get("allowed_hardware")
            if not allowed_hardware:
                valid_jobs.append(job)
                continue
            try:
                normalized = [normalize_hardware_type(hw) for hw in allowed_hardware]
            except ValueError as e:
                logger.error("Failing job %s: %s", job["id"], e)
                self._ow._supabase.table("jobs").update(
                    {"status": "failed", "outputs": {"error": str(e)}}
                ).eq("id", job["id"]).eq("status", "pending").execute()
                continue
            if normalized != allowed_hardware:
                logger.info(
                    "Normalizing allowed_hardware of job %s: %s -> %s",
                    job["id"],
                    allowed_hardware,
                    normalized,
                )
                self._ow._supabase.table("jobs").update(
                    {"allowed_hardware": normalized}
                ).eq("id", job["id"]).execute()
                job["allowed_hardware"] = normalized
            valid_jobs.append(job)
        return valid_jobs

    def reject_unsupported_images(self, pending_jobs):
        """Fail pending jobs whose worker image the manager does not start.

        See unsupported_worker_image(). The reason goes into the job's outputs, where
        the client and the dashboard show it. Returns the jobs that remain.
        """
        supported_jobs = []
        for job in pending_jobs:
            reason = unsupported_worker_image(job.get("docker_image"))
            if reason is None:
                supported_jobs.append(job)
                continue
            logger.error("Failing job %s: %s", job["id"], reason)
            self._ow._supabase.table("jobs").update(
                {"status": "failed", "outputs": {"error": reason}}
            ).eq("id", job["id"]).eq("status", "pending").execute()
        return supported_jobs

    def group_jobs_by_hardware_requirements(self, pending_jobs):
        """Group jobs by their hardware requirements."""
        job_groups = {}

        for job in pending_jobs:
            # Create a key based on allowed_hardware
            if job["allowed_hardware"]:
                # Sort the allowed hardware to ensure consistent grouping
                key = tuple(sorted(job["allowed_hardware"]))
            else:
                # Jobs with no hardware requirements can run on any hardware
                key = None

            if key not in job_groups:
                job_groups[key] = []

            job_groups[key].append(job)

        return job_groups

    @supabase_retry()
    def scale_workers(self, running_workers, pending_jobs):
        """Scale workers according to pending jobs and limits."""
        # Skip provisioning entirely if we're in a spending-limit pause
        if self.hardware_registry.is_spending_limit_paused():
            pause_until = self.hardware_registry.spending_limit_pause_until()
            remaining = int(pause_until - time.time())
            logger.warning(
                "Provisioning paused due to spending limit — %d s remaining. "
                "Jobs will stay pending.",
                max(remaining, 0),
            )
            return

        # Nor while the RunPod account cannot pay for a pod. Checked before any
        # start, so that refusals for lack of credits never reach the per-GPU
        # failure cooldowns.
        if not self.credit_monitor.can_provision():
            logger.warning(self.credit_monitor.status_line())
            return

        # Workers are not started without a token of their own. After a failure to
        # create one, wait before the next attempt.
        if time.time() < self.worker_token_retry_at:
            logger.warning(
                "Not starting workers: no worker token could be created. "
                "Retrying in %d s; jobs stay pending.",
                int(self.worker_token_retry_at - time.time()) + 1,
            )
            return

        # Group active workers by docker image
        print("@@@@ Scaling workers")
        running_workers_by_image = {}
        for worker in running_workers:
            image = worker["docker_image"]
            if image not in running_workers_by_image:
                running_workers_by_image[image] = []
            running_workers_by_image[image].append(worker)

        # Group pending jobs by docker image
        pending_jobs_by_image = {}
        for job in pending_jobs:
            image = job["docker_image"]
            if image not in pending_jobs_by_image:
                pending_jobs_by_image[image] = []
            pending_jobs_by_image[image].append(job)

        # Process each docker image type separately
        for docker_image, image_pending_jobs in pending_jobs_by_image.items():
            if unsupported_worker_image(docker_image):
                # manage_cluster() has failed these jobs already; this is for callers
                # that pass jobs it has not seen.
                logger.error("Not starting a worker from image %s", docker_image)
                continue
            active_count = len(running_workers_by_image.get(docker_image, []))
            starting_count = len(
                [
                    w
                    for w in running_workers
                    if w["status"] == "starting" and w["docker_image"] == docker_image
                ]
            )

            if len(image_pending_jobs) > 0:
                available_slots = MAX_WORKERS - len(running_workers)
                print(
                    f"available slots: {MAX_WORKERS - len(running_workers)}, MAX_WORKERS: {MAX_WORKERS}, running: {len(running_workers)}, active: {active_count}, starting: {starting_count}, pending jobs for image {docker_image}: {len(image_pending_jobs)}"
                )

                # Group jobs by hardware requirements
                job_groups = self.group_jobs_by_hardware_requirements(
                    image_pending_jobs
                )

                # Process each hardware group separately
                for hardware_key, hardware_jobs in job_groups.items():
                    # Calculate how many workers to start for this hardware group
                    group_num_to_start = min(
                        len(hardware_jobs) - starting_count, available_slots
                    )

                    if group_num_to_start <= 0:
                        continue

                    logging.info(
                        f"Available slots: {available_slots} | Pending jobs for hardware {hardware_key}: {len(hardware_jobs)} | Starting: {starting_count}"
                    )
                    logging.info(
                        f"=> Starting {group_num_to_start} workers for hardware {hardware_key}"
                    )

                    # Sort jobs by VRAM requirement descending
                    hardware_jobs.sort(
                        key=lambda job: job["requires_vram_gb"] or 0, reverse=True
                    )

                    # Split jobs for each worker
                    jobs_batches = [
                        hardware_jobs[i::group_num_to_start]
                        for i in range(group_num_to_start)
                    ]

                    for jobs_batch in jobs_batches:
                        max_vram_required = max(
                            job["requires_vram_gb"] or 0 for job in jobs_batch
                        )
                        try:
                            allowed_hardware = jobs_batch[0]["allowed_hardware"]
                            candidate_hardware = (
                                self.hardware_registry.get_candidate_hardware(
                                    max_vram_required,
                                    allowed_hardware,
                                    runpod_client=runpod,
                                )
                            )
                            if not candidate_hardware:
                                if allowed_hardware:
                                    cooldowns = self.hardware_registry.get_active_cooldown_end_times(
                                        allowed_hardware
                                    )
                                    now_ts = time.time()
                                    ladder_min = "→".join(
                                        str(s // 60)
                                        for s in self.hardware_registry.cooldown_ladder_seconds
                                    )
                                    sched = ", ".join(
                                        f"{hw} escalation_level="
                                        f"{self.hardware_registry.get_cooldown_escalation_level(hw)} "
                                        f"~{format_cooldown_remaining(ts, now_ts)} left (until "
                                        f"{datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()})"
                                        for hw, ts in sorted(cooldowns.items())
                                    )
                                    logger.warning(
                                        "Cannot start worker batch: every allowed_hardware "
                                        "type is on provisioning failure cooldown "
                                        "(failure_threshold=%s, cooldown_ladder_min=%s). Active cooldowns: "
                                        "%s | image=%s requires_vram_gb=%s allowed_hardware=%s",
                                        self.hardware_registry.failure_threshold,
                                        ladder_min,
                                        sched
                                        or "(no active cooldown rows; possible race)",
                                        docker_image,
                                        max_vram_required,
                                        allowed_hardware,
                                    )
                                else:
                                    logger.warning(
                                        "Cannot start worker batch: no RunPod hardware "
                                        "candidates for VRAM autoselect (requires_vram_gb=%s, "
                                        "image=%s). Check RunPod catalog vs VERIFIED_GPUs.",
                                        max_vram_required,
                                        docker_image,
                                    )
                                continue

                            worker_id = f"{self.org_id}-{uuid.uuid4().hex[:8]}"
                            pod_name = f"{self._ow.org_name}-{time.time()}-ow-1day"
                            worker_created = False
                            worker_token = None
                            pod = None
                            last_error = None
                            token_error = None
                            out_of_credits = False

                            for hardware_type in candidate_hardware:
                                count, gpu = parse_hardware_config(hardware_type)
                                worker_insert_data = {
                                    "status": "starting",
                                    "ping": datetime.now(timezone.utc).isoformat(),
                                    "vram_gb": 0,
                                    "gpu_type": gpu,
                                    "gpu_count": count,
                                    "hardware_type": hardware_type,
                                    "docker_image": docker_image,
                                    "id": worker_id,
                                    "organization_id": self.org_id,
                                    "pod_id": None,
                                }
                                worker_update_data = {
                                    key: value
                                    for key, value in worker_insert_data.items()
                                    if key not in {"id", "organization_id"}
                                }

                                logger.info(
                                    "Starting a new worker - VRAM: %s, Hardware: %s, Image: %s",
                                    max_vram_required,
                                    hardware_type,
                                    docker_image,
                                )

                                if not worker_created:
                                    self.insert_worker(worker_insert_data, pod_name)
                                    worker_created = True
                                else:
                                    self._ow._supabase.table("worker").update(
                                        worker_update_data
                                    ).eq("id", worker_id).execute()

                                # Outside the try below: an error here says nothing
                                # about this hardware type. Without a token the pod
                                # is not started; the organization's key is never
                                # passed in its place.
                                if worker_token is None:
                                    try:
                                        worker_token = self.create_worker_token(
                                            worker_id
                                        )
                                    except Exception as e:
                                        token_error = e
                                        self.worker_token_retry_at = (
                                            time.time() + WORKER_TOKEN_RETRY_SECONDS
                                        )
                                        break

                                try:
                                    billing_started_at = datetime.now(
                                        timezone.utc
                                    ).isoformat()
                                    pod = runpod_start_worker(
                                        gpu=gpu,
                                        count=count,
                                        worker_id=worker_id,
                                        image=docker_image,
                                        env=self.worker_env_for(worker_token),
                                        name=pod_name,
                                        runpod_client=runpod,
                                    )
                                    if pod.get("cost") is None:
                                        try:
                                            details = runpod.get_pod(pod["id"])
                                            pod["cost"] = (details or {}).get("cost")
                                        except Exception as price_error:
                                            logger.warning(
                                                "Pod price unavailable; using hardware estimate: %s",
                                                price_error,
                                            )
                                    self.hardware_registry.record_success(hardware_type)
                                    self.credit_monitor.record_success()
                                    try:
                                        self.save_worker_pod(
                                            worker_id,
                                            worker_cost_fields(
                                                pod, gpu, count, billing_started_at
                                            ),
                                        )
                                    except Exception as save_error:
                                        # Not a failure of this hardware type, and
                                        # trying the next one would start a second
                                        # pod. A pod whose id is not saved is hard to
                                        # terminate later, so do it now.
                                        last_error = save_error
                                        logger.error(
                                            "Could not save pod %s of worker %s, "
                                            "terminating it: %s",
                                            pod["id"],
                                            worker_id,
                                            save_error,
                                        )
                                        try:
                                            terminate_worker_pod(pod["id"], runpod)
                                            pod = None
                                        except Exception as e:
                                            # The worker row stays open, so that the
                                            # pod is found by name once the worker
                                            # stops pinging or asks for termination.
                                            logger.error(
                                                "Could not terminate pod %s either: %s",
                                                pod["id"],
                                                e,
                                            )
                                    break
                                except Exception as e:
                                    last_error = e
                                    # An account without credits is refused on
                                    # every GPU type: not a failure of this one,
                                    # and no reason to try the others.
                                    if self.credit_monitor.record_failure(
                                        hardware_type, e
                                    ):
                                        out_of_credits = True
                                        break
                                    cooldown_applied = (
                                        self.hardware_registry.record_failure(
                                            hardware_type, e
                                        )
                                    )

                                    # Spending-limit errors are account-wide —
                                    # stop trying other hardware types immediately.
                                    if is_spending_limit_error(e):
                                        logger.warning(
                                            "Spending limit hit while starting %s: %s. "
                                            "Pausing all provisioning.",
                                            hardware_type,
                                            e,
                                        )
                                        break

                                    cooldown_until = (
                                        self.hardware_registry.get_cooldown_info(
                                            hardware_type
                                        )
                                    )
                                    if cooldown_applied and cooldown_until is not None:
                                        logger.error(
                                            "Failed to start worker on %s; cooling down "
                                            "~%s remaining until %s (UTC), "
                                            "escalation_level=%s: %s",
                                            hardware_type,
                                            format_cooldown_remaining(cooldown_until),
                                            datetime.fromtimestamp(
                                                cooldown_until, timezone.utc
                                            ).isoformat(),
                                            self.hardware_registry.get_cooldown_escalation_level(
                                                hardware_type
                                            ),
                                            e,
                                        )
                                    else:
                                        logger.error(
                                            "Failed to start worker on %s: %s",
                                            hardware_type,
                                            e,
                                        )

                            if pod is None and worker_created:
                                self.close_worker_without_pod(
                                    worker_id,
                                    # Without a create request there is no pod.
                                    pod_name if last_error is not None else None,
                                )
                                if last_error is not None:
                                    logger.error(
                                        "Exhausted hardware candidates for image %s, VRAM %s: %s",
                                        docker_image,
                                        max_vram_required,
                                        last_error,
                                    )
                            if out_of_credits:
                                # Account-wide: the remaining batches would be
                                # refused as well. Jobs stay pending.
                                return
                            if token_error is not None:
                                # Not specific to this batch: stop for now. The
                                # jobs stay pending and get a worker once a token
                                # can be created.
                                logger.error(
                                    "Could not create a token for worker %s, so it "
                                    "was not started (workers never get the "
                                    "organization's API key). Jobs stay pending; "
                                    "retrying in %d s: %s",
                                    worker_id,
                                    WORKER_TOKEN_RETRY_SECONDS,
                                    token_error,
                                )
                                return
                        except Exception as e:
                            traceback.print_exc()
                            logger.error(
                                f"Failed to start worker for VRAM {max_vram_required} and image {docker_image}: {e}"
                            )
                            continue

    @supabase_retry()
    def set_shutdown_flags(self, idle_workers):
        for idle_worker in idle_workers:
            logger.info(f"Setting shutdown flag for idle worker: {idle_worker['id']}")
            try:
                # Save logs before marking for shutdown
                self.fetch_and_save_worker_logs(idle_worker)
                self._ow._supabase.table("worker").update({"status": "shutdown"}).eq(
                    "id", idle_worker["id"]
                ).execute()
            except Exception as e:
                logger.error(
                    f"Failed to set shutdown flag for worker {idle_worker['id']}: {e}"
                )

    @supabase_retry()
    def enforce_spending_limits(self):
        return self._ow._supabase.rpc(
            "enforce_spending_limits", {"org_id": self.org_id}
        ).execute()

    def manage_cluster(self):
        """Main loop for managing the organization's cluster."""
        logger.info(f"Starting cluster management for organization {self.org_id}")

        global MAX_WORKERS

        while not self.shutdown_flag:
            try:
                worker_env = self.worker_env
            except SecretsUnavailableError as e:
                logger.error("%s. Doing nothing until they can be read.", e)
                time.sleep(POLL_INTERVAL)
                continue
            MAX_WORKERS = int(worker_env.get("MAX_WORKERS", MAX_WORKERS))
            runpod.api_key = worker_env["RUNPOD_API_KEY"]
            # try:
            # Get active workers and pending jobs
            self.enforce_spending_limits()
            running_workers = self.get_running_workers()
            pending_jobs = self.normalize_allowed_hardware(
                self.reject_unsupported_images(self.get_pending_jobs())
            )

            # Log status
            status_counts: dict[str, int] = {}
            for w in running_workers:
                status_counts[w["status"]] = status_counts.get(w["status"], 0) + 1
            status_breakdown = (
                ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items()))
                or "none"
            )
            logger.info(
                f"[org={self._ow.org_name} ({self.org_id})] "
                f"workers: {len(running_workers)}/{MAX_WORKERS} ({status_breakdown}), "
                f"pending jobs: {len(pending_jobs)}"
            )
            # Scale workers if needed
            if pending_jobs:
                self.scale_workers(
                    [
                        w
                        for w in running_workers
                        if w["id"] not in self.unreachable_workers
                    ],
                    pending_jobs,
                )

            # Terminate workers that asked for it or stopped pinging
            terminated = self.clean_up_workers(running_workers)

            # Handle idle workers
            active_and_starting_workers = [
                w
                for w in running_workers
                if w["status"] in ["active", "starting"] and w["id"] not in terminated
            ]
            idle_workers = self.get_idle_workers(active_and_starting_workers)
            self.set_shutdown_flags(idle_workers)

            time.sleep(POLL_INTERVAL)

        logger.info(f"Shutting down cluster management for organization {self.org_id}")


API_TOKEN_RETRY_INTERVAL_S = 60


def main():
    """Run the org manager, surviving API-token rejections.

    If ``OPENWEIGHTS_API_KEY`` is rejected by the server (expired / revoked /
    invalid), we don't crash the process:

    * During construction (no manager yet), we retry building the
      ``OrganizationManager`` after a backoff.
    * After construction, ``manage_cluster`` absorbs the error in-place
      without rebuilding the manager.
    """
    org_id = os.environ.get("ORGANIZATION_ID", "<unknown>")
    while True:
        try:
            manager = OrganizationManager()
        except ApiTokenError as exc:
            logger.warning(
                "OPENWEIGHTS_API_KEY rejected for org %s during startup: %s. "
                "Rotate the token or clear api_tokens.expires_at. "
                "Retrying in %ds.",
                org_id,
                exc,
                API_TOKEN_RETRY_INTERVAL_S,
            )
            time.sleep(API_TOKEN_RETRY_INTERVAL_S)
            continue
        manager.manage_cluster()
        return


if __name__ == "__main__":
    main()
