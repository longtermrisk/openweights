-- Which pod a worker was given, and in which RunPod account.
--
-- pod_name: the pod's unique name, saved before the pod is created. If the pod's id is
--   never saved, the cluster manager finds the pod by this name to terminate it.
-- runpod_account_id: the RunPod account the pod was started in (key-<last four characters
--   of the key> if the key may not read its account). If a pod is not found, the manager
--   can tell "already gone" from "in another account", where it would keep billing.
--
-- Safe while the old manager, dashboard and SDKs are running: both columns are new and
-- nullable. A new manager on a database without them works as before, with a warning.

ALTER TABLE public.worker ADD COLUMN IF NOT EXISTS pod_name text;
ALTER TABLE public.worker ADD COLUMN IF NOT EXISTS runpod_account_id text;

NOTIFY pgrst, 'reload schema';
