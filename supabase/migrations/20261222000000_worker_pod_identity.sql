-- Which pod a worker was given, and in which RunPod account.
--
-- pod_name: the pod's unique name, saved before the pod is created. If the pod's id is
--   never saved, the cluster manager finds the pod by this name to terminate it.
-- runpod_key_last_four: the last four characters of the RunPod key the pod was started
--   with. If a pod is not found, the manager can tell "already gone" from "in another
--   RunPod account", where it would keep running and billing.
--
-- Safe while the old manager, dashboard and SDKs are running: both columns are new and
-- nullable. A new manager on a database without them works as before, with a warning.

ALTER TABLE public.worker ADD COLUMN IF NOT EXISTS pod_name text;
ALTER TABLE public.worker ADD COLUMN IF NOT EXISTS runpod_key_last_four text;

NOTIFY pgrst, 'reload schema';
