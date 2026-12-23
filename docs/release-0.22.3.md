# OpenWeights 0.22.3

The cluster manager no longer loses track of worker pods. In December 2026 four pods kept
running, and billing, for days after their worker was marked `terminated`.

- **Secrets that cannot be read.** A manager's login expires about once an hour. The manager
  then ran one cycle on the RunPod key it was started with, which could belong to another
  account. It now renews the login, else keeps the last secrets it read, else skips the cycle.
- **Pod not found.** The worker row stores the RunPod account the pod was started in. A pod
  that is missing from another account raises an `ALERT` in the manager's log, and its worker
  stays open, instead of counting as terminated.
- **Pod id not saved.** The pod's name is saved before the pod is created. Pods are also
  looked up by that name, which finds pods whose id was never saved, whose create request
  failed after RunPod had created them, or that a retried request created twice.

## Upgrade

1. Apply `supabase/migrations/20261222000000_worker_pod_identity.sql` with
   `supabase db push`. It adds two nullable columns to `worker` and is safe while older
   managers run. Without it the manager works as before and logs a warning.
2. Upgrade every cluster manager. The worker images do not change.

Run one manager per organization: managers hold no lock, and two of them start workers for
the same jobs.
