# OpenWeights 0.22.2

The cluster manager and CLI use [RunPod REST v2](https://docs.runpod.io/api-reference-v2/overview).
RunPod [announced the GraphQL shutdown for January 2027](https://www.runpod.io/blog/runpod-q3-2026-releases#platform-and-accounts).

Deploy `nielsrolf/ow-cluster:v0.22.2` or install `openweights==0.22.2` in the
manager environment. Both pin `runpod==2.5.0`. Upgrade the CLI used for
`ow deploy` and direct SSH launches as well. The managed Unsloth and vLLM
images stay at v0.16.0. No database changes or worker restarts are required.

## Configuration

- Allow HTTPS to `api.runpod.io` and check that each manager key can read the
  GPU catalog and billing balance and manage Pods. Prepaid accounts retain the
  low-credit pause. Postpaid accounts skip the balance threshold. If billing
  access is denied the manager logs a warning and relies on launch errors.
- Remove `OW_RUNPOD_SUPPORT_PUBLIC_IP`. The SDK rejects the old flag. Workers
  still expose 22/tcp and the CLI waits for a running Pod with direct SSH.
- Explicit `OW_RUNPOD_COUNTRY_CODE`, `OW_RUNPOD_MIN_UPLOAD` or
  `OW_RUNPOD_MIN_DOWNLOAD` values block launches because v2 cannot enforce
  them. Review these constraints before rollout. Use `OW_RUNPOD_DATA_CENTER_ID`
  for placement. There is no equivalent bandwidth filter.
- With `OW_RUNPOD_CLOUD_TYPE=ALL` the SDK omits the cloud field and v2 defaults
  to Secure Cloud. Set `COMMUNITY` explicitly if required.

## Verification

The SDK tests simulate HTTP responses for account credit checks, inventory,
new GPU and CPU Pods, direct SSH and termination. The balance and catalog
endpoints were also checked read-only against RunPod. After rollout verify a
small job starts, records the expected hourly cost, completes and has its
idle Pod cleaned up.
