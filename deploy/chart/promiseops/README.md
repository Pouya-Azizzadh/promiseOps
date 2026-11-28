# promiseops chart

Deploys the PromiseOps API and an optional batch scoring CronJob. In prod, the staff-owned headless Service
`promiseops-metrics` (selector `app=promiseops`, port 8080) selects the API pods, which carry that label; the chart
does not create it. The chart also creates the Service `promiseops` (port 8080), the backend of the staff ingress for
the public host, and labels the API pods `promiseops.io/http: "true"` for the staff NetworkPolicy. Routing and failure
symptoms: [runbook §8](../../../reports/runbook.md#8-deploy-and-roll-back). The chart creates no namespace, RBAC, ingress, network policy, PodDisruptionBudget or ServiceAccount;
staff provide those.
Images are referenced by digest only (`repository@sha256:...`); rendering fails if `image.digest` is empty or malformed.

## Install and rollback

CI runs these through `ci/deploy.py` (see [runbook §8](../../../reports/runbook.md#8-deploy-and-roll-back)):

```sh
python ci/deploy.py --env staging --build build.json --dry-run   # server-side validation, creates nothing
python ci/deploy.py --env staging --build build.json             # helm upgrade --install --atomic --wait, then digest check
python ci/deploy.py --env prod --promote-from staging            # the digest staging runs, if this tree is staging's
python ci/deploy.py --env prod --rollback sha256:<digest>        # only a digest from this release's Helm history
```

The values files are `deploy/values-staging.yaml` (namespace `g01-staging`) and `deploy/values-prod.yaml` (`g01-prod`).
Release name `promiseops` gives Deployment and Service `promiseops-api`.
In prod, wait for an active scoring job to finish before a manual rollout (namespace budget).
Local check (the `chart-lint` job): `helm lint` and `helm template` for both values files with `--set image.digest=sha256:<64 hex>`, then `python ci/check_chart.py --staging rendered-staging.yaml --prod rendered-prod.yaml`.

## Values

| Value | Default | Meaning |
|---|---|---|
| `image.repository` | `registry.mlops.qbootcamp.ir/qbc13/g01/promiseops/app` | Image repository |
| `image.digest` | none (required) | `sha256:` + 64 hex |
| `image.pullPolicy` | `IfNotPresent` | |
| `serviceAccount.name` | empty | Runtime service account; omitted if empty |
| `imagePullSecret` | empty; staging/prod `registry-pull` | Registry-pull secret (staff-provided, `kubernetes.io/dockerconfigjson`) |
| `runtimeConfigSecret` | empty; staging/prod `runtime-config` | Staff secret loaded with `envFrom`: `MLFLOW_TRACKING_URI`, `PROMISEOPS_API_KEY`, `PROMISEOPS_DATABASE_URL` |
| `apiKeySecret.name/key` | empty | Optional override for `PROMISEOPS_API_KEY`; not needed with `runtime-config` |
| `databaseUrlSecret.name/key` | empty | Optional override for `PROMISEOPS_DATABASE_URL`; not needed with `runtime-config` |
| `asOf` | empty | `PROMISEOPS_AS_OF` (ISO timestamp with offset); empty means wall clock |
| `api.replicas` | 1 (in prod the HPA sets 2 to 3) | Deployment replicas; used only when the HPA is off (with the HPA on, `hpa.minReplicas` sets the floor and Helm upgrades do not reset the count) |
| `api.resources` | 250m/512Mi requests, 750m/768Mi limits | |
| `api.terminationGracePeriodSeconds`, `api.preStopSleepSeconds` | 45, 10 | Request draining |
| `api.tmpSizeLimit` | `256Mi` | emptyDir at `/tmp` (root filesystem is read-only) |
| `api.extraEnv` | `[]` | List of `{name, value}` appended to the API container env (not the CronJob); replaces a fixed entry of the same name. Only the drills in `ci/drill.py` set it (`PROMISEOPS_RELEASE_DIR`, `MLFLOW_TRACKING_URI`); a rollback restores the previous values |
| `service.port` | 80 | ClusterIP port, targets container port `http` (8080) |
| `ingressService.enabled/name/port` | true / `promiseops` / 8080 | Service that the staff ingress routes the public host to; selects the API pods |
| `sourceCommit` | empty | Source commit of the image; `ci/deploy.py` sets it so the release records which commit the digest came from |
| `hpa.enabled` | false (prod true) | HPA min 2, max 3, CPU 70%, scale-down window 120 s |
| `scoring.enabled` | false | CronJob `<release>-scoring` running `promiseops score` (on in prod, off in staging) |
| `scoring.schedule`, `scoring.command` | `0 3 * * *`, `["promiseops","score"]` | |
| `scoring.*` limits | Forbid overlap, deadline 300 s start, 1 retry, 1800 s active, TTL 86400 s, 3/3 history | |

## Platform rules

- The staff ValidatingAdmissionPolicy `promiseops-pods` rejects any pod with a projected service-account token. Every
  pod (chart, smoke, load and scoring Jobs) sets `automountServiceAccountToken: false`. Without it a Job creates no
  pod, and `kubectl get events` shows `FailedCreate ... Manually projected API tokens are forbidden`.

## Notes

- `serviceAccount.name`: CI cannot list service accounts, so the pods run with the namespace default until staff name one.
- `imagePullSecret` and `runtimeConfigSecret`: `registry-pull` and `runtime-config` exist in both namespaces.
- The `PROMISEOPS_API_KEY` in `runtime-config` is the key that the Prometheus job `g01-production` sends as `X-API-Key`.
- The image carries the model bundle at `/opt/promiseops/release` (copied from `release/`). Without a valid bundle the
  API reports not ready and `promiseops score` exits with code 3.
- Prod has no `spec.replicas` (the HPA owns it), so a first install starts one pod until the HPA raises it to 2.
- `scoring.command`: the default `promiseops score` scores orders released in the last 24 h. Prod runs
  `promiseops score --as-of data --window-hours 336`. It needs the same `runtime-config`
  secret and the bundle at `/opt/promiseops/release`.
- Helm history: `ci/deploy.py` passes `--history-max 10` and, before every upgrade or rollback, deletes the oldest
  release Secrets so that 8 remain. Each revision is a Secret and the namespaces allow 20 Secrets (two are staff's);
  see [runbook §8](../../../reports/runbook.md#8-deploy-and-roll-back).
