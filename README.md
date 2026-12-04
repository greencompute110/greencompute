# greencompute

Shared developer-facing code for the Green Compute subnet:

- [`protocol/`](protocol) — cross-service pydantic models, enums, signing helpers, rate constants. Imported by `greencompute-api`, `greencompute-node`, and `greencompute-ui` (via TS mirror).
- [`sdk/`](sdk) — Python client and CLI (`greencompute ...`) for programmatic access to the gateway.
- [`examples/`](examples) — SDK example workloads.
- [`tests/`](tests) — protocol + SDK tests.

## protocol (what lives here)

| Module | Contents |
|---|---|
| `models.py` | `WorkloadSpec`, `DeploymentRecord`, `LeaseAssignment`, `NodeCapability`, `ProbeChallenge`/`Result`, `ScoreCard`, `WeightSnapshot`, `ChainWeightCommit`, `AuditReport`, `ModelCatalogEntry`, `CatalogSubmission`, `FluxState`/`RebalanceEvent`, `ChatCompletion{Request,Response,Message,Choice,Usage}`, billing models, ... |
| `enums.py` | `WorkloadKind` (inference/pod/vm), `DeploymentState` (lowercase values), `SecurityTier`, `GpuAllocationMode`, `FluxDecision` |
| `auth.py` | sr25519 hotkey / HMAC request signing (`sign_payload_hotkey`, `verify_payload_hotkey`) with replay protection. Hotkey mode needs `substrate-interface` installed (pip install substrate-interface); it is not a dependency of this package. |
| `http_client.py` | `ControlPlaneHTTPClient` — signed HTTP client used by the miner node-agent to talk to the control-plane |
| `billing_rates.py` | Canonical per-GPU hourly rates + `inference_cost_cents(prompt, completion, model)` shared between gateway pricing and UI estimates |
| `ssh_host_keys.py` | Parses and cleans pod SSH host public keys |

Everything the validator, gateway, control-plane, and miner node-agent rely on as a shared contract lives here (greencompute-audit does not import it; see below). A change to `models.py` ripples across every downstream service, so the protocol repo is the first place to edit when adding new fields.

## SDK workflow (optional)

For users who prefer a code-first workflow over the web UI:

1. Define an `Image` and `Workload` in Python.
2. Build from a module ref like `examples/minimal_inference.py:workload`.
3. Create or deploy that workload through the CLI.
4. Inspect builds, deployments, warmup, and utilization from the same CLI.

```bash
greencompute config init --base-url https://api.green-compute.com --api-key gk_xxx
greencompute build examples/minimal_inference.py:workload --wait
greencompute workloads create examples/minimal_inference.py:workload
greencompute deploy examples/minimal_inference.py:workload --accept-fee --wait
greencompute builds logs <build-id> --follow
greencompute deployments wait <deployment-id>
```

## examples

In [`examples/`](examples):

- `minimal_inference.py`
- `vllm_workload.py`
- `diffusion_workload.py`
- `build_only_image.py`

## config

The CLI resolves configuration in this order:

1. CLI flags
2. `GREENCOMPUTE_API_URL` / `GREENCOMPUTE_API_KEY` env vars
3. Persisted config under `~/.greencompute/config.ini`

```bash
greencompute config init --base-url https://api.green-compute.com --api-key gk_xxx
greencompute config show
greencompute config unset --api-key
```

## tests

```bash
cd greencompute
uv sync --all-packages
uv run --with pytest pytest
```

## Verify it yourself

- Miner capacity: chain storage `Commitments.CommitmentOf` on netuid 110, one `gc1;od=<model>:<n>;ct=<model>:<n>` line per miner hotkey (written with greencompute-node `tools/gc_commit.py`).
- Validator result: the `CommitmentOf` entry of the validator hotkey 5CCf21ieTFDMkVMs9BHe2Tb6ysVDGVHqbgKjU21CURLPq32d. Its first field is the sha256 of the epoch report, and later fields may hold a `gca1;` summary.
- Reports: https://validator.green-compute.com/validator/v1/audit/reports and https://validator.green-compute.com/validator/v1/capacity-audit.
- Recompute: greencompute-audit, `python -m audit --once`.
- List prices used by the weights: `GPU_RATE_CENTS_PER_HOUR` in `protocol/src/greencompute_protocol/billing_rates.py`, published per epoch as `capacity_audit.prices_cents_per_gpu_hour`.

## downstream repos

| Repo | How it uses this |
|---|---|
| [`greencompute-api`](https://github.com/greencompute110/greencompute-api) | Imports every model in `models.py`; implements services around them |
| [`greencompute-node`](https://github.com/greencompute110/greencompute-node) | Uses `ControlPlaneHTTPClient` + miner-side signing |
| [`greencompute-audit`](https://github.com/greencompute110/greencompute-audit) | Independent: does not import this package. Fetches the signed epoch reports, checks each sha256 against the validator hotkey's Commitments entry on chain, verifies the sr25519 signature, replays `ScoreEngine` (audit/replay.py) and recomputes `capacity_audit` / incentive weights (audit/capacity.py) |
| `greencompute-ui` (private repo) | TypeScript mirrors of the model types |
