# AssetIQ Phase 8.4 — CI and experimental continuous delivery

## Release boundaries

This pipeline **does not deploy** AssetIQ to Azure, expose an endpoint, publish a Docker image, or approve maintenance decisions. The model is C01 / P03 / R01, experimental offline-only. The original model weights, local registry database, data and 12.39 GB image remain local. The pipeline verifies historical CT01 evidence; that is not fresh GPU execution or an independently signed attestation.

| Event | CPU CI | Experimental delivery |
|---|---|---|
| Push to a feature branch | Yes | No |
| Pull request | Yes | No |
| Push/merge into `main` | Yes | Only after CI and CT01 gate pass |
| Manual workflow run on `main` | Yes | Only after CI and CT01 gate pass |

GitHub-hosted Ubuntu runners run isolated synthetic tests. The registry, PyTorch, GPU driver, Docker and datasets are not needed by those tests. The direct test dependencies match CT01; transitive dependencies are not fully locked. The GitHub Actions references are pinned to full commit SHAs and the workflow token is read-only. No personal self-hosted runner is registered.

## Before committing

1. Restore a valid `notebooks/20_docker_cuda_containerization.ipynb`. At implementation time that tracked file was empty even though CT01 succeeded. Retrieve the earlier notebook or save the working copy from VS Code. The original 19 and 19b notebooks were also empty; restore their real sources rather than editing historical reports. The delivery gate specifically requires the CT01 build notebook because it is needed to reconstruct the local context.
2. Run `notebooks/21_ci_cd_pipeline.ipynb` from the AssetIQ repository with the existing environment. This writes pipeline source files, exercises CPU tests, and checks existing CT01 evidence. It will refuse to overwrite a different existing generated file.
3. Inspect the generated YAML, verifier, tests, and local preflight report. A successful local run is not hosted CI success.
4. Commit only the intended source and reports; do not commit `artifacts/`, model weights, local databases, or credentials.

```powershell
git status --short
git add -- .github/workflows/assetiq_ci_cd.yml requirements-ci.txt scripts/ci_delivery_gate.py tests/test_ci_delivery_gate.py docs/CI_CD.md notebooks/21_ci_cd_pipeline.ipynb reports/metrics/CI01_local_pipeline_preflight_report.json notebooks/20_docker_cuda_containerization.ipynb
git diff --cached --stat
git diff --cached --name-only
git commit -m "Phase 8.4 - Implement experimental CI and delivery gates"
git push -u origin feature/CICD_pipeline
```

Only stage the local report after it exists. Before committing the notebooks, confirm that each has nonempty `cells`. Save the notebooks without private outputs if necessary. If the 19/19b notebooks have been restored, stage them in a separate recovery commit.

## Verify on GitHub

1. Open the repository's **Actions** tab and locate **AssetIQ CI and experimental delivery** after pushing the feature branch. CPU CI must pass; delivery is intentionally skipped on feature branches.
2. In the run summary, download `synthetic-test-results-*` if you need the JUnit result. Review the number of tests and any failure.
3. After review, open a pull request to `main`. Require the `CPU CI - synthetic regression tests` check using branch protection or a ruleset if available. Do not expose a personal computer as a runner for public or untrusted PRs.
4. Merge with a merge commit or fast-forward preserving the CT01 source commit. After a squash/rebase that removes the recorded source commit from ancestry, the delivery gate intentionally fails; rerun CT01 on the new reviewed history. Do not modify its old provenance.
5. A successful push to `main` runs CPU CI and the experimental delivery gate. The latter uploads an allowlisted source and evidence package at the exact commit, with restored qualified text bytes where line endings differed and a delivery manifest of SHA-256 hashes. It excludes all registry binaries and data; it cannot build the image by itself. The Actions artifact has 30-day retention. A manual workflow run becomes available once the workflow is on the default branch.

## GPU requalification and promotion

If a serving source, Docker build definition, or evidence link changes, a historical CT01 pass cannot authorize delivery. Review the change, regenerate the necessary upstream qualified evidence and rerun notebook 20 on the trusted local NVIDIA GPU and with the verified model bundle. Preserve the frozen checkpoint, preprocessing, threshold, policy, test partition isolation, and versioned registry provenance. An actual mismatch is recorded, not fixed by broadening tolerances. If the local GPU check fails, do not claim qualification.

A future Azure phase will separately define controlled registry/image storage, authentication and deployment/rollback approvals. The CI artifact is deliberately source-only until that infrastructure exists.
