# Security policy

Report vulnerabilities privately to a maintainer through an approved private channel. Include affected versions, impact, and reproduction steps using synthetic data. Keep credentials, photos, identity records, and raw logs out of reports. Coordinate disclosure with the maintainer.

## Zero-secrets repository

Keep real credentials, environment files, signing material, and private data out of Git and build contexts. Check in placeholder values only. Treat ignore rules as safeguards and review the index and history before any authorized push.

## If a secret is found

1. **Staged only.** Stop before committing. Have the owner remove the affected path from the index, check the ignore rules, and rerun the staged scan. Rotate the secret if it may have left the trusted local environment.
2. **Committed locally.** Stop before pushing or sharing the repository. Tell the owner privately, revoke or rotate the credential, and have the owner coordinate removal from affected local history. Rescan all refs before any authorized push.
3. **Published or shared.** Revoke or rotate immediately. Notify the maintainer privately, assess exposure and access, and coordinate removal from affected refs and copies. Verify remediation and rescan. History cleanup alone cannot invalidate an exposed credential.

## Read-only pre-push audit

Before any authorized push, confirm the required safeguards are present and review the working tree and staged paths for private material.

```powershell
git --no-optional-locks status --porcelain
git diff --cached --name-only
```

For an initial root commit, list commits and their changed paths with:

```powershell
git log --stat --name-status HEAD
```

For a feature branch, find its base using the local `origin/main` ref and list the outgoing commits and their changed paths. Stop if the base cannot be resolved.

```powershell
$base = git merge-base origin/main HEAD
if ($LASTEXITCODE -ne 0 -or -not $base) { throw 'Could not resolve the audit base.' }
git log --diff-merges=first-parent --stat --name-status "$base..HEAD"
```

Review each outgoing commit for private material, including paths that later commits removed. Run the staged check and the full-history scan with PowerShell 7 and Gitleaks on PATH. Both commands fail on Gitleaks warnings or errors and on a zero-byte scan when content is expected.

```powershell
pwsh -NoProfile -File scripts/check.ps1 -Mode staged
pwsh -NoProfile -File scripts/check.ps1 -Mode history
```

The staged check (`scripts/check.ps1 -Mode staged`) requires a strictly positive scanned byte count (> 0) for any staged diff with text additions, text deletions, or binary changes. Empty staged diffs and metadata-only changes, such as pure renames or mode-only changes with 0 additions and 0 deletions, may legitimately report 0 scanned bytes and pass by design. The staged check still fails closed on Gitleaks ERR or WRN messages, a non-zero exit, or an invalid Git repository state.

Stop on a missing tool, scan error, or finding. Keep audit output private. The audit must leave the index, commits, refs, and remotes untouched. Any remediation requires a separate action by the owner.
