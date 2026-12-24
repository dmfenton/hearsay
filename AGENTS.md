# Hearsay: agent notes

## Privacy

Hearsay reads someone's own texts, and this repository is meant to be published. Code, tests,
fixtures, evals, README examples, screenshots, docs, commit messages, PR text and issues use
made-up people, places and messages only: never the owner's family, friends, addresses, health
details or any real message text. Review flags anything that reads like a real one.

A leak is a P1 review finding; judge meaning, not keywords. Claude sessions run an AI privacy
reviewer (`.claude/settings.json`, PreToolUse prompt hooks) that judges every file write, commit
message and `gh api` write before it happens and refuses a leak, naming only where and the kind
of fact. Fix it with a made-up name.

## Release

A release needs no Apple or AWS sign-in on the Mac you work from. `Hearsay.app` is signed and
notarized in GitHub Actions, in the owner's private `dmfenton/tasks` repository: this one is public,
so it holds no signing key, Apple credential or signing runner, and must stay that way. Never add
one here, and never look for the notary key yourself.

1. Bump `version` in `pyproject.toml`, run `uv lock`, and merge to `main` with CI green.
2. Build the signed app from that merge commit. The run waits for the owner's Face ID at
   approve.dmfenton.net, so say that it is waiting:

   ```sh
   sha=$(gh api repos/dmfenton/hearsay/commits/main --jq .sha)
   gh workflow run hearsay-app.yml -R dmfenton/tasks --ref main -f commit="$sha"
   gh run list -R dmfenton/tasks --workflow hearsay-app.yml --limit 1
   ```

3. When it passes, download `Hearsay.zip` into an empty folder and publish exactly that file. The
   run's summary has its version and sha256; check both before you publish.

   ```sh
   out=$(mktemp -d)
   gh run download <run-id> -R dmfenton/tasks --name "Hearsay-$sha" --dir "$out"
   shasum -a 256 "$out/Hearsay.zip"
   gh release create v<version> "$out/Hearsay.zip" -R dmfenton/hearsay --target "$sha" \
     --title "Hearsay <version>" --notes-file <notes>
   ```

`install.sh` refuses an app that isn't notarized or is signed by another team, so never publish an
ad-hoc `helper/build.sh` result.
