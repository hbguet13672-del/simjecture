#!/usr/bin/env bash
# Install the research branch directly from the group's GitHub repository.
set -euo pipefail
simjecture_repository=hbguet13672-del/simjecture
simjecture_ref="${SIMJECTURE_REF:-feat/research-workflow-versions}"
simjecture_destination="${SIMJECTURE_INSTALL_DIR:-$HOME/simjecture-research}"
simjecture_advisor=off
simjecture_advisor_bundle=""
simjecture_launch=1
simjecture_port=8765
simjecture_core_args=()
while (($#)); do
  case "$1" in
    --without-9b) simjecture_advisor=off; shift ;;
    --with-9b) simjecture_advisor=download; shift ;;
    --advisor-bundle)
      simjecture_advisor=local; simjecture_advisor_bundle="${2:?Provide a bundle path}"; shift 2 ;;
    --install-dir) simjecture_destination="${2:?Provide an installation directory}"; shift 2 ;;
    --ref) simjecture_ref="${2:?Provide a branch or commit}"; shift 2 ;;
    --port) simjecture_port="${2:?Provide a port}"; shift 2 ;;
    --no-start) simjecture_launch=0; shift ;;
    --no-system-packages) simjecture_core_args+=(--no-system-packages); shift ;;
    --help)
      cat <<'HELP'
Install Simjecture from hbguet13672-del/simjecture (Linux / WSL2).
Usage: bash install.sh [--without-9b | --with-9b | --advisor-bundle PATH]
                       [--install-dir PATH] [--port 8765] [--no-start]
                       [--no-system-packages] [--ref BRANCH_OR_COMMIT]
The default installs the main program without the optional 9B advisor.
Use --with-9b to download the verified model release (Linux / WSL2 x64).
Online model setup needs at least 21 GB free on the installation filesystem.
Use --advisor-bundle with an existing full ZIP or an extracted local-advisor directory.
Python, uv and application dependencies are installed automatically.
The default destination is ~/simjecture-research. No Git installation is required.
HELP
      exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done
if [[ "$(uname -s)" != Linux ]]; then
  echo 'Run this command in Linux or in a WSL2 Ubuntu terminal on Windows.' >&2; exit 2
fi
if [[ ! "$simjecture_ref" =~ ^[A-Za-z0-9][A-Za-z0-9._/-]*$ ]]; then
  echo 'Choose a valid Git branch or commit.' >&2; exit 2
fi
if [[ ! "$simjecture_port" =~ ^[0-9]{1,5}$ ]] || ((10#$simjecture_port < 1 || 10#$simjecture_port > 65535)); then
  echo 'Choose a port between 1 and 65535.' >&2; exit 2
fi
if [[ "$simjecture_advisor" == local && ! -e "$simjecture_advisor_bundle" ]]; then
  echo "Local 9B bundle does not exist: $simjecture_advisor_bundle" >&2; exit 2
fi
simjecture_scratch="$(mktemp -d)"
trap 'rm -rf -- "$simjecture_scratch"' EXIT
simjecture_fetch() {
  if command -v curl >/dev/null 2>&1; then
    curl --fail --location --show-error --silent --retry 3 --connect-timeout 20 \
      --max-time 1800 "$@"
  elif command -v wget >/dev/null 2>&1; then
    # Calls below use curl's -o and -H arguments only.
    local simjecture_url="$1"; shift
    local simjecture_fetch_args=()
    while (($#)); do
      case "$1" in
        -o) simjecture_fetch_args+=(-O "$2"); shift 2 ;;
        -H) simjecture_fetch_args+=(--header "$2"); shift 2 ;;
        *) echo 'Unsupported fetch argument' >&2; return 2 ;;
      esac
    done
    wget --quiet --tries=3 --timeout=60 "${simjecture_fetch_args[@]}" "$simjecture_url"
  else
    echo 'Install curl or wget, then run this command again.' >&2; return 1
  fi
}
simjecture_source="${SIMJECTURE_SOURCE_DIR:-}"
if [[ -z "$simjecture_source" && -n "${BASH_SOURCE[0]:-}" && "${BASH_SOURCE[0]}" != /dev/* ]]; then
  simjecture_candidate="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  if [[ -f "$simjecture_candidate/pyproject.toml" && -f "$simjecture_candidate/scripts/install-workspace.sh" ]]; then
    simjecture_source="$simjecture_candidate"
  fi
fi
if [[ -n "$simjecture_source" ]]; then
  simjecture_source="$(cd -- "$simjecture_source" && pwd)"
  simjecture_revision="${SIMJECTURE_SOURCE_REVISION:-}"
  if [[ -z "$simjecture_revision" ]] && command -v git >/dev/null 2>&1; then
    simjecture_revision="$(git -C "$simjecture_source" rev-parse HEAD 2>/dev/null || true)"
  fi
  if [[ ! "$simjecture_revision" =~ ^[0-9a-f]{40}$ ]]; then
    echo 'Local source needs its 40-character commit in SIMJECTURE_SOURCE_REVISION.' >&2; exit 2
  fi
else
  if [[ "$simjecture_ref" =~ ^[0-9a-f]{40}$ ]]; then
    simjecture_revision="$simjecture_ref"
  else
    simjecture_fetch "https://api.github.com/repos/$simjecture_repository/commits/$simjecture_ref" \
      -H 'Accept: application/vnd.github.sha' -o "$simjecture_scratch/revision"
    simjecture_revision="$(tr -d '[:space:]' < "$simjecture_scratch/revision")"
  fi
  if [[ ! "$simjecture_revision" =~ ^[0-9a-f]{40}$ ]]; then
    echo 'GitHub did not return a valid source commit.' >&2; exit 1
  fi
  echo "Downloading the research source from $simjecture_repository ($simjecture_revision)…"
  if command -v git >/dev/null 2>&1; then
    # Fetch the runnable source without downloading every historical example.
    simjecture_git_source="$simjecture_scratch/git-source"
    if git init --quiet "$simjecture_git_source" \
      && git -C "$simjecture_git_source" remote add origin "https://github.com/$simjecture_repository.git" \
      && git -C "$simjecture_git_source" -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1 \
        -c http.lowSpeedTime=30 fetch --quiet --depth=1 --filter=blob:none origin "$simjecture_revision" \
      && git -C "$simjecture_git_source" sparse-checkout init --cone \
      && git -C "$simjecture_git_source" sparse-checkout set \
        src scripts skills capabilities environments packaging \
      && git -C "$simjecture_git_source" -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1 \
        -c http.lowSpeedTime=30 checkout --quiet --detach FETCH_HEAD; then
      simjecture_source="$simjecture_git_source"
    else
      echo 'The smaller Git download was unavailable; downloading the source archive instead.'
    fi
  fi
  if [[ -z "$simjecture_source" ]]; then
    simjecture_fetch "https://codeload.github.com/$simjecture_repository/tar.gz/$simjecture_revision" \
      -o "$simjecture_scratch/source.tar.gz"
    mkdir "$simjecture_scratch/source"
    tar -xzf "$simjecture_scratch/source.tar.gz" -C "$simjecture_scratch/source" \
      --strip-components=1 --no-same-owner
    simjecture_source="$simjecture_scratch/source"
  fi
fi
if [[ "$simjecture_advisor" == download ]] && grep -Eq \
  '"parts_manifest_url"[[:space:]]*:[[:space:]]*null' \
  "$simjecture_source/packaging/local-advisor/download.json"; then
  echo '9B online downloads have not been published. No installation has started.' >&2
  echo 'Use --without-9b, or --advisor-bundle /path/to/the/existing/full.zip.' >&2
  exit 2
fi
export SIMJECTURE_SOURCE_DIR="$simjecture_source"
export SIMJECTURE_INSTALL_DIR="$simjecture_destination"
export SIMJECTURE_BUILD_ID="research-$simjecture_revision"
bash "$simjecture_source/scripts/install-workspace.sh" --no-start --port "$simjecture_port" \
  "${simjecture_core_args[@]}"
simjecture_destination="$(cd -- "$simjecture_destination" && pwd)"
cat > "$simjecture_destination/install-9b" <<'ADVISOR'
#!/usr/bin/env bash
set -euo pipefail
simjecture_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
simjecture_build="$(cat "$simjecture_root/.current-version")"
simjecture_app="$simjecture_root/app/$simjecture_build"
exec "$simjecture_app/.venv/bin/python" "$simjecture_app/scripts/local_advisor/install.py" \
  --installation "$simjecture_root" "$@"
ADVISOR
chmod +x "$simjecture_destination/install-9b"
simjecture_owner=""
if [[ -f "$simjecture_destination/.service-user" && "$EUID" == 0 ]]; then
  simjecture_owner="$(cat "$simjecture_destination/.service-user")"
  chown "$simjecture_owner:$simjecture_owner" "$simjecture_destination/install-9b"
fi
simjecture_advisor_args=()
if [[ "$simjecture_advisor" == local ]]; then
  simjecture_advisor_args=(--bundle "$simjecture_advisor_bundle")
elif [[ "$simjecture_advisor" == download ]]; then
  simjecture_advisor_args=(--download)
fi
if ((${#simjecture_advisor_args[@]})); then
  if [[ -n "$simjecture_owner" ]]; then
    runuser -u "$simjecture_owner" -- "$simjecture_destination/install-9b" "${simjecture_advisor_args[@]}"
  else
    "$simjecture_destination/install-9b" "${simjecture_advisor_args[@]}"
  fi
fi
printf '\nResearch source installed: %s\n' "$simjecture_revision"
printf 'Start the workspace: %q --port %s\n' "$simjecture_destination/start-workspace" "$simjecture_port"
if [[ "$simjecture_advisor" == off ]]; then
  echo '9B advisor skipped. You can add it later with install-9b --bundle /path/to/full.zip.'
fi
if ((simjecture_launch)); then
  rm -rf -- "$simjecture_scratch"
  trap - EXIT
  exec "$simjecture_destination/start-workspace" --port "$simjecture_port"
fi
