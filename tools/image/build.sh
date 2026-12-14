#!/usr/bin/env bash
# Builds the r2s2r image (tools/image/Dockerfile) from a clean export of this repository.
#
#   tools/image/build.sh export DIR            copy tracked working-tree files to a new directory
#                                              with the content of the Git LFS files
#   tools/image/build.sh build DIR [station]   build the station image from an export
#
# The image is tagged r2s2r:station-COMMIT ("-dirty" for changes to tracked files).
# HTTP_PROXY, HTTPS_PROXY and NO_PROXY (either case), when set, reach the build steps and are not
# kept in the image; a proxy on this machine's loopback makes the build use the host network.
# UV_DEFAULT_INDEX selects the package index at build time.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../.." && pwd)

case ${1:-} in
export)
  dest=${2:?usage: build.sh export DIR}
  [[ ! -e $dest ]] || { echo "$dest exists; an export goes to a new directory" >&2; exit 2; }
  cd "$repo"
  # Read the entire list. With pipefail, an early grep exit can turn a match into SIGPIPE.
  if git lfs ls-files 2>/dev/null | grep -E '^[0-9a-f]+ - ' >/dev/null; then
    echo "Git LFS files are not checked out (run git lfs pull); the export would hold pointers" >&2
    exit 2
  fi
  revision=$(git rev-parse HEAD)
  [[ -z $(git status --porcelain --untracked-files=no) ]] || revision=$revision-dirty
  mkdir -p "$dest"
  # The index can still list a removed file or a path replaced locally by a directory.
  git ls-files -z --cached |
    while IFS= read -r -d '' path; do
      if [[ -f $path || -L $path ]]; then
        printf '%s\0' "$path"
      fi
    done | tar --no-recursion --null -T - -cf - | tar -xf - -C "$dest"
  echo "$revision" > "$dest/.r2s2r-revision"
  echo "exported $revision to $dest"
  ;;
build)
  context=${2:?usage: build.sh build DIR [station]}
  [[ ${3:-station} == station && $# -le 3 ]] || { echo "usage: build.sh build DIR [station]" >&2; exit 2; }
  revision=$(cat "$context/.r2s2r-revision")
  tag=r2s2r:station-${revision:0:7}
  [[ $revision != *-dirty ]] || tag=$tag-dirty
  args=(--target station --build-arg "REVISION=$revision" -t "$tag")
  args+=(-f "$context/tools/image/Dockerfile")
  proxies=
  for upper in HTTP_PROXY HTTPS_PROXY NO_PROXY; do
    lower=$(tr '[:upper:]' '[:lower:]' <<< "$upper")
    value=${!upper:-${!lower:-}}
    [[ -z $value ]] || args+=(--build-arg "$upper=$value" --build-arg "$lower=$value")
    [[ $upper == NO_PROXY ]] || proxies=$proxies$value
  done
  if [[ $proxies =~ (localhost|127\.0\.0\.1) ]]; then
    args+=(--network host)
  fi
  [[ -z ${UV_DEFAULT_INDEX:-} ]] || args+=(--build-arg "UV_DEFAULT_INDEX=$UV_DEFAULT_INDEX")
  docker build "${args[@]}" "$context"
  echo "built $tag"
  ;;
*)
  sed -n '2,11p' "$0" >&2
  exit 2
  ;;
esac
