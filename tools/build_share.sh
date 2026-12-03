#!/usr/bin/env bash
# Build the share snapshot commit with git plumbing (no checkout, no change to the working tree, the index or main):
#   tree   = the paths / dirs listed in docs/share/files.txt, taken from SRC (default HEAD)
#            + docs/share/README.md as README.md
#   parent = refs/heads/share (the previous snapshot), if it exists
#   ref    = refs/heads/share-candidate (never refs/heads/share; nothing is pushed)
# The supervisor reviews share-candidate and moves `share` / pushes by hand.
# Usage: tools/build_share.sh [-m MESSAGE] [--src REV] [--worktree PATH ...]
#   --worktree PATH ...  take these paths from the WORKING TREE instead of SRC (uncommitted new files, e.g. to test a
#                        change before it is committed; docs/share/files.txt and docs/share/README.md may be among them)
# Output: the candidate commit id, its file count and the diff stat against `share`.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
SRC=HEAD; MSG=""; WT=()
while (( $# )); do
  case $1 in
    -m) MSG=$2; shift 2 ;;
    --src) SRC=$2; shift 2 ;;
    --worktree) shift; while (( $# )) && [[ $1 != -* ]]; do WT+=("$1"); shift; done ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
SRCC=$(git rev-parse --verify "$SRC^{commit}")
inwt() { local p; for p in "${WT[@]}"; do [[ $1 == "$p" ]] && return 0; done; return 1; }
blob() {  # blob <path>: content from the working tree (--worktree) or SRC
  if inwt "$1"; then cat "$1"; else git show "$SRCC:$1"; fi
}
for f in docs/share/files.txt docs/share/README.md; do
  inwt "$f" || git cat-file -e "$SRCC:$f" 2>/dev/null || { echo "$f is not in $SRC; commit it or pass --worktree $f"; exit 2; }
done
mapfile -t LIST < <(blob docs/share/files.txt | sed 's/#.*//; s/[[:space:]]*$//' | grep -v '^$')
export GIT_INDEX_FILE=$(mktemp "${TMPDIR:-/tmp}/share_index.XXXXXX")
trap 'rm -f "$GIT_INDEX_FILE"' EXIT
rm -f "$GIT_INDEX_FILE"
git read-tree --empty
git ls-tree -r "$SRCC" -- "${LIST[@]}" | git update-index --index-info
for p in "${WT[@]}"; do  # working-tree overrides (only paths inside the share list, plus the README source)
  [[ $p == docs/share/README.md || $p == docs/share/files.txt ]] && continue
  [[ -f $p ]] || { echo "--worktree $p: not a file"; exit 2; }
  ok=0; for e in "${LIST[@]}"; do [[ $p == "$e" || $p == "$e"/* ]] && ok=1; done
  (( ok )) || { echo "--worktree $p is not covered by docs/share/files.txt"; exit 2; }
  mode=100644; [[ -x $p ]] && mode=100755
  git update-index --add --cacheinfo "$mode,$(git hash-object -w "$p"),$p"
done
miss=()
for e in "${LIST[@]}"; do
  git ls-files --cached -- "$e" | grep -q . || miss+=("$e")
done
(( ${#miss[@]} )) && { echo "files.txt entries with no file in the snapshot: ${miss[*]}"; exit 2; }
if inwt docs/share/README.md; then rb=$(git hash-object -w docs/share/README.md); else rb=$(git rev-parse "$SRCC:docs/share/README.md"); fi
git update-index --add --cacheinfo "100644,$rb,README.md"
TREE=$(git write-tree)
PARENT=(); git rev-parse -q --verify refs/heads/share >/dev/null && PARENT=(-p refs/heads/share)
[[ -n $MSG ]] || MSG="SpecRQ share snapshot ($(date +%F)) from $(git rev-parse --short "$SRCC")${WT:+ + working-tree files: ${WT[*]}}"
C=$(git commit-tree "$TREE" "${PARENT[@]}" -m "$MSG")
git update-ref refs/heads/share-candidate "$C"
echo "[share] refs/heads/share-candidate = $C (tree $TREE, $(git ls-tree -r "$C" | wc -l) files, src $(git rev-parse --short "$SRCC"))"
if (( ${#PARENT[@]} )); then
  echo "[share] diff vs share ($(git rev-parse --short refs/heads/share)):"
  git diff --stat refs/heads/share "$C" | tail -n 25
fi
echo "[share] not pushed. Check: git worktree add <dir> share-candidate"
