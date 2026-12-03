#!/usr/bin/env bash
# Progress of the three experiment stages.
cd "$(dirname "$0")/.."
count() { ls $1 2>/dev/null | wc -l; }
echo "main  : $(count 'outputs/meta_None_*.json') / 27"
echo "ldp   : $(( $(count 'outputs/meta_NoDP_GN_*.json') + $(count 'outputs/meta_LDP_*.json') )) / 36"
echo "dpsgd : $(( $(count 'outputs/meta_DP-SGD_*.json') + $(count 'outputs/meta_SGD_REF_*.json') + $(count 'outputs/meta_CLIP_ONLY_*.json') )) / 54"
echo "running workers: $(pgrep -fc 'scripts/run_(main|ldp|dpsgd).py' || true)"
echo "in progress:"; ls outputs/claims 2>/dev/null | sed 's/\.lock$//;s/^/  /'
