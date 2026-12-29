#!/bin/bash
# test_serve_rocm_path.sh -- ROCM_PATH in serve_lib.sh across both ranks:
#   - unset/omitted ignores ambient ROCM_PATH and adds no LD_LIBRARY_PATH or TF_DS_ROCM_ROOT_HASH;
#   - relative paths, missing dirs, and roots without lib/ are refused naming ROCM_PATH;
#   - absolute paths, $HOME expansion, and paths with spaces work on both ranks 0 and 1;
#   - TF_DS_ROCM_ROOT_HASH matches across boxes with different $HOME and differs for mismatched roots.
set -eu
dir=$(mktemp -d "${TMPDIR:-/tmp}/serve-rocm-path.XXXXXX")
trap 'rm -rf "$dir"' EXIT
root=$(cd "$(dirname "$0")/../.." && pwd)

mkdir -p "$dir/deploy" "$dir/kit" "$dir/rocm/lib" "$dir/rocm with spaces/lib" "$dir/bad" "$dir/homeA/rocm/lib" "$dir/homeB/rocm/lib"
printf '{"commit":"test"}\n' > "$dir/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
    head -c 131072 /dev/zero > "$dir/kit/$f.f32"
done

make_conf() {
    local dst=$1; shift
    cat > "$dst" <<EOF
WORLD=2
DEPLOY_DIR=$dir/deploy
BUNDLE=$dir/deploy
MODEL_DIR=$dir/deploy
RANK_CACHE=$dir/deploy
DS_KIT=$dir/kit
ENGRAM_DIR=$dir/deploy
TOKEN_MAP=$dir/deploy
RUN_ROOT=$dir/deploy
KIT_SUBDIR=kit
MODALITIES=text
PARALLEL=1
STREAMS=1
CONTEXT=100
COLL_KIND=proxy
DRAFTS=0
ROUND_ROWS=1
COLL_SLOT_KIB=1
GRAPHS=0
GPU_STRICT=0
HIP_DEVICE=0
MEMORY_LIMIT_GB=1
ARENA_GIB=0
COLL_STRIPE_MIB=1
COLL_RTO_MIN_US=1
COLL_PROGRESS_MS=1
COLL_STAGING=dma
COLL_PROXY_CPU=6
REPLAY_FLOOR=0
TP_DATA_PORT=
TP_STRIPE=
ROUND_MS=
DRAFT_MS=
MASTER_IP=127.0.0.1
TP_PORT=1
BUNDLE_SHA256=test
EOF
    for line in "$@"; do printf '%s\n' "$line" >> "$dst"; done
}

run_sub() {
    local conf=$1; shift
    TF_SERVE_CONF="$conf" bash -c '. "'"$root"'/tools/dsv41-hip/serve_lib.sh"; '"$*"
}

fail=0

# 1. Omitted ROCM_PATH in custom conf ignores ambient ROCM_PATH env (ranks 0 and 1)
make_conf "$dir/omitted.conf"
for rk in 0 1; do
    if ROCM_PATH="$dir/rocm" run_sub "$dir/omitted.conf" "serve_load $rk; serve_env; [[ \" \${SERVE_ENV[*]} \" != *\" LD_LIBRARY_PATH=\"* ]] && [[ \" \${SERVE_ENV[*]} \" != *\" TF_DS_ROCM_ROOT_HASH=\"* ]]" >"$dir/omit-$rk.out" 2>&1; then
        echo "ok   rank $rk omitted key ignores ambient ROCM_PATH"
    else
        echo "FAIL rank $rk omitted key leaked ambient ROCM_PATH"; cat "$dir/omit-$rk.out"; fail=1
    fi
done

# 2. Shipped serve.conf default (ROCM_PATH= empty) emits no LD_LIBRARY_PATH / TF_DS_ROCM_ROOT_HASH
make_conf "$dir/empty.conf" "ROCM_PATH="
for rk in 0 1; do
    if run_sub "$dir/empty.conf" "serve_load $rk; serve_env; [[ \" \${SERVE_ENV[*]} \" != *\" LD_LIBRARY_PATH=\"* ]] && [[ \" \${SERVE_ENV[*]} \" != *\" TF_DS_ROCM_ROOT_HASH=\"* ]]" >"$dir/empty-$rk.out" 2>&1; then
        echo "ok   rank $rk empty ROCM_PATH emits no LD_LIBRARY_PATH or hash"
    else
        echo "FAIL rank $rk empty ROCM_PATH"; cat "$dir/empty-$rk.out"; fail=1
    fi
done

# 3. Relative path refused naming ROCM_PATH
make_conf "$dir/rel.conf" "ROCM_PATH=rocm"
if ( cd "$dir" && run_sub "$dir/rel.conf" "serve_load 0" ) >"$dir/rel.out" 2>&1; then
    echo "FAIL relative ROCM_PATH accepted"; fail=1
elif grep -q "ROCM_PATH must be an absolute path" "$dir/rel.out"; then
    echo "ok   relative ROCM_PATH refused naming ROCM_PATH"
else
    echo "FAIL relative ROCM_PATH wrong error"; cat "$dir/rel.out"; fail=1
fi

# 4. Missing lib/ refused naming ROCM_PATH
make_conf "$dir/bad.conf" "ROCM_PATH=$dir/bad"
if run_sub "$dir/bad.conf" "serve_load 0" >"$dir/bad.out" 2>&1; then
    echo "FAIL ROCM_PATH without lib/ accepted"; fail=1
elif grep -q "ROCM_PATH has no lib/" "$dir/bad.out"; then
    echo "ok   ROCM_PATH without lib/ refused naming ROCM_PATH"
else
    echo "FAIL ROCM_PATH without lib/ wrong error"; cat "$dir/bad.out"; fail=1
fi

# 5. Valid absolute path & spaces in path export LD_LIBRARY_PATH + 16-hex hash on both ranks
make_conf "$dir/spaces.conf" "ROCM_PATH='$dir/rocm with spaces'"
for rk in 0 1; do
    if run_sub "$dir/spaces.conf" "serve_load $rk; serve_env; printf '%s\n' \"\${SERVE_ENV[@]}\" | grep -qxF 'LD_LIBRARY_PATH=$dir/rocm with spaces/lib' && printf '%s\n' \"\${SERVE_ENV[@]}\" | grep -qxE 'TF_DS_ROCM_ROOT_HASH=[0-9a-f]{16}'" >"$dir/sp-$rk.out" 2>&1; then
        echo "ok   rank $rk ROCM_PATH with spaces exports LD_LIBRARY_PATH + hash"
    else
        echo "FAIL rank $rk ROCM_PATH with spaces"; cat "$dir/sp-$rk.out"; fail=1
    fi
done

# 6. $HOME expansion produces identical TF_DS_ROCM_ROOT_HASH across boxes with different $HOME, and differs for another root
make_conf "$dir/home.conf" 'ROCM_PATH=$HOME/rocm'
hA=$( HOME="$dir/homeA" TF_SERVE_CONF="$dir/home.conf" bash -c '. "'"$root"'/tools/dsv41-hip/serve_lib.sh"; serve_load 0; serve_env; printf "%s\n" "${SERVE_ENV[@]}" | grep "^TF_DS_ROCM_ROOT_HASH="' )
hB=$( HOME="$dir/homeB" TF_SERVE_CONF="$dir/home.conf" bash -c '. "'"$root"'/tools/dsv41-hip/serve_lib.sh"; serve_load 1; serve_env; printf "%s\n" "${SERVE_ENV[@]}" | grep "^TF_DS_ROCM_ROOT_HASH="' )
make_conf "$dir/other.conf" "ROCM_PATH=$dir/rocm"
hC=$( TF_SERVE_CONF="$dir/other.conf" bash -c '. "'"$root"'/tools/dsv41-hip/serve_lib.sh"; serve_load 1; serve_env; printf "%s\n" "${SERVE_ENV[@]}" | grep "^TF_DS_ROCM_ROOT_HASH="' )
if [ -n "$hA" ] && [ "$hA" = "$hB" ] && [ "$hA" != "$hC" ]; then
    echo "ok   TF_DS_ROCM_ROOT_HASH matches across differing \$HOME ($hA) and differs for mismatched root ($hC)"
else
    echo "FAIL hash check: hA=$hA hB=$hB hC=$hC"; fail=1
fi

exit $fail
