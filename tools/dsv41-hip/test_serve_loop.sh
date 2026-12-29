#!/bin/bash
# test_serve_loop.sh: serve_lib.sh's R5-A loop keys (LOOP_DEPTH, LOOP_ADAPTER, LOOP_ZERO, LOOP_CD_OMEGA):
# validated on both ranks, exported through env -i only when set, LOOP_ADAPTER expanded without eval,
# and depth 2's adapter files checked before a rank starts. Depth 1 stays the stock engine path; depth 2 with
# LOOP_ZERO=1 needs no adapter. Host only: serve.conf with its paths pointed at a scratch deploy, resolved by
# serve_load + serve_env (+ serve_lanes_cmd on rank 1). Exit 0 when every case passes.
# Run: tools/dsv41-hip/test_serve_loop.sh
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit" "$tmp/adapter/core" "$tmp/adapter/coda" "$tmp/partial"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
for f in loop.json entry.safetensors; do echo '{}' >"$tmp/adapter/$f"; done
for f in core/adapter.safetensors coda/adapter.safetensors; do echo '{}' >"$tmp/adapter/$f"; done
echo '{}' >"$tmp/partial/loop.json"
pass=0 fail=0

resolve() {
  local rank=$1; shift
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    if [ "$rank" = 1 ]; then serve_lanes_cmd; fi
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    [ "$rank" = 1 ] && printf 'CMD %s\n' "${SERVE_CMD[@]}"
    exit 0
  ) 2>&1
}

resolve_legacy() {
  local rank=$1; shift
  { grep -vE '^[[:space:]]*(export[[:space:]]+)?(LOOP_DEPTH|LOOP_ADAPTER|LOOP_ZERO|LOOP_CD_OMEGA|LOOP_MODE|LORA_FP32|LORA_DECODE_BF16)=' "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    exit 0
  ) 2>&1
}

resolve_twice() {
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf 'LOOP_DEPTH=2\nLOOP_ZERO=1\n'; } >"$tmp/first.conf"
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; } >"$tmp/second.conf"
  (
    export TF_SERVE_CONF="$tmp/first.conf"
    source "$here/serve_lib.sh"
    serve_load 0
    TF_SERVE_CONF="$tmp/second.conf"
    SERVE_CONF="$tmp/second.conf"
    serve_load 0
    serve_env
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    exit 0
  ) 2>&1
}

check() {
  local name=$1 want=$2 has=$3 hasnt=$4 rank=$5; shift 5
  local out st ok=1
  out=$(resolve "$rank" "$@"); st=$?
  if [ "$want" = 0 ] && [ "$st" != 0 ]; then ok=0; fi
  if [ "$want" != 0 ] && [ "$st" = 0 ]; then ok=0; fi
  if [ -n "$has" ] && ! grep -qxE -- "$has" <<<"$out"; then ok=0; fi
  if [ -n "$hasnt" ] && grep -qxE -- "$hasnt" <<<"$out"; then ok=0; fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}

# adapter_check RANK KEY=VALUE...: serve_load then serve_loop_check, which needs only the adapter files.
adapter_check() {
  local rank=$1; shift
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_loop_check
  ) 2>&1
}

check_files() {
  local name=$1 want=$2 has=$3 rank=$4; shift 4
  local out st ok=1
  out=$(adapter_check "$rank" "$@"); st=$?
  if [ "$want" = 0 ] && [ "$st" != 0 ]; then ok=0; fi
  if [ "$want" != 0 ] && [ "$st" = 0 ]; then ok=0; fi
  if [ -n "$has" ] && ! grep -qE -- "$has" <<<"$out"; then ok=0; fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}

none='ENV (TF_DS_)?LOOP_(DEPTH|ADAPTER|ZERO|CD_OMEGA|MODE)=.*'
check "unset: no loop environment (rank 0)" 0 'ENV TF_DS_AUX=hip' "$none" 0
check "unset: no loop environment (rank 1)" 0 'ENV TF_DS_AUX=hip' "$none" 1
check "depth 1 explicit (rank 0)" 0 'ENV TF_DS_LOOP_DEPTH=1' 'ENV TF_DS_LOOP_(ADAPTER|ZERO|CD_OMEGA)=.*' 0 LOOP_DEPTH=1
check "depth 1 explicit (rank 1)" 0 'ENV TF_DS_LOOP_DEPTH=1' 'ENV TF_DS_LOOP_(ADAPTER|ZERO|CD_OMEGA)=.*' 1 LOOP_DEPTH=1
check "depth 1 carries adapter/zero settings but stays configured" 0 'ENV TF_DS_LOOP_ADAPTER=/tmp/adapter' '' 0 LOOP_DEPTH=1 LOOP_ADAPTER=/tmp/adapter LOOP_ZERO=1
check "depth 2 zero reaches both ranks without an adapter (rank 0)" 0 'ENV TF_DS_LOOP_ZERO=1' 'ENV TF_DS_LOOP_ADAPTER=.*' 0 LOOP_DEPTH=2 LOOP_ZERO=1
check "depth 2 zero reaches both ranks without an adapter (rank 1)" 0 'ENV TF_DS_LOOP_ZERO=1' 'ENV TF_DS_LOOP_ADAPTER=.*' 1 LOOP_DEPTH=2 LOOP_ZERO=1
check "depth 2 adapter path expands on rank 0" 0 "ENV TF_DS_LOOP_ADAPTER=$HOME/adapter" '' 0 LOOP_DEPTH=2 'LOOP_ADAPTER=$HOME/adapter'
check "depth 2 adapter path expands on rank 1" 0 "ENV TF_DS_LOOP_ADAPTER=$HOME/adapter" '' 1 LOOP_DEPTH=2 'LOOP_ADAPTER=$HOME/adapter'
check "depth 2 LoopCD omega reaches rank 0" 0 'ENV TF_DS_LOOP_CD_OMEGA=0.3' '' 0 LOOP_DEPTH=2 LOOP_ADAPTER=/tmp/adapter LOOP_CD_OMEGA=0.3
check "depth 2 LoopCD omega reaches rank 1" 0 'ENV TF_DS_LOOP_CD_OMEGA=0.3' '' 1 LOOP_DEPTH=2 LOOP_ADAPTER=/tmp/adapter LOOP_CD_OMEGA=0.3
check "depth 1 LoopCD off (zero omega) is allowed" 0 'ENV TF_DS_LOOP_CD_OMEGA=0' '' 0 LOOP_DEPTH=1 LOOP_CD_OMEGA=0
check "depth 1 nonzero LoopCD refused" 1 '.*LoopCD .* needs LOOP_DEPTH=2' 'ENV .*' 0 LOOP_DEPTH=1 LOOP_CD_OMEGA=0.3
check "depth 1 LOOP_MODE refused" 1 '.*LOOP_MODE needs LOOP_DEPTH=2.*' 'ENV .*' 0 LOOP_DEPTH=1 LOOP_MODE=think
check "depth 1 LORA_FP32=1 refused" 1 '.*LORA_FP32=1 needs LOOP_DEPTH=2.*' 'ENV .*' 0 LOOP_DEPTH=1 LORA_FP32=1
check "depth 1 LORA_DECODE_BF16=1 refused" 1 '.*LORA_DECODE_BF16=1 needs LOOP_DEPTH=2.*' 'ENV .*' 0 LOOP_DEPTH=1 LORA_DECODE_BF16=1
check "depth 1 LORA_FP32=0 (the default) allowed" 0 'ENV TF_DS_LORA_FP32=0' '' 0 LOOP_DEPTH=1 LORA_FP32=0
check "depth 1 LORA_DECODE_BF16=0 allowed" 0 'ENV TF_DS_LORA_DECODE_BF16=0' '' 0 LOOP_DEPTH=1 LORA_DECODE_BF16=0
check "depth 2 LOOP_MODE reaches rank 0" 0 'ENV TF_DS_LOOP_MODE=think' '' 0 LOOP_DEPTH=2 LOOP_ADAPTER=/tmp/adapter LOOP_MODE=think
check "depth 2 LOOP_MODE omitted on rank 1" 0 'ENV TF_DS_LOOP_DEPTH=2' 'ENV TF_DS_LOOP_MODE=.*' 1 LOOP_DEPTH=2 LOOP_ADAPTER=/tmp/adapter LOOP_MODE=think
check "depth 2 mixed-case LOOP_MODE normalizes to lowercase" 0 'ENV TF_DS_LOOP_MODE=think' '' 0 LOOP_DEPTH=2 LOOP_ADAPTER=/tmp/adapter LOOP_MODE=Think
check "depth 2 LORA_FP32=1 reaches rank 0" 0 'ENV TF_DS_LORA_FP32=1' '' 0 LOOP_DEPTH=2 LOOP_ADAPTER=/tmp/adapter LORA_FP32=1
check "depth 2 LORA_DECODE_BF16=1 reaches rank 0" 0 'ENV TF_DS_LORA_DECODE_BF16=1' '' 0 LOOP_DEPTH=2 LOOP_ADAPTER=/tmp/adapter LORA_DECODE_BF16=1
check "depth 2 LORA_DECODE_BF16=1 reaches rank 1" 0 'ENV TF_DS_LORA_DECODE_BF16=1' '' 1 LOOP_DEPTH=2 LOOP_ADAPTER=/tmp/adapter LORA_DECODE_BF16=1
check "relative LOOP_ADAPTER refused" 1 '.*LOOP_ADAPTER must be an absolute path.*' 'ENV .*' 0 LOOP_DEPTH=2 LOOP_ADAPTER=rel/adapter
check "bad LORA_DECODE_BF16 refused" 1 '.*LORA_DECODE_BF16 must be 0 or 1.*' 'ENV .*' 0 LOOP_DEPTH=2 LOOP_ADAPTER=/tmp/adapter LORA_DECODE_BF16=yes
check "bad depth refused" 1 '.*LOOP_DEPTH must be 1 .* or 2 .*' 'ENV .*' 0 LOOP_DEPTH=3
check "bad zero flag refused" 1 '.*LOOP_ZERO must be 0 or 1.*' 'ENV .*' 0 LOOP_ZERO=yes
check "nan omega refused" 1 '.*LOOP_CD_OMEGA must be a finite number.*' 'ENV .*' 0 LOOP_DEPTH=2 LOOP_CD_OMEGA=nan
check "infinite omega refused" 1 '.*LOOP_CD_OMEGA must be a finite number.*' 'ENV .*' 0 LOOP_DEPTH=2 LOOP_CD_OMEGA=inf
check "out-of-range omega refused" 1 '.*LOOP_CD_OMEGA must be a finite number.*' 'ENV .*' 0 LOOP_DEPTH=2 LOOP_CD_OMEGA=1e39
# Ambient env must never leak into shipped serve.conf defaults
out=$(TF_DS_LORA_DECODE_BF16=1 LOOP_DEPTH=2 resolve 0)
if [ $? = 0 ] && ! grep -qE 'ENV TF_DS_(LOOP_|LORA_)' <<<"$out"; then
  pass=$((pass + 1)); echo "PASS ambient TF_DS_LORA_DECODE_BF16/LOOP_DEPTH ignored with shipped serve.conf"
else
  fail=$((fail + 1)); echo "FAIL ambient env leaked"; sed 's/^/    /' <<<"$out" | tail -n 10
fi
out=$(LOOP_DEPTH=2 LOOP_CD_OMEGA=0.9 LOOP_MODE=think LORA_FP32=1 LORA_DECODE_BF16=1 resolve_legacy 0)
if [ $? = 0 ] && ! grep -qE 'ENV TF_DS_(LOOP_|LORA_)' <<<"$out"; then
  pass=$((pass + 1)); echo "PASS legacy conf omitted keys default empty and ignore ambient env"
else
  fail=$((fail + 1)); echo "FAIL legacy conf defaults"; sed 's/^/    /' <<<"$out" | tail -n 10
fi
check "export loop settings survive sourcing" 0 'ENV TF_DS_LOOP_DEPTH=2' '' 0 'export LOOP_DEPTH=2' 'export LOOP_ZERO=1'
check "indented loop settings survive sourcing" 0 'ENV TF_DS_LOOP_CD_OMEGA=0.15' '' 0 '  LOOP_DEPTH=2' '  LOOP_ZERO=1' '  LOOP_CD_OMEGA=0.15'
out=$(resolve_twice)
if [ $? = 0 ] && ! grep -qE 'ENV TF_DS_(LOOP_|LORA_)' <<<"$out"; then
  pass=$((pass + 1)); echo "PASS repeated serve_load clears omitted loop keys"
else
  fail=$((fail + 1)); echo "FAIL repeated serve_load"; sed 's/^/    /' <<<"$out" | tail -n 10
fi
check_files "depth 1 ignores a missing adapter" 0 '' 0 LOOP_DEPTH=1 LOOP_ADAPTER=/does/not/exist
check_files "depth 2 zero ignores a missing adapter" 0 '' 1 LOOP_DEPTH=2 LOOP_ZERO=1
check_files "depth 2 complete adapter accepted on rank 0" 0 '' 0 LOOP_DEPTH=2 LOOP_ADAPTER="$tmp/adapter"
check_files "depth 2 complete adapter accepted on rank 1" 0 '' 1 LOOP_DEPTH=2 LOOP_ADAPTER="$tmp/adapter"
check_files "depth 2 missing adapter refused" 1 'LOOP_ADAPTER.*lacks loop.json' 0 LOOP_DEPTH=2 LOOP_ADAPTER="$tmp/none"
check_files "depth 2 incomplete adapter refused" 1 'LOOP_ADAPTER.*lacks entry.safetensors' 1 LOOP_DEPTH=2 LOOP_ADAPTER="$tmp/partial"

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]