#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#
# Generic Linux build helper for the raw vLLM wheel only. It does not build the
# adapter or sgl-kernel and does not run manylinux repair.
#   cd <adapter-das checkout>
#   bash third_party/vllm/build_wheel.sh
#
# Optional:
#   REPO_ROOT=/path/to/adapter-das
#   VLLM_MIRROR=/path/to/offline/vllm-mirror   (local repo containing the pinned commit)
#   DAS_BUILD_STAMP=2612291530.g52efa2         (fixed stamp; default time + HEAD)
#
# Result:
#   dist/vllm-0.36.0+dtk2610.torch2130.<stamp>-cp312-cp312-linux_x86_64.whl
# Then run third_party/vllm/repair_manylinux.py on a glibc 2.28 host (Rocky8).
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$PWD}"
cd "$REPO_ROOT"

source /opt/dtk/env.sh
export ROCM_PATH=/opt/dtk
export DTKROOT=/opt/dtk
export DTK_VER=2610
export DAS_DTK_TAG=2610
PYPI_URL="${PYPI_URL:-http://10.16.1.201:9929}"
RESOURCE_SERVER_URL="${RESOURCE_SERVER_URL:-http://10.16.1.201:8000}"
INDEX="${PYPI_URL%/}/nightly/dtk${DTK_VER}/+simple/"
TRUSTED="${PYPI_URL#*://}"; TRUSTED="${TRUSTED%%/*}"; TRUSTED="${TRUSTED%%:*}"

# --- Python build dependencies (torch from the DTK nightly archive) ---
python3 -m pip install --no-cache-dir -i "$INDEX" --trusted-host "$TRUSTED" \
  "torch==2.13.0" \
  "setuptools>=78.1.1,<81" "wheel==0.45.1" \
  setuptools-scm setuptools-rust

# --- AICC / AI LLVM 22 ---
if [[ ! -x /opt/dtk/aillvm/bin/clang++ ]]; then
  wget -q "${RESOURCE_SERVER_URL}/ai_cc/Nightly/hcu_llvm_installer.sh" -O /tmp/hcu_llvm_installer.sh
  # 安装器内部自己用 yes 管道驱动 .run 安装；外层再套 yes 会在 pipefail 下
  # 因 SIGPIPE 误报失败，且安装器不读 stdin 时可能阻塞。
  bash /tmp/hcu_llvm_installer.sh
  rm -f /tmp/hcu_llvm_installer.sh
fi

# OpenSSL vendored build (vLLM Rust frontend) uses several Perl core modules
# (IPC::Cmd, File::Compare, File::Temp, Pod::Usage, Time::Piece, ...). Rocky8's
# minimal Perl does not ship all of them; perl-core/perl-Time-Piece install them.
perl_missing=0
for module in IPC::Cmd File::Compare File::Temp Pod::Usage Time::Piece; do
  if ! perl -M"${module}" -e1 >/dev/null 2>&1; then
    perl_missing=1
    break
  fi
done
if [[ "${perl_missing}" == "1" ]]; then
  if command -v dnf >/dev/null 2>&1; then
    dnf install -y perl-core perl-Time-Piece
  else
    echo "Perl core modules (IPC::Cmd, File::Compare, ...) are required; install them with your OS package manager" >&2
    exit 1
  fi
fi

# --- Rust 1.95.0: install rustup/toolchain inside this container ---
export CARGO_HOME="$HOME/.cargo"
export RUSTUP_HOME="$HOME/.rustup"
export PATH="$CARGO_HOME/bin:$PATH"
export RUSTUP_TOOLCHAIN=1.95.0
export RUSTUP_DIST_SERVER=https://mirrors.ustc.edu.cn/rust-static
export RUSTUP_UPDATE_ROOT=https://mirrors.ustc.edu.cn/rust-static/rustup
if [[ ! -x "$CARGO_HOME/bin/rustup" ]]; then
  wget -q -O /tmp/rustup-init \
    "${RUSTUP_UPDATE_ROOT}/dist/x86_64-unknown-linux-gnu/rustup-init"
  chmod +x /tmp/rustup-init
  /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain 1.95.0
fi
rustup toolchain install 1.95.0 --profile minimal --no-self-update
rustup default 1.95.0
rustc --version
cargo --version

# --- fast Cargo registry ---
mkdir -p "$CARGO_HOME"
cat > "$CARGO_HOME/config.toml" <<'EOF_CARGO'
[source.crates-io]
replace-with = "rsproxy-sparse"

[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"

[net]
retry = 5
git-fetch-with-cli = true

[http]
low-speed-limit = 1
EOF_CARGO
export CARGO_REGISTRIES_CRATES_IO_PROTOCOL=sparse
export CARGO_NET_GIT_FETCH_WITH_CLI=true

# setuptools-scm strips GIT_CONFIG_GLOBAL when invoking git; persist the
# checkout as a safe directory in the real HOME config as well.
git config --file "$HOME/.gitconfig" --add safe.directory "$REPO_ROOT"

# --- vLLM build inputs: five HCU architectures supported by hcu.patch ---
: "${VLLM_AMDGPU_TARGETS:=gfx928;gfx92a;gfx936;gfx938;gfx946}"
export AMDGPU_TARGETS="$VLLM_AMDGPU_TARGETS"
export VLLM_AMDGPU_TARGETS
: "${MAX_JOBS:=32}"
: "${CARGO_BUILD_JOBS:=16}"
export MAX_JOBS CARGO_BUILD_JOBS

# Same stamp format as build.sh / adapter / sgl-kernel.
if [[ -z "${DAS_BUILD_STAMP:-}" ]]; then
  commit="$(git -C "$REPO_ROOT" rev-parse --short=6 HEAD)"
  export DAS_BUILD_STAMP="$(date +%y%m%d%H%M).g${commit}"
fi
TORCH_TAG="$(python3 -c 'import re, torch; print("torch" + "".join(re.findall(r"\d+", torch.__version__.split("+", 1)[0])[:3]))')"
export DAS_PLATFORM_TAG="dtk${DAS_DTK_TAG#dtk}.${TORCH_TAG}"

echo "DAS_PLATFORM_TAG=$DAS_PLATFORM_TAG"
echo "DAS_BUILD_STAMP=$DAS_BUILD_STAMP"
mkdir -p dist
printf '%s\n' "$DAS_BUILD_STAMP" > dist/.das_build_stamp

# --- Build raw vLLM wheel only; adapter/kernel and manylinux are separate ---
args=()
if [[ -n "${VLLM_MIRROR:-}" ]]; then
  args+=(--mirror "$VLLM_MIRROR")
fi
python3 third_party/vllm/build.py "${args[@]}"
ls -lh dist/vllm-*.whl
