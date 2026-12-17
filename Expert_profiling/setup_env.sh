#!/usr/bin/env bash
# Expert_profiling / Transfer eva — 环境自检、venv 重建、外部数据重新指向(relink)
#
# 这几类外部依赖（模型权重 / expert_store / probe_file / venv）是大体积数据，
# 本脚本**不生成**它们，只能：①检查是否就位 ②重建 Python venv ③把软链重新指向你机上的数据根。
#
# 用法：
#   ./setup_env.sh                 # doctor：只检查，不改动（默认）
#   ./setup_env.sh venv            # 重建 .venv 并按 requirements.txt 安装（需网络 + CUDA）
#   MIXTRAL_ROOT=/path/to/Moe-offload-mixtral \
#   VENV_SRC=/path/to/some/.venv \
#     ./setup_env.sh relink        # 按原方案把 artifacts/* 和 .venv 重新指向你机上的数据根
#
# 详见同目录 SETUP.md。
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ok(){ echo "  [OK ] $1"; }
bad(){ echo "  [MISS] $1"; MISSING=$((MISSING+1)); }

# artifacts 软链 -> 相对 $MIXTRAL_ROOT/artifacts 的子路径
declare -A ART=(
  [artifacts/expert_store]=artifacts/expert_store
  [artifacts/probe_file.bin]=artifacts/probe_file.bin
  [artifacts/source_metadata]=artifacts/source_metadata
  [artifacts/source_weights]=artifacts/source_weights
  [artifacts/ab_sessions_v1]=ab_sessions
  [artifacts/datasets/text_type_v2]=artifacts/datasets/text_type_v2
)

doctor(){
  MISSING=0
  echo "== Python 环境 =="
  if [ -x ".venv/bin/python" ]; then ok ".venv/bin/python ($(.venv/bin/python -V 2>&1))"
  else bad ".venv/bin/python（运行 './setup_env.sh venv' 重建，或 relink 到已有 venv）"; fi

  echo "== 外部数据（artifacts/ 软链目标）=="
  for a in "${!ART[@]}"; do
    if [ -e "$a" ]; then ok "$a -> $(readlink -f "$a" 2>/dev/null)"
    else bad "$a（软链断：$(readlink "$a" 2>/dev/null || echo 不存在)）"; fi
  done

  echo "== 预编译探针二进制（x86-64，无源码）=="
  for b in src/bin/windowed_probe src/bin/clock_echo; do
    if [ -x "$b" ]; then ok "$b"; else bad "$b"; fi
  done

  echo "== GPU =="
  if command -v nvidia-smi >/dev/null 2>&1; then
    ok "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  else bad "nvidia-smi 不可用（windowed_probe / runtime 需要 CUDA GPU）"; fi

  echo
  if [ "${MISSING}" -eq 0 ]; then echo "✅ 全部就位，可以跑。"
  else echo "⚠ ${MISSING} 项缺失 —— venv 用 './setup_env.sh venv'；外部数据用 relink（见 SETUP.md）。"; fi
}

build_venv(){
  if [ -L ".venv" ] && [ ! -e ".venv" ]; then
    echo ".venv 是失效软链（-> $(readlink .venv)）。"
    if [ "${FORCE:-0}" = "1" ]; then rm -f .venv && echo "  已删除失效软链。"
    else echo "  确认后重建： FORCE=1 ./setup_env.sh venv"; return 1; fi
  fi
  if [ -e ".venv" ]; then echo ".venv 已存在，跳过创建（删掉可重建）。"
  else python3 -m venv .venv || { echo "创建 venv 失败（需 python3-venv，建议 Python 3.14）"; return 1; }; fi
  .venv/bin/pip install --upgrade pip
  echo "安装 torch（CUDA 13.0 轮子）..."
  .venv/bin/pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130 \
    || echo "  torch 安装失败：按你的 CUDA 版本改 --index-url"
  echo "安装其余依赖..."
  .venv/bin/pip install -r requirements.txt && echo "完成，运行 './setup_env.sh' 复查。"
}

relink(){
  : "${MIXTRAL_ROOT:?请设 MIXTRAL_ROOT=指向 Moe-offload-mixtral 目录}"
  [ -d "$MIXTRAL_ROOT" ] || { echo "MIXTRAL_ROOT 不存在：$MIXTRAL_ROOT"; return 1; }
  echo "将 artifacts/* 重新指向 $MIXTRAL_ROOT ..."
  for a in "${!ART[@]}"; do
    tgt="$MIXTRAL_ROOT/${ART[$a]}"
    mkdir -p "$(dirname "$a")"
    ln -sfn "$tgt" "$a"
    [ -e "$a" ] && echo "  [OK ] $a -> $tgt" || echo "  [WARN] $a -> $tgt（目标仍不存在）"
  done
  if [ -n "${VENV_SRC:-}" ]; then
    ln -sfn "$VENV_SRC" .venv
    [ -e .venv/bin/python ] && echo "  [OK ] .venv -> $VENV_SRC" || echo "  [WARN] .venv -> $VENV_SRC（无 bin/python）"
  else
    echo "  （未设 VENV_SRC，跳过 .venv；或用 './setup_env.sh venv' 本地重建）"
  fi
  echo "完成，运行 './setup_env.sh' 复查。"
}

case "${1:-doctor}" in
  doctor) doctor ;;
  venv)   build_venv ;;
  relink) relink ;;
  *) echo "用法: $0 [doctor|venv|relink]"; exit 2 ;;
esac
