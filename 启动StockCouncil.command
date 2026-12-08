#!/bin/zsh
set -e
cd "${0:A:h}"
run_app() {
  exec "$@" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8504 --browser.gatherUsageStats false
}

if [[ -x .venv/bin/python ]]; then
  run_app "$PWD/.venv/bin/python"
fi

for candidate in python python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import streamlit' >/dev/null 2>&1; then
    run_app "$candidate"
  fi
done

# Keep compatibility with an existing stockagent environment on a Mac.
for conda_path in "${CONDA_EXE:-}" "$(command -v conda || true)" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/miniforge3/bin/conda" /opt/anaconda3/bin/conda /opt/miniconda3/bin/conda; do
  if [[ -x "$conda_path" ]] && "$conda_path" run -n stockagent python -c 'import streamlit' >/dev/null 2>&1; then
    run_app "$conda_path" run --no-capture-output -n stockagent python
  fi
done

print '尚未找到运行环境。请先按 README.md 的步骤安装 Python 3.11，并创建 .venv、安装 requirements.txt。'
read -r '?按回车关闭窗口…'
exit 1
