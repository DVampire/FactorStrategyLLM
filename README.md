FactorStrategyLLM


# 环境配置
```bash
# 1. 创建环境
conda create -n fs python=3.12
conda activate fs

# 2. 安装factor strategy环境
pip install -r requirements.txt

# .env文件内容如下：

OPENROUTER_API_BASE=https://openrouter.ai/api/v1
OPENROUTER_API_KEY=<your-operouter-api-key>

# huggingface
HF_API_KEY=<huggingface-token>
HF_ENDPOINT=https://huggingface.co
HF_REPO_NAME = <huggingface-username>
```


# 数据处理指引
```bash
# 配置过程

# 1. 首先下载github库
git clone git@github.com:DVampire/FactorStrategyLLM.git

# 2. 从huggingface同步数据
git submodule add https://huggingface.co/datasets/FactorStrategyLLM/SFT data/SFT

# 3. 运行脚本处理数据，数据一定要写入data/SFT下
python scripts/main.py

# 4. 处理后数据提交到huggingface
cd data/SFT
git add .
git commit -m "upload"
git lfs push
```


# 下载和处理股票数据

```bash
# 1. 下载加密货币数据
sh examples/run_download.sh
# 2. 处理加密货币数据
sh examples/run_process.sh
```


# langflow安装
```bash

# 1. 创建环境
conda create -n fs python=3.12
conda activate fs

# 2. 安装langflow环境
cd libs/langflow
pip install poetry
poetry install
# 安装前端
cd src/frontend
npm install
# 安装后端和lfx
cd ../..
# conda run -n fs pip install --no-deps -e src/lfx 2>&1
# conda run -n fs pip install --no-deps -e src/backend/base 2>&1
# 安装langflow
pip install -e .


# 3. 安装factor strategy环境
cd /your/path/FactorStrategyLLM
pip install -r requirements.txt
pip install -U firecrawl-py

# 启动服务
cd /your/path/FactorStrategyLLM
export FACTOR_STRATEGY_LLM_ROOT=/your/path/FactorStrategyLLM
bash run_langflow_autologin.sh

远程访问配置:
  ngrok 只需隧道 Dashboard 端口 (8001):
    编辑 ~/.config/ngrok/ngrok.yml:
添加隧道：
tunnels:
    langflow:
        addr: 7860
        proto: http
        domain: livetrading.ngrok-free.dev
    dashboard:
        addr: 8001
        proto: http

启动: ngrok start --all
```