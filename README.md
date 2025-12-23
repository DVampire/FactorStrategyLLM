PandaAI

```
conda create -n pai python=3.11
conda activate pai
pip install -r requirements.txt

.env文件内容
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = "<your key>"
```


```
配置过程

1. 首先下载github库
git clone git@github.com:DVampire/PandaAI.git

2. 从huggingface同步数据
git submodule add https://huggingface.co/datasets/PAIPrivate/SFT data/SFT

3. 运行脚本处理数据，数据一定要写入data/SFT下
python scripts/main.py

4. 处理后数据提交到huggingface
cd data/SFT
git add .
git commit -m "upload"
git lfs push
```