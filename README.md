# FCP2

对比 4B→9B baseline 与 Microsoft GraphRAG 的抽取 precision / recall。

## 安装

```bash
git clone -b graphrag-notebook https://github.com/meihant/FCP2.git
cd FCP2
export FCP2_WORK_DIR=/path/to/work
export HF_HOME="$FCP2_WORK_DIR/cache/huggingface" CONDA_PKGS_DIRS="$FCP2_WORK_DIR/cache/conda"
conda create -p "$FCP2_WORK_DIR/envs/fcp2" python=3.11 pip -y
conda activate "$FCP2_WORK_DIR/envs/fcp2"
pip install graphrag==2.7.0 ragas==0.3.9 langchain-openai==0.3.35 langchain-core==0.3.79 'openai>=1.109.1,<3'
```

## 运行

先启动模型 API：Qwen3.5-4B、Qwen3.5-9B、DeepSeek-V4-Pro 默认分别使用本机端口 8001、8002、8003。
`DATA` 包含 `sources.json`、`chunks.json` 和 SHA256 校验文件 `manifest.json`。

```bash
python baseline/inference.py --data-dir DATA --output-dir OUTPUT
python graphrag/inference.py --data-dir DATA --output-dir OUTPUT
python pipeline.py compare --data-dir DATA --output-dir OUTPUT --comparison-dir COMPARISON
```

GraphRAG 每轮最多 16K；仅比较共同成功样本。结果：`COMPARISON/summary.json`。更多参数见 `--help`。
