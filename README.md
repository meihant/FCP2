# FCP2

两条文本抽取流程：`baseline/inference.py` 使用 Qwen3.5-4B → 9B；
`graphrag/inference.py` 使用微软 GraphExtractor + Qwen3.5-9B。
两者按文档合并 chunk 后，用 DeepSeek-V4-Pro / RAGAS 比较 factual precision 和 recall。

## Conda 安装

```bash
git clone -b graphrag-notebook https://github.com/meihant/FCP2.git
cd FCP2
export FCP2_WORK_DIR=/path/to/work
export HF_HOME="$FCP2_WORK_DIR/cache/huggingface"
export CONDA_PKGS_DIRS="$FCP2_WORK_DIR/cache/conda"
conda create -p "$FCP2_WORK_DIR/envs/fcp2" python=3.11 pip -y
conda activate "$FCP2_WORK_DIR/envs/fcp2"
pip install graphrag==2.7.0 ragas==0.3.9 langchain-openai==0.3.35 langchain-core==0.3.79 'openai>=1.109.1,<3'
```

模型服务单独安装（已有服务可跳过）：

```bash
conda create -p "$FCP2_WORK_DIR/envs/fcp2-vllm" python=3.12 pip -y
conda run -p "$FCP2_WORK_DIR/envs/fcp2-vllm" pip install vllm==0.22.0
```

## 主命令

先启动 OpenAI 兼容模型服务。默认地址：4B `localhost:8001/v1`、9B
`localhost:8002/v1`、DeepSeek `localhost:8003/v1`。脚本连接服务，不申请 GPU。
DeepSeek-V4-Pro 需多 GPU，部署参考 [vLLM 官方指南](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Pro)。

```bash
python baseline/inference.py --data-dir DATA --output-dir OUTPUT
python graphrag/inference.py --data-dir DATA --output-dir OUTPUT
python pipeline.py compare --data-dir DATA --output-dir OUTPUT --comparison-dir COMPARISON
```

- `DATA`：已准备好的 `sources.json`（`id/text/source_sha256`）、`chunks.json`（`id → chunk 列表`）和 `manifest.json`（`sources_sha256/chunks_sha256` 文件哈希）。对照使用相同的 1200-token chunk、100-token overlap。
- 分阶段运行：添加 `--stage entity|extract|judge`；GraphRAG 无需 `entity`。可依次启动服务以复用 GPU。
- 自定义服务：`--entity-url/--extract-url/--judge-url` 和对应的 `--*-model`；密钥用 `FCP2_API_KEY`。
- GraphRAG 使用 Qwen 官方非思考采样参数，每轮最多 **16,384 tokens**；超长记录为失败，不重试。
- 结果写入 `OUTPUT/baseline`、`OUTPUT/graphrag`；配对比较写入 `COMPARISON/summary.json`。只比较两者成功且有完整评分的相同文档，列出排除原因。新抽取使用新输出目录。

检查：`python -m unittest test_pipeline -q`。
