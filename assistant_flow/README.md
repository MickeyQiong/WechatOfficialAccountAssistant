# Assistant Flow — 微信公众号文章发表助手

基于 [CrewAI](https://crewai.com) 多智能体框架的微信公众号文章自动生成与发布系统。

> 完整文档请参见项目根目录的 [README.md](../README.md)

## 快速开始

```bash
# 1. 安装依赖
uv sync

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY 等

# 3. 运行
uv run kickoff
```

## 项目结构

```
assistant_flow/
├── pyproject.toml              # 项目配置与依赖
├── .env.example                # 环境变量模板（含 LangSmith 配置）
├── Dockerfile                  # Docker 镜像定义
├── knowledge/articles/         # 往期文章知识库
└── src/assistant_flow/
    ├── main.py                 # Flow 主流程编排
    ├── crews/                  # 智能体团队
    │   ├── content_crew/       # 内容创作团队
    │   └── publishing_crew/    # 发布团队
    └── tools/                  # 自定义工具
        ├── langchain_tools.py  # 搜索/图片/格式/发布
        └── llamaindex_tools.py # RAG/风格/链接
```

## LangSmith 可观测性

项目已集成 [LangSmith](https://smith.langchain.com) 用于 LLM 调用链路的追踪与监控。

在 `.env` 中配置：

```bash
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=lsv2_pt_your_key
LANGSMITH_PROJECT=Wechat
```

启动时自动检测并初始化，所有 Agent 调用、Tool 调用、LLM 请求都将自动追踪。

详见主 [README.md](../README.md#langsmith-可观测性推荐) 了解完整用法。
