# DeepSeek Reasoning Proxy

本仓库提供一个用 Python 编写的 **OpenAI 兼容 HTTP 代理**，部署在客户端与 **[DeepSeek](https://www.deepseek.com/)**（或同类兼容接口）之间。它会从模型响应中**记录** `reasoning_content`，并在后续 `chat/completions` 请求里，把客户端漏传的 **`reasoning_content` 自动补回到历史 `assistant` 消息中**，从而减少「思考 / 推理」模型在**多轮对话**与**工具调用**场景下常见的校验失败问题。

适用场景示例：在 **[Cursor](https://cursor.com)** 使用 **BYOK（自带密钥）** 对接 DeepSeek 时，上游有时要求回传完整的 `reasoning_content`，而客户端历史消息可能未携带该字段。

本软件面向**自托管**使用，采用 **MIT** 开源许可证。

## 功能说明

- **`POST /v1/chat/completions`**
  - 对 JSON 请求体进行处理：当历史里存在未带 `reasoning_content` 的 `assistant` 消息时，尝试**注入**代理已知的内容。
  - 对**非流式** JSON 响应，从 `choices[].message` 中记录 `reasoning_content`。
  - 对 **SSE**（`text/event-stream`）响应，解析各 `data:` 帧，累积 `delta.reasoning_content` 并尽量在流结束时写入缓存。
- **其它 `/v1/*` 路径**：透明转发（不修改请求体），例如模型列表；若上游在 `/v1/...` 下还提供其它兼容接口，也会一并转发。

## 注入策略（两层）

1. **按会话顺序缓存（推荐）**  
   若客户端在请求中带有一个稳定的会话头（由 `DSP_SESSION_HEADER` 配置，默认为 **`X-Reasoning-Session-Id`**），代理会按轮次顺序保存各轮 `assistant` 的推理文本，并在补全时按顺序对齐，**准确性最好**。

2. **按消息内容指纹缓存（可不带头）**  
   对每条被代理「见过」的 `assistant` 消息，用 `{role, content, tool_calls, function_call}` 生成指纹，并映射到最近一次观测到的 `reasoning_content`。对常见的「整段历史回放」客户端，只要 `assistant` 文本与此前经本代理转发的内容一致，通常即可命中。

## 限制说明

- 若客户端漏传 `reasoning_content`，且本代理**从未**通过该对话记录过相应 `assistant` 轮次（例如：冷启动、历史截断、文本不一致等），代理**无法凭空还原**原始推理过程。
- 可选：将 `DSP_INJECT_EMPTY_REASONING_WHEN_MISSING=true`，在完全未知时注入空字符串 **`""`**（是否被上游接受取决于 DeepSeek 端校验规则）。

## 单实例部署说明

当前实现将缓存放在**进程内存**中。

- **只跑一个实例**（单机单进程或单容器）时，这是推荐部署方式：无需 Redis、无需负载均衡「粘滞会话」。
- **进程或容器重启**后，内存缓存会清空；若需要跨重启保留，可再考虑外挂存储（本仓库默认未实现）。

## 配置项

环境变量统一使用前缀 **`DSP_`**：

| 变量名 | 默认值 | 含义 |
|---|---|---|
| `DSP_UPSTREAM_BASE_URL` | `https://api.deepseek.com` | 上游 OpenAI 兼容 API 根地址（**不要**末尾斜杠） |
| `DSP_HOST` | `0.0.0.0` | 监听地址 |
| `DSP_PORT` | `18080` | 监听端口（若与其它服务冲突，可改为任意本机空闲端口） |
| `DSP_SESSION_HEADER` | `X-Reasoning-Session-Id` | 用作会话范围的请求头名称 |
| `DSP_CACHE_MAX_ENTRIES` | `100000` | 推理缓存最大条数（上限控制） |
| `DSP_CACHE_TTL_SECONDS` | `604800` | 缓存 TTL（秒） |
| `DSP_INJECT_EMPTY_REASONING_WHEN_MISSING` | `true` | 非工具轮次缓存未命中时是否注入空字符串；**带 `tool_calls` 的 assistant 轮次在缺字段时总会尝试补全** |
| `DSP_STRIP_MULTIMODAL_CONTENT` | `true` | 将 Cursor 传来的 `image_url` 等多模态片段转为纯文本（DeepSeek 对话接口不支持图片） |
| `DSP_MULTIMODAL_PLACEHOLDER` | 见配置默认值 | 替换图片/附件时插入的占位说明文字 |
| `DSP_EXTRA_UPSTREAM_HEADERS` | `""` | 额外转发到上游的请求头，逗号分隔 |
| `DSP_CORS_ORIGINS` | `*` | CORS 允许来源（`*` 或逗号分隔多个源） |
| `DSP_LOG_LEVEL` | `INFO` | 日志级别 |
| `DSP_REQUEST_TIMEOUT_SECONDS` | `600` | 上游请求超时（秒） |

**关于鉴权**：代理会把 `Authorization`、`OpenAI-*` 等头转发给上游。常见用法是仍把**真实 API Key 放在 Cursor 里**，仅把 Cursor 的接口地址改为指向本代理，由代理再转给 DeepSeek。

## 本地运行

```bash
git clone <你的仓库地址>.git
cd deepseek-reasoning-proxy
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
python -m deepseek_reasoning_proxy
```

健康检查：

```bash
curl -fsS http://127.0.0.1:18080/healthz
```

## 使用 Docker

```bash
docker compose up --build -d
```

国内服务器若拉 PyPI 很慢，可指定镜像再构建（示例为清华源）：

```bash
docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
docker compose up -d
```

依赖版本已写在 `requirements.txt` 中锁定，避免 `pip` 长时间回溯解析失败。

## 在 Cursor 中指向本代理

将 OpenAI 兼容的 **Base URL** 配置为（按你实际主机与端口修改）：

`http://<你的主机>:18080/v1`

（Cursor 各版本界面文案可能略有不同。）

若可以配置自定义请求头，建议为每个对话设置稳定的 **`X-Reasoning-Session-Id`**，补全效果通常最可靠。无法配置时，多数情况下仍可依赖**内容指纹**命中。

若走公网访问，强烈建议在 Nginx 或其它反代后面启用 **HTTPS**，再在 Cursor 里填写 `https://.../v1`。

## 配合 Nginx 反向代理

本代理监听本机端口（默认 **`18080`**，可通过 `DSP_PORT` 修改）。Nginx 对外提供 443，将流量转到本机即可。

下面是一段典型配置（请把域名、证书路径、`proxy_pass` 端口改成你的实际值）：

```nginx
server {
    listen 443 ssl http2;
    server_name deepseek-proxy.example.com;

    ssl_certificate     /etc/nginx/ssl/fullchain.pem;
    ssl_certificate_key /etc/nginx/ssl/privkey.pem;

    location / {
        proxy_pass http://127.0.0.1:18080;
        proxy_http_version 1.1;

        proxy_set_header Host              $host;
        proxy_set_header X-Real-IP         $remote_addr;
        proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # 聊天 / SSE 流式：关闭缓冲，避免流被攒满才返回
        proxy_buffering          off;
        proxy_cache              off;
        gzip                     off;

        # 长连接与大响应（按需要可调大）
        proxy_read_timeout  3600s;
        proxy_send_timeout  3600s;
    }
}
```

配置完成后重载 Nginx：`sudo nginx -t && sudo nginx -s reload`。

在 Cursor 中的 Base URL 应写为：

`https://deepseek-proxy.example.com/v1`

（若暂时只用 HTTP 内网调试，可把 `listen` 改为 `80` 并去掉 SSL 相关两行，`proxy_pass` 仍指向本机 `DSP_PORT`。）

## 故障排查

### `unknown variant image_url, expected text`

Cursor 会把**截图、粘贴图片**放进 `messages[].content` 的 `image_url` 字段；DeepSeek 普通对话 API **只接受纯文本**。代理默认会把图片转成占位说明文字（`DSP_STRIP_MULTIMODAL_CONTENT=true`）。更新代码后重建容器，日志里应出现 `Converted multimodal content to text at messages[...]`。

若你必须让模型「看图」，需要换 DeepSeek 支持视觉的接口/模型，本代理当前只做文本对话兼容。

### `Missing reasoning_content`

1. **确认 Cursor 的 Base URL 指向本代理**（`https://你的域名/v1`），而不是直连 `api.deepseek.com`。
2. **工具调用场景**：历史里带 `tool_calls` 的 `assistant` 必须带回 `reasoning_content`；代理会尝试补全。
3. **看容器日志**：`Injected reasoning_content` 为成功；`Missing reasoning_content and no cache hit` 表示缓存未命中（代理重启或未走代理）。
4. 部署：`docker compose up --build -d`，`docker compose logs -f`。

## 开发与测试

```bash
pytest
```

## 许可证

MIT，详见仓库内 `LICENSE` 文件。
