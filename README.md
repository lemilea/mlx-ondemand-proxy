# mlx-ondemand-proxy

**Zero-dependency** Python standard-library on-demand proxy for local OpenAI-compatible LLM servers (`mlx_lm.server`, `llama-server`, `vllm`, etc.).

Keep your Apple Silicon unified memory (or GPU VRAM) completely free when idle: the proxy answers `/health` and `/v1/models` without loading weights, spawns your heavy model server on the first `/v1/...` request, streams responses (including SSE), and cleanly shuts the server down after a configurable idle timeout.

## How It Works

```
Client / Agent ──▶ mlx-ondemand-proxy (:8002)
                       ├─ GET /health, /v1/models ──▶ instant reply (0 RAM used)
                       └─ POST /v1/chat/completions ─▶ starts model server (:18002)
                                                       streams response
                                                       unloads after idle timeout
```

## Quick Start

No `pip install` needed—Python 3.9+ stdlib only.

```bash
export LLM_MODEL_NAME="mlx-community/Qwen2.5-32B-Instruct-4bit"
export LLM_SERVER_CMD="mlx_lm.server --model mlx-community/Qwen2.5-32B-Instruct-4bit --host 127.0.0.1 --port 18002"
export LLM_IDLE_SECONDS=120

python3 mlx_ondemand_proxy.py
```

Check status without waking the model:

```bash
curl http://127.0.0.1:8002/health
```

Force load or unload manually:

```bash
curl -X POST http://127.0.0.1:8002/admin/load
curl -X POST http://127.0.0.1:8002/admin/unload
```

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `LLM_PROXY_HOST` | `127.0.0.1` | Bind host for the proxy |
| `LLM_PROXY_PORT` | `8002` | Bind port for the proxy |
| `LLM_CHILD_HOST` | `127.0.0.1` | Host where the backend server listens |
| `LLM_CHILD_PORT` | `18002` | Port where the backend server listens |
| `LLM_IDLE_SECONDS` | `120` | Seconds of inactivity before unloading the model server |
| `LLM_START_TIMEOUT` | `300` | Max seconds to wait for backend readiness |
| `LLM_MODEL_NAME` | `local-model` | Model ID advertised on `/v1/models` |
| `LLM_SERVER_CMD` | `mlx_lm.server ...` | Exact command to start the backend server |
| `LLM_HEALTH_PATH` | `/v1/models` | Readiness probe path on the backend server |
| `LLM_WORK_DIR` | Current directory | Working directory for the backend process |
| `LLM_PROXY_LOG` | `~/.cache/mlx-ondemand-proxy/proxy.log` | Proxy log path (auto-truncated at 1 MB) |
| `LLM_CHILD_LOG` | `~/.cache/mlx-ondemand-proxy/server.log` | Backend stdout/stderr log path |

---

## 한국어 요약

외부 패키지 설치가 전혀 필요 없는(파이썬 표준 라이브러리 전용) **로컬 LLM 온디맨드 프록시**입니다. 평소에는 무거운 MLX·llama.cpp 서버를 꺼두어 Mac 통합 메모리(RAM)를 아끼고, 실제 `/v1/...` 요청이 들어올 때만 서버를 자동으로 띄워 스트리밍 응답을 전달한 뒤 일정 시간 요청이 없으면 자동 종료합니다.

## License

MIT License — see [LICENSE](LICENSE).
