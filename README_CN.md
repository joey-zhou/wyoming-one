# wyoming-one

<p align="center">
  <strong>29MB 开箱即用 Wyoming + OpenAI 音频引擎——面向 Home Assistant 2026.12、Open WebUI、LibreChat、omi-ai 与 SillyTavern 的单二进制 Rust 纯 CPU ONNX 语音后端（ASR、Kokoro-82M TTS、家庭声纹门禁与浏览器零 HA 语音测试台）。</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/joey-zhou/wyoming-one/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/joey-zhou/wyoming-one/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://github.com/joey-zhou/wyoming-one/actions/workflows/docker.yml"><img alt="Multi-Arch Docker" src="https://github.com/joey-zhou/wyoming-one/actions/workflows/docker.yml/badge.svg" /></a>
  <a href="https://github.com/joey-zhou/wyoming-one/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/joey-zhou/wyoming-one?color=0F766E" /></a>
  <img alt="Rust" src="https://img.shields.io/badge/Rust-1.82%2B-orange?logo=rust" />
  <img alt="Memory" src="https://img.shields.io/badge/内存占用-%3C200MB-0F766E" />
  <img alt="Home Assistant" src="https://img.shields.io/badge/Home%20Assistant-2026.12%20Voice-18BCF2?logo=homeassistant" />
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-blue" />
</p>

<p align="center">
  <img alt="wyoming-one 与传统五容器 Python 方案对比演示" src="docs/assets/demo.gif" width="100%" />
</p>

---

> **独立社区项目声明**：`wyoming-one` 是面向 Home Assistant `2026.12` 与 Open Home Foundation `Wyoming` / `Voice Support` 协议打造的**独立开源本地语音引擎**，非 Nabu Casa 或 Open Home Foundation 官方项目。  
> **正式发布 `v0.3.0`**：直击上游卫星高频痛点（`OHF-Voice/linux-voice-assistant` `#290`、`#747`、`#765`）！新增纯 Rust **峰值/RMS 响度归一化 + 软限幅防爆音**与**内置/自定义 WAV 提示音**（全面打通 Wyoming 与 OpenAI `/v1/audio/speech`），为 STT/TTS/声纹子管道加上**超时熔断与结构化 `GET /api/diagnostics` 自检**，并升级 Vue 3 测试台 **Voiceprint Gate Live Simulator（声纹门控实时模拟仪表）**。默认 `whisper` 档位稳态 RSS 维持 **29 MB**（空载 15.8 MB）。

## 为什么需要 `wyoming-one`？

Home Assistant **2026.12** 正式推出下一代本地语音预览（通过 `:10900` 端口的 `Voice Support` 实现服务端二次唤醒核验与一口气说完指令），ESP32-S3 / Voice PE / 改造 Echo / Android 平板等本地语音卫星全面爆发。但家庭自托管本地语音后端仍存在四大核心痛点：

1. **5 个 Python 容器的内存地狱**：拼装 `wyoming-faster-whisper`、`wyoming-piper`、`wyoming-openwakeword`、声纹代理与 `app-voice-support` 往往在树莓派、N100 小主机或 NAS 上狂吃 **3–4 GB 内存**。
2. **传统 Piper 音色偏机械**：默认开源 TTS 音色已明显落后于新一代纯 CPU 毫秒级神经语音模型（如 Apache-2.0 的 **Kokoro-82M**）。
3. **缺少家庭声纹身份识别**：原生本地管线无法分辨“谁在说话”，无法做到父母可开锁/查日程、儿童或访客发出敏感指令自动拦截。
4. **延迟黑盒与停顿误截断**：一旦本地语音耗时飙到 3–5 秒或中间略微停顿就被截断（如“帮我关掉……呃……厨房的灯”），缺少实时原声波形与逐阶段毫秒瀑布图来一眼定位瓶颈。

`wyoming-one` 用**单个 `<200MB` 内存 Rust 二进制 / 单 Docker 容器**统管全部本地语音链路，原生同时支持 **Wyoming（`:10400`）** 与 **Home Assistant 2026.12 Voice Support（`:10900`）**，严格采用 **Clean-Room Apache-2.0 / MIT 纯 CPU ONNX 权重**，并内嵌 **Vue 3 实时波形与毫秒瀑布调试台**。

### 与传统多容器 Python Wyoming 方案对比

| 对比维度 | 传统多容器 Python Wyoming 方案 | `wyoming-one` |
|---|---|---|
| **部署与内存占用** | 4–5 个 Python 容器（约 3.5–4.0 GB 内存） | **1 个单二进制 Rust / 单容器（实测 29–60 MB，红线 <200 MB）** |
| **协议兼容** | 多服务分散在不同端口 | **统一支持 Wyoming (`:10400`) + HA 2026.12 Voice Support (`:10900`) + OpenAI 音频 API (`:8090/v1`)** |
| **语音识别 (ASR)** | 较重的 Python Faster-Whisper | **Clean-Room 纯 CPU ONNX（`whisper` / `sensevoice` / `parakeet` 三档可选）** |
| **语音合成 (TTS)** | 偏机械的旧版 Piper VITS | **高拟人 Kokoro-82M 神经 TTS（Apache-2.0，24 kHz 纯 CPU 实时）** |
| **家庭声纹鉴权** | 默认缺失（或停更 Python 代理） | **内置 NeMo TitaNet 家庭声纹门禁（Admin / Member / Child / Guest）** |
| **判停与无话宽限** | 仅靠静音阈值易截断停顿 | **1.5s 唤醒后无话宽限（对齐 PR #51）+ 纯 Rust `tract-onnx` 语义判停续等** |
| **测试台与可观测** | 仅文本日志 | **内嵌 Vue 3 零 HA 语音测试台 + 波形毫秒瀑布 + 浏览器录声纹（`:8090`）** |

---

## 系统架构

```mermaid
flowchart LR
    subgraph Satellites["本地语音卫星设备"]
        ESP["ESP32-S3 / Voice PE (ESPHome)"]
        AND["Android HA 伴生端 / 墙面中控"]
        ECHO["Linux / 本地改造智能音箱"]
    end

    HA["Home Assistant 2026.12\nAssist 管线 + Voice Support"]

    subgraph Engine["wyoming-one (单二进制 Rust，<200MB 内存)"]
        WYO["Wyoming TCP (:10400)\nSTT + TTS + 音频帧事件"]
        VS["Voice Support HTTP (:10900)\n/info, /run, /health"]
        POOL["有界 CPU ONNX 推理池\nClean-Room Apache-2.0 / MIT 权重"]
        ASR["中英双语 ONNX ASR"]
        TTS["Kokoro-82M 神经 TTS"]
        SPK["家庭声纹权限门禁\nAdmin / Member / Child / Guest"]
        TURN["语义判停模块\nopenturn-zh-onnx / 韵律续等"]
        HUD["内嵌 Vue 3 调试台 (:8090)\n实时波形 + 毫秒瀑布 + 声纹录入"]
    end

    ESP & AND & ECHO <--> HA
    HA <--> WYO & VS
    WYO & VS --> POOL
    POOL --> ASR & TTS & SPK & TURN
    POOL -.->|实时追踪与波形| HUD
```

完整双协议帧格式、有界 CPU ONNX 推理池隔离与 Clean-Room 权重合规约束请参阅 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 核心特性

- [x] **OpenAI 兼容音频后端（`:8090/v1`）**：同端口暴露 `GET /v1/models`、`POST /v1/audio/transcriptions`（支持 multipart WAV/PCM、`language`、JSON/text/verbose_json 及可选 `X-Speaker-*` 声纹角色响应头）和 `POST /v1/audio/speech`（Kokoro-82M 返回 WAV/PCM，支持 `voice` / `speed` / `normalize` / `target_dbfs` / `gain_db` / `chime`），内置 CORS 供 Open WebUI / LibreChat / `omi-ai` / SillyTavern 一行 URL 直连。
- [x] **响度归一化与自定义提示音**：纯 Rust 峰值/RMS 响度归一化与平滑软限幅（解决卫星播报过小且防爆音），支持合成或自定义 WAV 唤醒确认音与播报前导提示音（`GET /api/chime`）。
- [x] **子管道超时熔断与自检诊断**：为 ASR / TTS / 声纹配置超时隔离、熔断保护、静音/采样率校验与结构化 `GET /api/diagnostics` 报告，单次异常绝不拖死 Wyoming TCP 长连接。
- [x] **双协议原生一体兼容**：单进程同时提供 Wyoming TCP（`:10400`）STT/TTS 服务与 Home Assistant `2026.12` Voice Support（`:10900`）`/info`、`/run`、`/health` 接口，对齐上游 `OHF-Voice/app-voice-support` PR #51 将默认唤醒后无话宽限设为 **`1.5s`**（`stt-vad-waiting`）。
- [x] **多档 Clean-Room 高速 ASR**：支持 `--asr-profile whisper`（默认 `<200 MB` 内存）、`sensevoice`（极速中英日韩粤 int8）与 `parakeet`（极速英文与 24 种欧洲语言 TDT），按子目录隔离互不覆盖。
- [x] **家庭声纹角色门禁**：本地比对已录入声纹（`Admin` / `Member` / `Child` / `Guest`），在意图进入 Home Assistant 前自动拦截访客/儿童触发开锁、撤防等敏感动作。
- [x] **Quick Voice Playground 与毫秒瀑布台（`:8090`）**：通过 `rust-embed` 内嵌 Vue 3 调试台（兼容 HA Ingress），支持浏览器零 HA 按住说话一键体验 ASR 转写 + 声纹角色判定 + Kokoro 合成回放 + 响度/提示音试听 + **声纹门控实时模拟仪表（Cosine vs 阈值线与拦截卡片）** + 实时自检面板与毫秒瀑布图，并支持一键录声纹。
- [x] **Clean-Room 许可洁净**：严格选用允许商用的开源权重（`Whisper int8` MIT、`Kokoro-82M` Apache-2.0、`NeMo TitaNet` Apache-2.0、`Silero VAD` MIT、`SenseVoice-Small` FunASR-1.1/Apache-2.0 导出、`Parakeet-TDT-0.6B-v3` CC-BY-4.0），零 `CC-BY-NC-ND`（`ST-CMDS`/`RAMC`）污染。
- [x] **语义判停扩展**：基于纯 Rust `tract-onnx` 挂接 Apache-2.0 语义判停模型 `zzq980308/openturn-zh-onnx`（带停顿宽限续等与韵律回退），解决说话中途停顿被提前打断的痛点。
- [x] **一键 Home Assistant Add-on 与多架构镜像**：提供标准 Add-on 仓库清单（`amd64` + `aarch64`，内置侧边栏 Ingress）及开箱即用的 GHCR `linux/amd64` / `linux/arm64` 镜像，完美适配树莓派 5、Intel N100 与家用 NAS。

---

## 一行 URL 接入 OpenAI 生态

将 **Open WebUI**、**LibreChat**、**`omi-ai`**、**SillyTavern** 或任何 OpenAI SDK 客户端直接指向 `8090` 端口：

```text
Base URL: http://<your-host>:8090/v1
API Key:  任意非空字符串（本地不校验）
STT 模型: whisper-1  (或 wyoming-one-sensevoice / wyoming-one-parakeet)
TTS 模型: tts-1 / kokoro-82m  (音色: alloy, kokoro-en-heart, kokoro-en-adam, kokoro-zh-xiaobei, kokoro-zh-yunjian)
```

```bash
# 查看可用 STT / TTS 模型列表
curl http://127.0.0.1:8090/v1/models

# 上传 WAV/PCM 转写（支持 JSON / text / verbose_json 及可选 X-Speaker-* 响应头）
curl -X POST http://127.0.0.1:8090/v1/audio/transcriptions \
  -F "file=@sample.wav" -F "model=whisper-1" -F "language=zh" -D -

# 调用 Kokoro-82M 合成 WAV 或原始 24 kHz PCM（支持按需归一化、增益与前导提示音）
curl -X POST http://127.0.0.1:8090/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","input":"你好，我是本地语音引擎。","voice":"kokoro-zh-xiaobei","speed":1.0,"normalize":"peak","gain_db":3.0,"chime":true,"response_format":"wav"}' \
  --output reply.wav
```

### Clean-Room ASR 档位对比（`--asr-profile`）

| 档位 | 模型包 | 支持语言 | 上游许可 | 内存定位 |
|---|---|---|---|---|
| `whisper` *（默认）* | `sherpa-onnx-whisper-tiny` int8 | 多语（中英等） | MIT | **<200 MB（稳态 29 MB）** |
| `sensevoice` | `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` int8 | 中/英/日/韩/粤 | FunASR-1.1 / Apache-2.0 导出 | 高速档（建议 ≥512 MB） |
| `parakeet` | `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | 英文 + 24 种欧洲语言 | CC-BY-4.0 | 高速档（建议 ≥1 GB） |

```bash
wyoming-one pull-models --asr-profile sensevoice
wyoming-one serve --asr-profile sensevoice --no-speech-grace-ms 1500
```

---

## 快速开始

### 方式一：Home Assistant Add-on 一键安装（推荐）

[![一键添加至我的 Home Assistant](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fjoey-zhou%2Fwyoming-one)

1. 点击上方按钮（或在 Home Assistant 中打开 **设置 → 加载项（Add-ons）→ 加载项商店 → 右上角 ⋮ → 仓库** 手动添加 `https://github.com/joey-zhou/wyoming-one`）。
2. 找到 **wyoming-one**，点击 **安装** 并 **启动**。
3. 直接点击侧边栏 **wyoming-one**（Ingress）即可用浏览器麦克风录入家庭成员声纹、实时查看毫秒瀑布图。
4. 在集成中添加 **Wyoming Protocol** 指向端口 `10400`，按需在 **Voice Support** 指向端口 `10900`。

### 方式二：预构建多架构 Docker 镜像（`linux/amd64` & `linux/arm64`）

```bash
docker run -d \
  --name wyoming-one \
  --restart unless-stopped \
  -p 10400:10400 \
  -p 10900:10900 \
  -p 8090:8090 \
  -v ./models:/app/models \
  -v ./data:/app/data \
  -e WYOMING_ONE_AUTO_PULL_MODELS=true \
  ghcr.io/joey-zhou/wyoming-one:latest
```

或直接用仓库内 `docker-compose.yml` 一键拉起 Home Assistant `2026.12` 本地联调栈：

```bash
docker compose up -d --build
```

### 方式三：免编译单二进制直接运行（`linux-x86_64` / `linux-aarch64`）

从 [GitHub Releases](https://github.com/joey-zhou/wyoming-one/releases/latest) 直接下载独立可执行文件（无需 Docker 或 Rust 工具链）：

```bash
# Linux x86_64 示例（树莓派 5 / ARM64 请换为 linux-aarch64）
curl -fLO https://github.com/joey-zhou/wyoming-one/releases/latest/download/wyoming-one-v0.3.0-linux-x86_64.tar.gz
tar -xzf wyoming-one-v0.3.0-linux-x86_64.tar.gz
cd wyoming-one-v0.3.0-linux-x86_64
./wyoming-one pull-models
./wyoming-one serve
```

### 方式四：源码编译单二进制运行

```bash
git clone https://github.com/joey-zhou/wyoming-one.git
cd wyoming-one
(cd web && npm ci && npm run build)
cargo build --release
./target/release/wyoming-one pull-models
./target/release/wyoming-one doctor
./target/release/wyoming-one enroll Dad admin /path/to/dad.wav
./target/release/wyoming-one serve
```

默认端口：
- Wyoming 协议 TCP 端口：`localhost:10400`
- HA 2026.12 Voice Support HTTP：`http://localhost:10900`
- 内嵌语音测试台、毫秒瀑布图与 OpenAI 音频 API（`/v1`）：`http://127.0.0.1:8090`
- 本地 HA 联调界面（使用 `docker-compose.yml` 时）：`http://localhost:8123`

---

## 目录结构

```text
wyoming-one/
├── Cargo.toml                 # 独立自包含 Rust 工程（2021 edition，极致体积发布配置）
├── Dockerfile                 # 多阶段 Linux 静态构建镜像（内置 jemalloc 低内存页回收）
├── repository.yaml            # Home Assistant Add-on 仓库描述清单
├── wyoming-one/               # Home Assistant Add-on 封装包（config.yaml、Ingress、中英翻译与文档）
├── .github/workflows/         # CI（fmt/clippy/test）与原生 amd64 + arm64 GHCR 多架构发布流
├── src/
│   ├── main.rs                # 零 unsafe CLI 入口（serve / pull-models / enroll / doctor）
│   ├── config.rs              # 环境变量配置与受限敏感词策略默认项
│   ├── audio.rs               # PCM16/WAV 编解码、抗混叠重采样与波形峰值包络
│   ├── speaker/               # 家庭声纹余弦匹配、角色门禁与本地 JSON 持久化
│   ├── trace.rs               # 毫秒级阶段延迟瀑布聚合与实时广播中心
│   ├── onnx/                  # 有界 CPU ONNX 推理池与 Clean-Room 权重下载/审计
│   ├── turn/                  # 可选 Clean-Room 语义判停模块（`openturn-zh-onnx`）
│   ├── wyoming/               # Wyoming TCP (:10400) 帧编解码、ASR 与 Kokoro 流式 TTS
│   ├── voice_support/         # HA 2026.12 (:10900) /info /health /run 滚动缓冲核验服务
│   └── hud/                   # 内嵌 Vue 3 测试台、毫秒瀑布与 OpenAI /v1 音频接口 (:8090)
├── web/                       # Vue 3 + TypeScript 实时波形、毫秒瀑布与浏览器录声纹前端
├── docker-compose.yml         # Home Assistant 2026.12 + wyoming-one 本地联调编排
├── docs/
│   ├── ARCHITECTURE.md        # 双协议规范、ONNX 线程池隔离与洁净许可设计
│   └── assets/demo.gif        # 15 秒无声分屏性能对比与声纹拦截演示动图
├── README.md
├── README_CN.md
└── LICENSE                    # Apache License 2.0
```

---

## 路线图

- **v0.1.0（已发布）**：打通 Wyoming `:10400` + HA 2026.12 Voice Support `:10900`、`1+1+1` Clean-Room 纯 CPU ONNX 引擎（Whisper int8 + Kokoro-82M + NeMo TitaNet）、内嵌 Vue 3 实时波形毫秒瀑布与录声纹台（`:8090` + Ingress）、`tract-onnx` 语义判停挂接、Home Assistant Add-on 封装与原生 `amd64`/`arm64` GHCR 镜像。
- **v0.2.0（已发布）**：升级为 29 MB 开箱即用 OpenAI 音频后端（`/v1/models`、`/v1/audio/transcriptions`、`/v1/audio/speech` 及可选 `X-Speaker-*` 响应头），新增 Clean-Room 高速 ASR 档位（`--asr-profile whisper|sensevoice|parakeet`），对齐上游 PR #51 将默认无话宽限设为 `1.5s`，并上线浏览器 **Quick Voice Playground** 零 HA 一键语音测试台。
- **v0.3.0（已发布）**：新增峰值/RMS 响度归一化与软限幅防爆音、内置/自定义 WAV 提示音（`GET /api/chime` 及 `/v1/audio/speech` 的 `normalize`/`gain_db`/`chime`），新增子管道超时熔断与结构化 `GET /api/diagnostics` 自检报告，并上线 Vue 3 **声纹门控实时模拟仪表**。
- **v0.4（多卫星协同路由）**：多台 ESP32-S3 / Voice PE 同屋唤醒仲裁、流式增量转写输出与自定义声纹身份自动化 Webhook。

---

## 致谢与协议

- 面向 [Home Assistant](https://www.home-assistant.io/) 与 [Open Home Foundation Voice](https://github.com/OHF-Voice) 本地语音开源生态构建。
- 本项目基于 [Apache License 2.0](LICENSE) 开源。
