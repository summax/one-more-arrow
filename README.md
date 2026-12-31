# 一箭又一箭 · One More Arrow

[![Offline tests](https://github.com/summax/one-more-arrow/actions/workflows/ci.yml/badge.svg)](https://github.com/summax/one-more-arrow/actions/workflows/ci.yml) [![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

一个面向《一箭又一箭》的视觉解谜助手：从截图识别棋盘和箭头，规划可清除顺序，在明确开打后逐步验证输入，并把决策留给离线回放。实盘使用 Windows 的窗口截图和消息，不读写游戏进程内存，也不注入代码。

A vision-based arrow puzzle solver for Windows, with offline inspection, reproducible planning and replay. The offline test suite does not require the game or WeChat.

## 安装与离线验证

需要 **Python 3.11**。实盘仅支持 Windows 上已识别的微信小游戏窗口布局；离线检查、回放和测试不需要游戏窗口，CI 在 Windows 和 Linux 上运行。

```console
git clone https://github.com/summax/one-more-arrow.git
cd one-more-arrow
python -m venv .venv
```

激活虚拟环境后再安装依赖：Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1`，Git Bash 用 `source .venv/Scripts/activate`，Linux/macOS 用 `source .venv/bin/activate`。也可以直接使用虚拟环境内的 Python，无须激活。

```console
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B tools/autoplay.py --help
```

公开测试使用程序生成的盘面和模拟输入，不附带真实游戏截图。可以用自己保存在本机的完整窗口截图试一下只读识别：

```console
python -B tools/autoplay.py inspect --image "path/to/your-window.png"
```

## 实盘：先检查，再决定是否开打

**第一支箭会启动游戏倒计时，`--probe-only` 单击也一样。** 除非明确要开始或继续这一局，否则不要加 `--start`。测试和回放不需要这个参数。

| 命令 | 行为 |
| --- | --- |
| `python -B tools/autoplay.py inspect` | 后台截图并检查识别，不发送任何输入。 |
| `python -B tools/autoplay.py play --prepare-only --zoom-steps 0` | 允许打开或关闭已识别的规则页；不点击箭头、不复活、不进下一关。去掉 `--zoom-steps 0` 才允许在满足条件时尝试缩放。 |
| `python -B tools/autoplay.py play --start` | 明确授权本次执行，只打一关。截图、规划、输入、验证都在同一流程内。 |
| `python -B tools/autoplay.py play --start --probe-only straight --zoom-steps 0` | 明确授权一次非转弯通道探测，最多点一支箭，然后停下；会启动计时，不复活也不进入下一关。 |

- 窗口须已打开且未最小化；正式入口不置前、不移动鼠标。窗口不符合条件、当前布局或控件无法确认时，先检查留痕，不要用旧坐标重试。用 `Ctrl+C` 可结束执行，但已发送的输入无法撤回。
- 已计时的棋盘可用 `play --start --resume --rule-note "已核实的本关规则"`。`--reference` 只接受同关同缩放的先前稳定帧作为格距线索，不能用旧图替代当前帧。
- `--revives N` 显式授权最多 `N` 次复活尝试（默认 `0`）；`--next` 仅在识别到胜利后进入下一关，不点下一关箭头。没有扣体力重开功能。`--label` 只是留痕标签，不是关卡身份校验。

### 覆盖范围与限制

- 能处理已识别的彩色网格箭头，并等待真实画面确认前置箭头让路。黑白箭头、无法确认的障碍、弹窗或布局不按普通盘面猜测。
- 关卡形式与场上元素分开处理。用 `play --help` 查看 `--form`、`--portal` / `--portal-pair`、`--count-block`、`--giant`、`--shark` / `--shark-box`、`--star`、`--turn`；手工指定规则须用 `--rule-note` 留确认依据，像素坐标以当前画布和缩放为准。
- **转弯通道仍属实验范围。** 能识别已知 L 形并避免误点；普通执行不自动穿行。专用 `play --start --probe-only turn --zoom-steps 0` 只考虑识别为 `1`、入口与出口侧当前都畅通的通道。穿行和消失判据已有离线回归，未作为实盘通关能力验收。
- `model_gate_passed` 只说明该帧的模型通过检查；「已发送」「箭头离开原位置」「识别到胜利」「无人介入通关」不是同一件事。

## 留痕与复盘

每次尝试默认新建 `runs/autoplay/attempt_…/`，不覆盖其他尝试，可用 `--out` 改父目录。用实际尝试目录替换下面的占位路径：

```console
python -B tools/autoplay.py replay "runs/autoplay/attempt_…" --reanalyze
python -B tools/autoplay.py review "runs/autoplay/attempt_…" --manual unknown --note "仅看到胜利页，无法判断是否有人接管"
```

| 文件 | 内容 |
| --- | --- |
| `manifest.json`、`sources/` | 参数与环境、当时源码的文本副本；回放不会执行这些副本。 |
| `frames/`、`plans/` | 实际截图、识别与占用模型、候选路径和拒绝原因。 |
| `events.jsonl` | 输入前后帧、坐标、发送状态、依赖清除证据。 |
| `result.json`、`review.jsonl` | 机器观察的结果及之后独立追加的人工归因。 |

回放不点游戏。新版与旧记录计算不同会列出差异；原始记录不被回放改写。`runs/` 及历史回归素材留在本机；公开反馈前须审查截图、操作系统窗口信息和日志，优先分享合成复现。

## 维护入口

- `tools/autoplay.py`：统一命令行入口、窗口与离线接口、回放；`tools/play_session.py`：有明确开打门槛的执行和核验。
- `tools/game_screen.py` / `screen_glyphs.json`：页面与控件识别；`tools/vision.py` / `board_plan.py`：视觉网格、规则占用、路径规划和像素校验。
- `tools/run_evidence.py`：独立留痕；`tests/test_offline.py`：公开的合成回归入口。

贡献前请读 [CONTRIBUTING.md](CONTRIBUTING.md)。本项目是非官方工具；请只在获授权的环境中使用，并遵守游戏与平台条款。仓库内有权授权的原创代码和文档按 [MIT](LICENSE) 许可发布；游戏、平台名称及第三方素材不在该许可内。
