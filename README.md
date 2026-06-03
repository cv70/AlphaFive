# AlphaFive

一个 15x15 五子棋项目，包含 Tkinter 图形界面、棋盘逻辑、规则搜索 AI，以及可选的 PyTorch 价值网络训练代码。

## 功能

- AI 执黑先手，人类执白。
- 即使没有训练好的 `gomoku_ai.pth`，也会使用内置的启发式 + Negamax 搜索 AI。
- 若当前目录存在 `gomoku_ai.pth` 或 `model/gomoku_ai.pth`，启动时会自动加载模型并作为局面评估辅助。
- 支持重新开始、胜负/平局提示、棋盘星位绘制。

## 运行

```bash
python game.py
```

如果系统使用 Python 3 命令：

```bash
python3 game.py
```

依赖：

```bash
pip install torch
```

Tkinter 通常随 Python 安装；如果系统缺少 Tkinter，需要用系统包管理器安装对应的 `python-tk`/`tkinter` 包。

## 训练模型

`network.py` 保留了自我对弈和训练入口：

```bash
python network.py
```

训练会持续自我对弈并保存 `gomoku_ai.pth`。当前规则搜索 AI 已可独立运行；训练模型主要用于后续增强局面评估。
