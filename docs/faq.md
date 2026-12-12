# 常见问题与合规声明

## 1. Windows 中文路径下 `import ssl` 报错怎么办？

部分 Windows 环境下，若把 Python 虚拟环境（`.venv`）直接创建在包含中文字符的目录内，可能触发 `ImportError: DLL load failed while importing _ssl`。

**解决方法**：
1. 先运行 `ashare-bt selftest` 诊断环境；
2. 将虚拟环境建在纯英文路径（例如 `C:\venvs\ashare-bt`），项目代码仍可放在任意目录。

## 2. 为什么回测图表中文显示成方框？

`ashare_bt.plotting` 会按顺序自动探测 `Microsoft YaHei`、`SimHei`、`PingFang SC`、`Noto Sans CJK SC`、`WenQuanYi Micro Hei`。若在精简版 Linux 容器中运行，请安装任意中文字体（例如 `sudo apt install fonts-noto-cjk`）。

## 3. 合规与免责声明

- 本项目完全用于**量化工程架构学习、回测偏差教学与学术方法验证**；
- 本项目不构成任何投资建议、不提供个股推荐或实盘信号、不对任何策略收益作出承诺；
- 任何真实数据的获取、存储与使用均须遵守对应数据提供方的服务条款及法律法规。
