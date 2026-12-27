# ArchVector-PNG2SVG · 图矢智构

**面向第二届国际工程智能大赛 · 工程智能图模 CAD+ 赛道「工程图纸矢量重建（PNG2SVG）」的零 GPU、封闭内网就绪自动化矢量重建系统**

[![Competition](https://img.shields.io/badge/Tianchi-Race%20532537-blue)]() [![Prize](https://img.shields.io/badge/Pure%20Cash-RMB%2050%2C000-green)]() [![Paired Track](https://img.shields.io/badge/Paired%20with%20532538-RMB%20100%2C000-teal)]() [![Compute](https://img.shields.io/badge/Compute-100%25%20Offline%20CPU-brightgreen)]() [![Score](https://img.shields.io/badge/Benchmark-94.83%2F100-success)]()

## 项目简介

**ArchVector-PNG2SVG** 是一套 100% 原创、确定性、纯本地 CPU 运行、零 GPU 且零公网依赖的工程图纸栅格转矢量（`PNG -> SVG`）自动化重建引擎，专为阿里云天池 **[工程图纸矢量重建（PNG2SVG，赛事编号 532537）](https://tianchi.aliyun.com/competition/entrance/532537/introduction)** 打造，并与同赛道姊妹题 **[基于 CAD 图纸的 BIM 重建（CAD2BIM，赛事编号 532538）](https://tianchi.aliyun.com/competition/entrance/532538/introduction)** 构成单账号联动、总奖金池 **100,000 元（税前）** 的完整「工程智能图模 CAD+」技术栈。

### 严格对齐天池 532537 官方规范与 100 分评分公式

| 评价项目 | 官方权重 | ArchVector-PNG2SVG 核心技术对齐 |
| --- | --- | --- |
| **矢量图元匹配** | **40%** | 仅输出官方允许的 4 类对象（`<line>`、单段等半径圆弧 `<path>`、`<circle>`、`<text>`）；实心块外轮廓与细线中轴骨架分离 + Kåsa 最小二乘圆/圆弧拟合 + 互补圆弧合并 + 正交对齐与共线节点桥接，4px 容差重合度均值 **98.73%** |
| **工程语义类别** | **30%** | 覆盖官方 30 类目标工程对象 + `annotation` 通用标注，图框与标题栏严格不误标（规避宏平均误报罚分）；6 套多专业基准语义宏平均 F1 达 **92.25%** |
| **图面渲染一致性** | **20%** | 去文字后按输入原图 `W×H` 像素坐标系渲染，双向 4px 像素覆盖率 F1 均值达 **99.49%** |
| **文字识别与定位** | **10%** | 几何矢量化前精准分离横排/竖排（`-90°`）文字与轴号圆泡内字符，双引擎离线恢复（本地 `tesseract` + 纯 Python 模板相关回退），严格将 `transform="rotate(...)"` 写在 `<text>` 属性上并支持 `6B25`↔`6Φ25` 等价规范化 |

---

## 本地六套多专业工程图纸基准与消融实测

在覆盖**住宅建筑平面、结构梁柱平法配筋、办公核心筒与 45° 斜墙、独立承台与桩位基础、地下车库停车位、扫描噪点压力测试**的 6 套 `1280×960` 确定性工程图纸基准上（单核/轻量 CPU 实测）：

| 编号 | 图纸类型 | 矢量 F1 (40%) | 语义 F1 (30%) | 渲染 F1 (20%) | 文字 F1 (10%) | **ArchVector 总分** | Naive 基线总分 | **提升 (Δ)** | 单图耗时 | 图元数（压缩比） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `001` | 住宅首层建筑平面图 | 98.89% | 92.93% | 100.00% | 83.61% | **95.79** | 55.55 | **+40.24** | 1.00s | 241 vs 1359 (5.6×) |
| `002` | 结构梁柱平法配筋图 | 98.39% | 90.03% | 98.61% | 71.79% | **93.27** | 54.88 | **+38.38** | 0.94s | 184 vs 959 (5.2×) |
| `003` | 办公楼核心筒与幕墙图 | 98.52% | 96.05% | 98.89% | 78.18% | **95.82** | 55.04 | **+40.78** | 0.81s | 178 vs 972 (5.5×) |
| `004` | 基础承台与桩位平面图 | 99.96% | 90.75% | 100.00% | 75.29% | **94.74** | 51.80 | **+42.93** | 0.69s | 136 vs 1150 (8.5×) |
| `005` | 地下车库与停车位图 | 98.58% | 96.49% | 99.95% | 85.71% | **96.94** | 56.49 | **+40.45** | 0.83s | 233 vs 1328 (5.7×) |
| `006` | 扫描噪点压力测试图 | 98.05% | 87.28% | 99.49% | 70.91% | **92.39** | 55.51 | **+36.88** | 0.89s | 276 vs 1394 (5.1×) |
| **均值** | **6 套工程图纸平均** | **98.73%** | **92.25%** | **99.49%** | **77.58%** | **94.83** | **54.88** | **+39.94** | **0.86s** | **208 vs 1194 (5.7×)** |

> **封闭内网无二进制回退验证**：启用 `--no-tesseract` 强制关闭外部 OCR 二进制后，纯 Python 模板回退在 `001` 仍取得 **95.79 / 100**（单图仅 **0.50s**），确保在无公网、无外部二进制的复赛封闭内网中稳定运行。

---

## 快速开始

### 环境依赖（纯 CPU 科学计算库，无 GPU / 无付费 API）

```bash
pip install -r requirements.txt
```

### 1. 官方测试集一键批量重建并打包平铺 `submission.zip`

解压官方初赛测试集（`AI4E-2026-preliminary-png2svg.zip`，目录结构 `001/input/drawing.png` … `020/input/drawing.png`）后，一条命令即可完成全部 20 题重建、整题级合规校验（命名空间 / 画布尺寸 / 禁外链 / 单弧路径）及平铺根目录打包（`001.svg` … `020.svg`）：

```bash
python3 -m png2svg.cli batch \
  --input-dir /path/to/AI4E-2026-preliminary-png2svg \
  --output-zip submission.zip
```

### 2. 单图重建与合规审计

```bash
python3 -m png2svg.cli reconstruct \
  --input /path/to/001/input/drawing.png \
  --instruction /path/to/001/instruction.md \
  --output 001.svg
```

### 3. 公开样题离线评分（官方四维 100 分指标）

```bash
python3 -m png2svg.cli evaluate \
  --pred-dir outputs/sample_svgs \
  --ref-dir /path/to/AI4E-2026-sample-png2svg \
  --report-json outputs/sample_eval.json
```

### 4. 一键复现本地 6 图消融基准与交互式检视台数据

```bash
python3 -m png2svg.cli benchmark \
  --benchmark-dir outputs/bench_cases \
  --output-dir outputs/bench_run \
  --showcase-json docs/showcase_data.json
```

打开零 CDN 交互式 PNG vs SVG 叠加/差异检视工作台（支持 GitHub Pages 直接发布）：

```bash
python3 -m http.server -d docs 8000
# 浏览器访问 http://localhost:8000
```

### 5. 运行自动化单元测试套件

```bash
pytest -v
```

---

## 项目目录结构

```text
├── png2svg/
│   ├── spec.py                # 天池 532537 官方 30 类语义、公差、权重与 W3C 圆弧数学
│   ├── instruction_parser.py  # 可选 instruction.md 专业（建筑/结构）与比例上下文解析
│   ├── preprocess.py          # 极性自适应二值化、局部背景去噪、实心/细线分离
│   ├── text_extractor.py      # 连通域图文分离、横/竖排聚类、双引擎离线 OCR 恢复
│   ├── geometry.py            # 实心外轮廓、中轴骨架图追踪、Kåsa 圆/弧拟合、正交与共线优化
│   ├── semantics.py           # 30 类工程对象 + annotation 确定性几何拓扑语义分类器
│   ├── svg_io.py              # 严苛合规 SVG 读写器、整题级零分项拦截器、平铺 ZIP 校验器
│   ├── evaluator.py           # 官方 40/30/20/10 四维百分制本地精确评测引擎
│   ├── pipeline.py            # 端到端重建主编排器 + Naive 轮廓基线（用于消融对比）
│   ├── synthetic.py           # 6 套多专业确定性合成 CAD 基准生成器
│   └── cli.py                 # reconstruct / batch / evaluate / benchmark 命令行工具
├── tests/test_png2svg.py      # 8 项自动化测试（规范拦截、平铺 ZIP、圆弧精度、消融验收）
├── docs/
│   ├── index.html             # 零 CDN 交互式 PNG/SVG 并排、卷帘叠加与 4px 差异热力图检视台
│   ├── showcase_data.json     # 6 套基准实测可视化数据包
│   └── TECHNICAL_REPORT.md    # 复赛级中文技术报告
├── TARGET_VERIFICATION.json   # 天池 532537 实时官方接口抓取存证（含 439 队榜单快照）
├── SUBMISSION_GUIDE.md        # 中文逐步下载、公开样题标定、初赛打包与复赛封包指南
├── VERIFICATION_LOG.txt       # 脱敏自动化实测验收日志
└── LICENSE                    # MIT 开源许可
```

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
