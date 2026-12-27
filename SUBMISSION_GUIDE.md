# 阿里云天池 532537（PNG2SVG）下载、标定与提交操作指南

> **双赛题联动提示**：登录同一阿里云天池账号可同时报名「工程智能图模 CAD+」赛道的两个独立评奖赛题：
> - **赛题一（本仓库）**：[工程图纸矢量重建 PNG2SVG（532537）](https://tianchi.aliyun.com/competition/entrance/532537/introduction) — 奖金池 **50,000 元（税前）**
> - **赛题二（姊妹仓库）**：[基于 CAD 图纸的 BIM 重建 CAD2BIM（532538）](https://tianchi.aliyun.com/competition/entrance/532538/introduction) — 奖金池 **50,000 元（税前）**
> - **初赛截止时间**：`2027-02-15 23:59:59 CST`（每天每题最多提交 3 次，前 10 名晋级复赛）。

---

## 第一步：安装本地依赖（100% 离线 CPU，无需 GPU）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

*(可选)* 若本机已安装开源离线 `tesseract`（支持英文/数字及 `chi_sim` 中文包），系统将自动调用以增强复杂中文房间名与设计说明识别；若未安装，系统自动切换至内置纯 Python 模板回退引擎，无需任何配置。

---

## 第二步：从天池官网下载公开样题与初赛测试集

1. 浏览器登录阿里云天池，进入 [Race 532537 赛题页面](https://tianchi.aliyun.com/competition/entrance/532537/introduction) 点击「报名参加」并创建/加入队伍（1～5 人）。
2. 在「赛题与数据」页面下载两个官方数据包并解压至 `data/` 目录（勿提交至 git）：
   - **公开样题**：`AI4E-2026-sample-png2svg.zip`（约 6 MB，共 10 题 `001`～`010`，含 `reference.svg` 参考答案）
   - **初赛测试集**：`AI4E-2026-preliminary-png2svg.zip`（约 10 MB，共 20 题 `001`～`020`，无参考答案，用于排行榜计分）

解压后目录结构应为：
```text
data/AI4E-2026-sample-png2svg/
├── 001/
│   ├── input/drawing.png
│   ├── instruction.md
│   └── reference.svg
...
└── 010/

data/AI4E-2026-preliminary-png2svg/
├── 001/
│   ├── input/drawing.png
│   └── instruction.md
...
└── 020/
```

---

## 第三步：在 10 道公开样题上运行本地标定与误差检视

1. 对全部 10 道公开样题运行重建：
```bash
python3 -m png2svg.cli batch \
  --input-dir data/AI4E-2026-sample-png2svg \
  --output-dir outputs/sample_pred \
  --output-zip outputs/sample_check.zip
```

2. 使用与天池官方一致的四维 100 分指标（40% 矢量 / 30% 语义 / 20% 渲染 / 10% 文字）进行本地离线评测：
```bash
python3 -m png2svg.cli evaluate \
  --pred-dir outputs/sample_pred \
  --ref-dir data/AI4E-2026-sample-png2svg \
  --report-json outputs/sample_eval.json
```

3. 重点检查 `outputs/sample_eval.json` 中的 `per_class_f1`：
   - 若某类目标在真实样题上的线宽、字体尺寸或图例符号略有差异，可在 `png2svg/preprocess.py`（`solid_half_width_px`）、`png2svg/geometry.py`（`max_gap_px`）及 `png2svg/semantics.py`（尺寸阈值）中做通用参数校准（**切勿对任何单题坐标硬编码**，否则复赛审核将取消资格）。
   - 亦可打开 `docs/index.html` 拖放任意 `drawing.png` 与对应 `001.svg` 直观检查 4px 像素差异热力图与语义着色图层。

---

## 第四步：生成并校验初赛 20 题平铺 `submission.zip`

```bash
python3 -m png2svg.cli batch \
  --input-dir data/AI4E-2026-preliminary-png2svg \
  --output-dir outputs/preliminary_svgs \
  --output-zip outputs/submission.zip
```

执行完成后，命令会自动运行严格合规校验并输出 `flat_root_ok=True | compliant=True`。提交前可再次人工核验压缩包根目录结构：

```bash
unzip -l outputs/submission.zip
```

**必须确保**：
- 压缩包内正好包含 `001.svg` 至 `020.svg` 共 20 个文件；
- 文件直接位于 ZIP 根目录（**严禁**出现 `results/001.svg` 或 `__MACOSX/` 等嵌套目录）；
- 每个 SVG 的 `width`、`height`、`viewBox` 与对应输入 PNG 像素宽高完全一致，且仅包含 `<line>`、单弧 `<path>`、`<circle>`、`<text>` 四种图元。

随后前往天池 Race 532537 页面「提交结果」上传 `outputs/submission.zip`，等待线上自动出分（排行榜前 10 名晋级复赛）。

---

## 第五步：复赛封闭内网代码包交付清单（2027-02-26 前）

若初赛进入前 10 名，请按复赛通知整理提交包：
1. 本仓库完整代码（`png2svg/`、`requirements.txt`、`pyproject.toml`、`README.md`、`docs/TECHNICAL_REPORT.md`）；
2. 预先下载好的 Python 离线 wheel 缓存目录（`pip download -r requirements.txt -d wheels/`），确保封闭无外网环境零报错安装；
3. 确认复赛运行入口命令：
   ```bash
   python3 -m png2svg.cli batch --input-dir <TEST_DIR> --output-zip <OUT_ZIP>
   ```
   无需 GPU、无需公网、全自动端到端无人工干预。
