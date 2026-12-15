# notein2pdf

Convert **Notein (一笔记)** `.in` notebooks and full backup `.zip` archives into clean, lossless **vector PDFs** — no Notein app required.

将 **Notein（一笔记）** 的单个 `.in` 笔记文件或全量备份 `.zip` 压缩包，批量无损转换为**纯矢量 PDF**（无需安装或打开 Notein 客户端）。

---

## Features / 核心特性

- **Full Backup Batch Conversion / 全量备份一键批量导出**：直接解析 Notein 备份 `.zip` 中的 `folder.tree`，**完整还原原始文件夹目录树**，自动去重（同一笔记多份快照仅保留最新修改版本），多进程并行导出。
- **Canvas & Aspect-Ratio Fidelity / 精准保留 Notein 画幅**：
  - 完整保留 `paper_spec`、横竖屏方向（`HORIZONTAL` / `VERTICAL`）及 Notein 扩展留白（`paper_padding`）。
  - 对 **无界画布（Unbounded Canvas）** 及超出纸张边缘的笔迹自动计算外接边界，**零裁切、零信息丢失**。
- **Pressure-Sensitive Vector Strokes / 逐点压感变宽矢量笔迹**：
  - 同时兼容旧版 JSON 笔迹（`record_json`）与新版二进制 Protobuf 笔迹（`ink_stroke_blob`，自动解算仿射变换矩阵与 Kotlin Compose 64-bit ARGB 颜色）。
  - 按逐点压感渲染平滑矢量带（Ribbon），避免轻触抬笔处糊成粗线。
- **Rich Elements / 完整元素支持**：原始 PDF 底稿（矢量嵌入，支持 `.ppt`/`.pdf` 内嵌 PDF）、半透明荧光笔、PDF 高亮批注（`QuoteEntity`）、插图（`ImageEntity`）、几何图形（`ShapeEntity`）、文本框（`TextBoxEntity`）及 SQLite WAL 增量数据。

---

## Installation / 安装

```bash
git clone https://github.com/Trash-Binbin/notein2pdf.git
cd notein2pdf
pip install -e .
```

Or install dependencies directly / 或直接安装依赖：

```bash
pip install -r requirements.txt
```

---

## Usage / 使用方法

### 1. Convert a single `.in` file / 转换单个 `.in` 文件

```bash
notein2pdf examples/sample.in -o sample.pdf
```

### 2. Batch-convert a full Notein backup `.zip` / 全量转换 Notein 备份 `.zip`

```bash
notein2pdf backup_xxx.zip -o ./exported_pdfs --workers 6
```

### Options / 可选参数

| Option | Default | Description |
| :--- | :--- | :--- |
| `-o, --output` | *(required)* | Output PDF path (for `.in`) or directory (for `.zip`) / 输出 PDF 文件或目录 |
| `-w, --workers` | `4-6` | Parallel CPU workers for batch `.zip` conversion / 并发进程数 |
| `--gamma` | `1.35` | Stylus pressure curve gamma (higher = thinner light strokes) / 压感曲线指数 |
| `--skip-trash` | `False` | Skip notes in the Notein trash bin / 跳过回收站笔记 |

---

## Example / 示例测试

A zero-privacy synthetic test note is included at `examples/sample.in` (Page 1: A4 vertical with pressure-sensitive stroke, translucent highlighter, and textbox; Page 2: unbounded canvas with negative-coordinate strokes).

仓库自带一个零隐私合成测试文件 `examples/sample.in`（包含 A4 压感笔迹、半透明荧光笔、文本框及无界画布页面），可直接运行测试：

```bash
python -m notein2pdf.cli examples/sample.in -o sample_out.pdf
```

---

## License

[MIT](LICENSE)
