# JAMA author-review LaTeX 工程

这是一个供作者协作和校样使用的非官方 LaTeX 排版工程。它不是 JAMA 官方模板，也不能代替 JAMA 要求的 Word 投稿文件。正文、表、图和参考文献来自经确认的 Word 稿；转换脚本固定了该 Word 文件的 SHA-256，以便追溯来源。

## 最短使用流程

1. 复制或解压整个工程到新的工作目录。保留收到的 ZIP 和原始 Word，不在原件上直接操作。
2. 进入 `main.tex` 所在目录。
3. 找到工程附带或电脑已有的 Tectonic，并确认版本：

   ```sh
   tectonic --version
   ```

   本工程实测版本为 `Tectonic 0.17.0`。如果版本不同，先停止，不要擅自升级、降级或安装系统软件。
4. 首次编译：

   ```sh
   tectonic main.tex
   ```

   新电脑首次编译需要联网，从 Tectonic 官方服务按需下载 TeX 支持文件。0.17.0 使用 default bundle v33。下载完成后，依赖会进入本地 cache。
5. 首次成功后，再用 cache-only 模式复核：

   ```sh
   tectonic -C main.tex
   ```

   `-C` 是 `--only-cached`。缺少 cache 时不要把它用于首次编译。两次编译都要完成，第二次用于复核 longtable 分页和交叉引用。
6. 打开 `main.pdf`，逐页检查标题、摘要、表、图、图例、引用、页码和 Supplement。编译成功不等于内容已经核对。

## Mac 和 Windows 的同版引擎

Tectonic 官方 0.17.0 release 同时提供以下预编译文件：

- Apple Silicon Mac：`tectonic-0.17.0-aarch64-apple-darwin.tar.gz`
- Intel Mac：`tectonic-0.17.0-x86_64-apple-darwin.tar.gz`
- 64-bit Windows：`tectonic-0.17.0-x86_64-pc-windows-msvc.zip`

优先使用 Codex 运行环境或电脑已有的 Tectonic。交接 ZIP 不附带 executable。没有 0.17.0 时，从 [Tectonic 0.17.0 官方 release](https://github.com/tectonic-typesetting/tectonic/releases/tag/tectonic%400.17.0) 下载对应文件，放入工作副本内的工具目录，不要求全局安装。macOS 可用 `command -v tectonic` 找现有路径，Windows PowerShell 可用 `Get-Command tectonic` 或 `where.exe tectonic`。无论路径在哪里，都要先运行 `tectonic --version`。

## 工程内容与依赖

主入口是 `main.tex`。需要一起同步的内容包括：

- `jama-manuscript.sty`
- `jama-note.bst`
- `sections/`
- `figures/`
- `references.bib`

排版使用 `fontspec`、`geometry`、`graphicx`、`xcolor`、`booktabs`、`longtable`、`array`、`caption`、`pdflscape`、`setspace`、`fancyhdr`、`microtype` 和 `hyperref`。主字体是 TeX Gyre Termes。Tectonic 会从官方 bundle 按需取得这些支持文件和字体。

普通编译不需要 `tools/`。仓库开发版可包含可选的重生成和验证脚本，但给合作者的精简 ZIP 不包含这些脚本。仓库开发版如需从固定的 Word 来源重新生成可编辑 section、figure、BibTeX 和 manifest，可使用：

```sh
python3 tools/convert_docx_to_latex.py
python3 tools/validate_latex_against_docx.py
tectonic main.tex
```

转换器会用 `source_manifest.json` 中的生成文件哈希检查 `sections/*.tex`、`references.bib` 和 `figures/*.png`。发现手工修改时，默认拒绝覆盖。只有确认这些修改可以被替换后，才显式运行：

```sh
python3 tools/convert_docx_to_latex.py --force
```

只有在 Word 被明确指定为新的权威版本时才重新生成。不要用旧 Word 覆盖已经修改过的 TeX。

## 自动编号、引用与 Word

本工程用 `\label`、`\ref` 和 `\cite` 管理图号、表号、交叉引用和参考文献。PDF 只用于校样。

JAMA 主刊要求 manuscript 以 Word document 提交，并明确写明不要提交 PDF manuscript。需要生成新的 Word 时，应保留原 Word，并从 LaTeX 直接导出 DOCX 后逐项核对。不要先转 PDF 再转 Word。

本工程用本地 Pandoc 3.15 做过离线试导出。直接运行 Pandoc 会丢失自定义 `L{}`、`C{}` longtable。只有在临时副本中移除排版 package 的解析、把自定义列归一为普通列，并用 Tectonic 生成的 `main.bbl` 代替 bibliography 命令后，10 张表、6 张图和 14 条参考文献才都能进入可编辑 DOCX。再读取 Tectonic 生成的 label 映射后，Supplementary Tables S1 至 S4 和 Supplementary Figures S1 至 S2 的静态编号可以保留。这个 DOCX 仍会把编号和引用写成静态文字，不是 Word 的 `SEQ`、`REF` 或 `CITATION` 动态域；复杂表格的列宽和分页也需要人工整理。因此，当前可以生成供核对的静态 Word，但没有可直接投稿的一步式 Word 导出。在 Word 内调整图表顺序后，必须重新核对编号和引用。

## JAMA 主刊核对项

JAMA Original Investigation 当前公开要求包括：

- 正文最多 3000 words，不计 abstract、tables、figures、acknowledgments、references 和 online-only material。
- Structured abstract 最多 350 words。
- Key Points 使用 Question、Findings、Meaning，合计 75-100 words or less。
- 主文 tables 和 figures 合计最多 5。
- 主文件使用 10、11 或 12 pt 字号、双倍行距、右侧不强制对齐，并连续编号页面。
- 引文按首次出现顺序编号，正文、表和图例使用上标阿拉伯数字，格式遵循 AMA style。
- Supplement 作为单一 Word document 提交，连续页码，eTable、eFigure 和 eMethods 按主文引用顺序编号。

当前工程已经核到 5 个主表和 4 个主图，合计 9 个，超过 JAMA 对 Original Investigation 的合计上限 5。这里仅作提醒。未经作者同意，不删除或移动任何表图。投稿前应由作者和 physician author 决定哪些内容保留在主文，哪些移入 Supplement。

## 协作同步规则

- 始终共享整个工程，不只发送 `main.tex` 或 PDF。
- 所有人使用同一版 TeX、字体、图源和 `references.bib`。
- 每次交接写清来源版本、Tectonic 版本、编译是否成功、是否通过 `-C` 复核，以及做过哪些改动。
- PDF 是校样文件，不是新的正文来源。
- 不把未公开稿件上传到在线编译或在线转换服务。
- 不自动投稿，不自动推送仓库，不对外发送文件。

## 官方来源

- [JAMA Instructions for Authors](https://jamanetwork.com/journals/jama/pages/instructions-for-authors)
- [Tectonic 0.17.0 official release](https://github.com/tectonic-typesetting/tectonic/releases/tag/tectonic%400.17.0)
- [Tectonic installation guide](https://tectonic-typesetting.github.io/book/latest/installation/index.html)
- [Pandoc official releases](https://github.com/jgm/pandoc/releases)

截至 2026-12-23，在 JAMA 主刊公开 Instructions for Authors、Overleaf 公共模板索引、CTAN package metadata 和 GitHub repository search 中，未找到可确认为 JAMA 官方发布的 LaTeX 模板。这个结论受公开检索范围限制，不能解释为绝对不存在。
