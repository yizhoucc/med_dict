# JAMA author-review LaTeX 工程

这是供作者协作和校样使用的非官方 LaTeX 工程。它不是 JAMA 官方模板，也不能代替投稿前的 Word 检查。正文、表、图和参考文献来自经确认的 Word 稿；后续编辑以本工程的 TeX 源码为准。

## 给医生的最短入口

医生可以把下面这段话直接交给 Codex：

> 请使用我本人已经配置好的 GitHub 权限，从 `https://github.com/yizhoucc/med_dict.git` 的 `main` 分支读取 `manuscript/jama_latex/Codex_prompt_zh.txt`，并按文件中的完整步骤执行。不要索要或输出 token；不要覆盖未提交工作，也不要自动 push、上传论文、发邮件或投稿。PDF 和 Word 必须在本机由同一 commit 的 `manuscript/jama_latex/` 生成。

完整提示词在 `Codex_prompt_zh.txt`。它适合整段复制给 Codex，医生不需要先理解 Git、TeX 或 Pandoc。

## 从 GitHub 取得同一版本

- 仓库：`https://github.com/yizhoucc/med_dict.git`
- 分支：`main`
- 工程目录：`manuscript/jama_latex/`

使用医生本人已有的 GitHub 授权。不要在对话、命令行参数、日志或文件中粘贴明文 token，也不要替医生授予权限。没有访问权时，先让医生在本机完成 GitHub 登录；仍无法访问时，再使用作者提供的交接 ZIP。

如果电脑上已有仓库，先运行：

```sh
git status --short
git rev-parse HEAD
git rev-parse origin/main
```

核对 `origin` 的 host、owner 和 repo，但不要打印 URL 中可能包含的凭据。本地 `origin/main` 可能过期，不能单凭它声称已经取得远端最新版本。不要 pull、reset、checkout 或覆盖现有目录。

无论电脑上是否已有仓库，都优先在新的临时目录中做全新 sparse clone。这样会直接读取远端 `main` 的最新 SHA，并限定只取论文工程：

```sh
git clone --depth 1 --filter=blob:none --sparse --branch main \
  https://github.com/yizhoucc/med_dict.git med_dict-jama
git -C med_dict-jama sparse-checkout set manuscript/jama_latex
git -C med_dict-jama rev-parse HEAD
cd med_dict-jama/manuscript/jama_latex
```

如果凭据只能通过医生本人已授权的 GitHub connector 使用，可以由 connector 读取远端 `main` 的最新 commit，并按该 commit 导出 `manuscript/jama_latex/`。如果 GitHub 仍不可用，使用作者提供的交接 ZIP。ZIP 不含 Git 历史时，记录 ZIP 文件名、SHA-256 和包内版本标识，不能把它称为远端最新 commit。

记下 `git rev-parse HEAD` 返回的完整 commit SHA。新的 PDF 和 Word 必须来自这个完全相同的 commit 和同一份 TeX 源码。

## 生成 PDF

先找到 Tectonic 并确认版本：

```sh
tectonic --version
```

本工程使用 `Tectonic 0.17.0`。优先使用 Codex 运行环境或电脑已有的同版工具。版本不同或必须改系统设置时，先停止并询问作者。

在 `main.tex` 所在目录运行：

```sh
tectonic main.tex
tectonic -C main.tex
```

第一次编译可能需要联网，从 Tectonic 官方服务下载 default bundle v33。支持文件会进入本地 cache，论文不会被上传。第二条命令只使用 cache，用于复核交叉引用和 longtable 分页。

完成后打开新生成的 `main.pdf`，逐页检查。不要把仓库内旧 PDF 当作本次生成结果。

## 从同一份 TeX 生成 Word

JAMA 主刊最终要求 Word manuscript。这里的 Word 由当前 TeX 直接生成，不经过 PDF，也不读取或修改历史 Word。

先确认 Pandoc 版本：

```sh
pandoc --version
```

导出脚本要求 Pandoc 3.15。随后运行：

使用 Git 快照时：

```sh
python3 tools/export_word.py --help
short_commit=$(git rev-parse --short=8 HEAD)
python3 tools/export_word.py --output "JAMA_manuscript_${short_commit}.docx"
```

Windows PowerShell 使用：

```powershell
py -3 tools/export_word.py --help
$shortCommit = git rev-parse --short=8 HEAD
py -3 tools/export_word.py --output "JAMA_manuscript_$shortCommit.docx"
```

如果 Windows 没有 Python Launcher，把 `py -3` 换成 `python`。脚本只依赖 Python 标准库，并拒绝覆盖现有输出文件。它会：

交接 ZIP 不含 `.git` 时，不要运行 `git rev-parse`。请读取包内 `PACKAGE_VERSION.txt` 的 `Source commit`，取前 8 位替换文件名中的版本。若旧包没有 commit，只能用已经记录的 ZIP SHA-256 前 8 位作版本标识，并在交付报告中说明。

1. 把当前 TeX、BibTeX 和图复制到隔离的临时目录。
2. 用 Tectonic 0.17.0 解析交叉引用和参考文献顺序。
3. 用 Pandoc 3.15 生成可编辑 DOCX。
4. 校验 10 个原生 Word 表、6 张图、14 条编号参考文献、图表编号和全部上标引文位置。

这些数量是当前稿写入导出器和测试的固定预期值。脚本不会自动适配任意未来版本。如果作者在 TeX 中有意增删图、表、参考文献或引文，应先核对改动，再同步更新 `tools/export_word.py` 和 `tools/test_export_word.py` 的预期数量。不要关闭校验来绕过失败。

脚本按以下顺序寻找工具：显式命令参数、`TECTONIC` 或 `PANDOC` 环境变量、工程内 `tools/bin/`、系统 `PATH`。Tectonic 还会检查 Codex bundled runtime。需要显式指定路径时，可以运行：

```sh
short_commit=$(git rev-parse --short=8 HEAD)
python3 tools/export_word.py \
  --tectonic /path/to/tectonic \
  --pandoc /path/to/pandoc \
  --output "JAMA_manuscript_${short_commit}.docx"
```

导出的 Word 编号和引文是静态文字，不是 Word 的 `SEQ`、`REF` 或 `CITATION` 动态域。以后增删内容必须回到同一套 TeX 源码修改，再重新生成 PDF 和 Word。不要只在 Word 中调整编号。

## 同版工具

Tectonic 0.17.0 官方 release 提供以下预编译文件：

- Apple Silicon Mac：`tectonic-0.17.0-aarch64-apple-darwin.tar.gz`
- Intel Mac：`tectonic-0.17.0-x86_64-apple-darwin.tar.gz`
- 64-bit Windows：`tectonic-0.17.0-x86_64-pc-windows-msvc.zip`

Pandoc 使用 3.15。缺少指定版本时，只从 Tectonic 或 Pandoc 的官方 release 下载与当前系统匹配的便携版本，放进临时工作目录或 `tools/bin/`。不要做全局安装，也不要使用在线编译或转换服务。

便携版工具必须加入当前进程的 `PATH`，或通过导出脚本的 `--tectonic` 和 `--pandoc` 参数指定。不要只把 executable 下载到某处，却仍让命令调用到系统中的其他版本。

## 工程内容

主入口是 `main.tex`。必须一起保留：

- `jama-manuscript.sty`
- `jama-note.bst`
- `sections/`
- `figures/`
- `references.bib`
- `tools/export_word.py`

排版使用 TeX Gyre Termes，以及 Tectonic bundle 内的标准 TeX 支持包。当前稿的核对基线是：

- 6 张图：4 张主图，2 张补充图。
- 5 个主表，4 个逻辑补充表。Supplementary Table S2 在源码和 Word 中续排，因此 DOCX 中共有 10 个物理表。
- 14 条参考文献。
- 17 处上标引文，合计 22 个引用链接，覆盖 14 个唯一的被引参考文献编号。

这些数量用于发现丢失内容，不表示导出器可以自动适配任意版本。以后版本确有增删时，以该 commit 的 TeX 为准，同步维护导出器和测试，并在交付报告中说明数量变化。

仓库还保留了从固定 Word 来源生成早期 TeX 的开发脚本：

```sh
python3 tools/convert_docx_to_latex.py
python3 tools/validate_latex_against_docx.py
```

完整 LaTeX 工程存在时，不要重新运行转换器。转换器可能覆盖已经手工维护的 TeX。只有作者明确指定某个 Word 为新的权威源时，才重新转换。

## 自动编号与引用

工程用 `\label`、`\ref`、`\caption` 和 `\cite` 管理图号、表号、交叉引用和参考文献。PDF 中的主文和补充材料编号由 LaTeX 自动生成；参考文献顺序按首次引用生成。不要把可以自动生成的编号写死在 TeX 中。

Word 导出脚本先读取 Tectonic 产生的编号和参考文献映射，再把结果写入 DOCX。Word 适合编辑和投稿前整理，但静态编号不会随 Word 内的手工增删自动更新。

## 每次交付的检查

检查新生成的 PDF 和 Word：

- 标题、作者、Key Points 和 structured abstract 完整。
- 正文、Supplement、图注、表注和参考文献完整。
- 图、表、交叉引用和上标引文没有丢失、重复或错号。
- 没有 TODO、占位符、缺字、遮挡、截断或异常空白页。
- Word 中的图和表可编辑，表格未超出版心。
- 记录 commit SHA、Tectonic 和 Pandoc 的路径与版本、输出文件 SHA-256、页数及所有未解决问题。

所有处理都在本机完成。不要上传未公开稿件，不读取与这个工程无关的临床数据，不自动 push、发邮件或投稿，也不擅自改写医学内容。

最终应新建一个不会随临时目录清理而消失的成果目录，并放入：一份可留存、可编辑的 LaTeX 工程、新编译的 PDF 和新导出的 Word。LaTeX 工程不包含 `.git`、GitHub 凭据、本地 cache 或编译中间文件。交付时同时报告来源 commit 或 ZIP 标识，以及 PDF 和 Word 的 SHA-256。

## JAMA 投稿前提醒

JAMA Original Investigation 的公开要求会更新。投稿前应再次查阅官方 Instructions for Authors。当前工程含 5 个主表和 4 张主图，主文图表总数为 9，超过目前公开指南中 Original Investigation 的合计上限 5。这里仅作提醒。未经作者同意，不删除或移动任何表图。

截至 2026-12-23，在 JAMA 主刊公开 Instructions for Authors、Overleaf 公共模板索引、CTAN metadata 和 GitHub repository search 中，未找到可确认为 JAMA 官方发布的 LaTeX 模板。因此，本工程明确标为非官方作者审阅版。

## 官方来源

- [JAMA Instructions for Authors](https://jamanetwork.com/journals/jama/pages/instructions-for-authors)
- [Tectonic 0.17.0 official release](https://github.com/tectonic-typesetting/tectonic/releases/tag/tectonic%400.17.0)
- [Tectonic installation guide](https://tectonic-typesetting.github.io/book/latest/installation/index.html)
- [Pandoc official releases](https://github.com/jgm/pandoc/releases)
