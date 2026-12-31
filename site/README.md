# 笔记站维护

在仓库根目录运行 `make serve`，访问 http://127.0.0.1:1313/ 。`make build` 生成 `public/`，遇到警告、错误或文章缺失时失败。

新环境需要 Git、Make 和 Hugo 0.173.1。Hugo 0.170 起已合并 Extended，OINK 不需要 Sass、Node.js 或 Go。首次运行会克隆 OINK v1.9.2 并核对提交。也可以用 `make serve HUGO=/path/to/hugo` 指定程序。

## 写笔记

在 `deep-learning/` 新增 `13-标题.md`，首行写 `# 标题`，编号不重复。正文用普通 Markdown，配图引用 `article-assets/文件名.png`，行内和块级公式分别用 `$…$` 和 `$$…$$`。网站目录、搜索、Markdown 和 `llms.txt` 自动更新。请同步维护 `deep-learning/README.md` 的选读问题和篇数；首页推荐路线在 `site/data/home/zh.yaml`。其他专题需要另行挂载，避免把无关目录一并发布。

## GitHub Pages

首次发布前将仓库 Settings → Pages → Source 设为 GitHub Actions。把建站文件和笔记推送到 `main` 后，工作流会构建并仅上传 `public/`。也可从 Actions 手动运行。工作流使用 GitHub 提供的站点地址，本地生产构建默认使用 `hugo.yaml` 的 `baseURL`。
