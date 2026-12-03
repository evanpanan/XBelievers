# 同步 XMAX 公开资料库

GitHub Actions 每小时的第 17 分钟检查一次中文 Notion 资料包。GitHub 也会在 main 上的同步程序或工作流发生变更时运行检查。需要立即检查时，在 Actions 页面选择 **Sync published Notion library → Run workflow → main**。计划任务由 GitHub 排队，实际开始时间可能略晚。

任务使用 Notion 网页自身的公开读取接口。访问范围与匿名访客一致。接口结构发生变化、页面转为私有或下载失败时，工作流会报错，已部署版本继续提供服务。

资料有变化时，Actions 把新增、替换、更名和删除同步到 public/，更新目录、文章索引、文档及缩略图，再把生成的差异作为单次提交推送到 main。Vercel 从现有 Git 集成部署 main。任务使用 GitHub 自动签发的 GITHUB_TOKEN。仓库需允许工作流写入 contents 并能向 main 提交。

海报原图和超过 24 MiB 的文档由公开 Notion 附件地址提供，仓库保存缩略图。较小文档保存在 public/docs 中。首页的中文配音影片与封面保存在 public/assets 中。资料目录保留该片的本地播放入口。

## 本地验证

运行环境为 Python 3.12、curl、Poppler（pdftoppm）以及 scripts/notion-requirements.txt 中的 Python 包。

```sh
python -m pip install -r scripts/notion-requirements.txt
python scripts/sync_notion.py --site-dir public --dry-run
```

去掉 --dry-run 可在本地更新 public/。当前 catalog.js 与文档目录共同构成上次成功的基线。运行结束后可通过 git diff 检查具体变化。没有检出内容差异时，定时任务不产生新提交。

八种外语版本分别读取中文资料包列出的 Notion 页面。独立目录保存在 public/locales/catalogs，文章 CSV 位于 public/locales/indexes，PDF 封面与表格网页位于 public/locales/media。影片、海报、文档和文章保留对应页面的语言与原文来源。公开附件使用 Notion 按请求签名的预览和下载入口。

要单独检查八种外语版本，可以运行以下命令。

```sh
python scripts/notion_locales.py --site-dir public --dry-run
```

每次运行会验证八个语言页面均可访问、内容树完整，并逐一核对文件、图片、视频与文章源链接。仅为新增、替换或缺失的文档预览重新下载原件。任一版本同步失败时，工作流会停止在发布提交之前。
