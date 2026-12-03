# XMAX资料中心

XMAX资料中心提供九种语言的公司文档、影片、文章、海报和教程，支持站内搜索、在线预览和下载。[访问资料中心](https://www.xbelievers.com/)

## 站点入口

- 首页的「情报中心」会在新的浏览器标签页或窗口打开。原资料页保留阅读位置、搜索条件和页码。[情报中心](https://www.xbelievers.com/intel/)
- 「官方渠道与社区」收录公司与产品、社交账号和投资者社区。[渠道目录](https://www.xbelievers.com/#channels)

## 更新资料

在现有公开 Notion 资料包中维护内容。GitHub Actions 计划于每小时第 17 分钟检查各语言资料包，有变化时提交到主分支，由 Vercel 自动部署。需要立即同步时，可在工作流页面选择 **Run workflow**。[同步任务](https://github.com/evanpanan/XBelievers/actions/workflows/sync-notion.yml) · [同步说明](scripts/NOTION-SYNC.md)

## 更新网站

首页模板和渠道链接位于 `public/index.html`，界面译文位于 `public/locales/ui.js`。各语言的页面标题和分享简介维护在 `scripts/library-metadata.json`。本地运行以下命令可生成与 Vercel 部署时相同的九语首页。

```sh
node scripts/build-library-pages.mjs
```
