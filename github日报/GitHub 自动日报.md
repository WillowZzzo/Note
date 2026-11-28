
## 功能

每天自动抓取仓库当日 commit，调用火山方舟大模型生成总结，输出 Markdown 文件，自动提交回仓库；也支持手动触发测试。

> 触发：定时 UTC 21:00 = 北京时间次日 05:00；Actions 页面可手动 Run workflow

## 一、前置准备（一次性）

1. 准备火山方舟 API：拿到接入点 Endpoint、API Key、模型 EP ID
2. 仓库新建两个 Action Secrets（仓库 → Settings → Secrets and variables → Actions）
    
    - `GH_TOKEN`：个人访问令牌（PAT，权限选 `repo`），用于自动 push
    - `HUOSHAN_API_KEY`：火山方舟密钥
    
3. 确认模型接入点可用、有额度

## 二、文件部署

在仓库新建路径：`.github/workflows/daily-summary.yml`，放入我们调好的脚本

- 脚本核心流程：
    
    1. Checkout 拉取代码
    2. 统计当日 commit，提取提交信息
    3. 调用火山大模型生成中文日报
    4. 写入 `daily-report/YYYY-MM-DD.md`
    5. Git 配置身份、自动提交推送（可自定义 name /email）