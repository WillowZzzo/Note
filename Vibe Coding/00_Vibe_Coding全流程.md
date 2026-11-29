# Vibe Coding 全流程

## 1. 整体流程

```mermaid
flowchart TD
 A[产品需求与原型迭代] --> B[技术方案与架构设计]
 B --> C[工程初始化与上下文管理]
 C --> D[任务拆分与开发规划]
 D --> E[增量开发与 AI 协作]
 E --> F[测试、调试与代码重构]
 F --> G[部署与产品交付]
 G --> H[维护与持续迭代]
 H -. 反馈 .-> A
```

当前学习阶段：[[01_产品需求与原型迭代]]。

Idea → PRD → Prototype → 需求迭代。明确产品需求，通过可交互原型验证产品设计。

上述流程并非严格的线性流程，各阶段之间可以反复迭代，也可以根据项目复杂度适当合并。

## 2. 贯穿全流程的 AI 协作能力

| 能力 | 核心关注点 |
| --- | --- |
| Prompt Engineering | 如何向 AI 表达任务 |
| Context Engineering | 如何向 AI 提供有效上下文 |
| Task Decomposition | 如何拆分复杂任务 |
| Version Control | 如何管理版本与代码变更 |
| Human-in-the-loop | 如何进行人工决策与验收 |
| Documentation | 如何维护项目知识与文档 |

后续结合实际开发过程逐步补充各阶段的方法、工具与 Prompt 模板。
