name: Daily Commit Summary

on:
  schedule:
    - cron: "0 21 * * *" # UTC 21:00 = 北京时间次日 05:00
  workflow_dispatch:

permissions:
  contents: write

jobs:
  summary:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repo
        uses: actions/checkout@v4
        with:
          fetch-depth: 0
          token: ${{ secrets.GH_TOKEN }}

      - name: Collect commits
        id: get_commits
        shell: bash
        run: |
          # 统计区间：北京时间 昨日 05:00 ~ 今日 05:00
          SINCE=$(TZ=Asia/Shanghai date -d "yesterday 05:00" +%Y-%m-%dT%H:%M:%S%z)
          UNTIL=$(TZ=Asia/Shanghai date -d "today 05:00" +%Y-%m-%dT%H:%M:%S%z)
          # 文件名称使用【昨天】日期，符合你的习惯
          REPORT_DATE=$(TZ=Asia/Shanghai date -d "yesterday" +%Y-%m-%d)

          COMMITS=$(git log --since="$SINCE" --until="$UNTIL" --pretty="- %s (%h)" || true)
          if [ -z "$COMMITS" ]; then
            COMMITS="该时段无提交"
          fi

          {
            echo "commits<<COMMITS_EOF"
            echo "$COMMITS"
            echo "COMMITS_EOF"
            echo "date=$REPORT_DATE"
          } >> "$GITHUB_OUTPUT"

      - name: Call VolcArk DeepSeek
        id: ai_summary
        shell: bash
        env:
          HUOSHAN_API_KEY: ${{ secrets.HUOSHAN_API_KEY }}
          COMMITS: ${{ steps.get_commits.outputs.commits }}
        run: |
          PROMPT="你是GitHub日记助手，下面是过去24小时（昨日5点至今日5点）git commit提交记录，整理简洁的学习和工作小结。提炼核心内容，不逐条罗列commit，控制在200字以内。commit列表：${COMMITS}"

          PAYLOAD=$(jq -n \
            --arg model "ep-20261115170032-mgp4n" \
            --arg content "$PROMPT" \
            '{model: $model, messages: [{role: "user", content: $content}]}')

          RESP=$(curl -sS -X POST "https://ark.cn-beijing.volces.com/api/v3/chat/completions" \
            -H "Authorization: Bearer ${HUOSHAN_API_KEY}" \
            -H "Content-Type: application/json" \
            -d "$PAYLOAD")

          RESULT=$(echo "$RESP" | jq -r '.choices[0].message.content // empty')
          if [ -z "$RESULT" ]; then
            echo "API 返回异常: $RESP" >&2
            exit 1
          fi

          {
            echo "summary<<SUMMARY_EOF"
            echo "$RESULT"
            echo "SUMMARY_EOF"
          } >> "$GITHUB_OUTPUT"

      - name: Write markdown report
        shell: bash
        env:
          TODAY: ${{ steps.get_commits.outputs.date }}
          SUMMARY: ${{ steps.ai_summary.outputs.summary }}
          COMMITS: ${{ steps.get_commits.outputs.commits }}
        run: |
          mkdir -p daily-report
          
          {
            echo "# 学习日志 ${TODAY}"
            echo
            echo "⏱ 统计区间：昨日 05:00 ~ 今日 05:00（北京时间）"
            echo
            echo "## ✨ AI总结"
            echo "${SUMMARY}"
            echo
            echo "## 📋 原始提交清单"
            echo "${COMMITS}"
          } > "daily-report/${TODAY}.md"

      - name: Commit & push report
        shell: bash
        env:
          TODAY: ${{ steps.get_commits.outputs.date }}
        run: |
          git config --global user.name "Summary Bot"
          git config --global user.email "bot@example.com"
          
          git add "daily-report/${TODAY}.md"
          
          if git diff --cached --quiet; then
            echo "No changes to commit"
            exit 0
          fi
          
          git commit -m "[auto] 生成学习日志 ${TODAY}"
          git push