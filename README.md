# 知识时光机

输入一个能用「是／否」回答的问题，试用版会去知乎找两条不同时期的回答，读一读当年的判断依据和后来出现的新证据。Demo 保留静态的黎曼猜想样板，可以直接打开 [HTML](frontend/knowledge-time-machine.html)。试用需要通过后端访问。

## 本机启动

在仓库根目录操作。这台机器已准备好 Python 3.12 虚拟环境、官方知乎 CLI 和空的 `.env`。在 `.env` 填入 [OpenAI API key](https://platform.openai.com/api-keys) 和[知乎 Access Secret](https://developer.zhihu.com/profile)，对应 `OPENAI_API_KEY` 和 `ZHIHU_ACCESS_SECRET`。模型默认使用 `gpt-4.1-mini`，可以通过 `OPENAI_MODEL` 更改。

```sh
.venv/bin/python -m uvicorn backend.main:app --env-file .env
```

打开 [本地页面](http://127.0.0.1:8000)，切到「试用」。修改配置后重启服务。密钥只放在后端，`.env` 已被 Git 忽略。用户提交的问题会发送给 OpenAI，通过题型判断后还会交给知乎检索。候选回答摘要会发给 OpenAI 做筛选。应用没有数据库，收藏保存在当前浏览器，分享内容包含摘要与原答链接。

### 在另一台机器安装

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
(umask 077; set -C; cat .env.example > .env)
```

需要官方 `zhihu-cli` 0.7.0 或兼容版本。如果仓库旁边有知乎提供的 `zhihu-cli` 工具包，可用其脚本安装到项目目录。

```sh
ZHIHU_CLI_HOME="$PWD/.tools/zhihu-cli" sh ../zhihu-cli/scripts/setup.sh
```

已有安装也可以设置 `ZHIHU_CLI_PATH` 指向可执行文件。默认先找项目的 `.tools/zhihu-cli/current/zhihu-cli`，再找 PATH。填好密钥后按上方命令启动。

## 一次查询如何出卡

1. 模型判断输入是否为明确的是非题。通过后，用原问和最多两个关键词组合检索知乎。
2. 后端只使用知乎站内搜索，保留带年份、摘要和知乎原答链接的候选，按回答 ID 去重。同一次查询中的站内搜索依次执行，相邻两次间隔一秒。补充搜索从 2012 年开始把年份加入关键词，逐年尝试到去年，找到比普通搜索候选更早发布或更新的回答后停止。年份仅是搜索词，接口不按年份过滤，普通搜索也不保证只返回最新回答。模型核对早晚回答是否针对同一命题，有没有实质变化。
3. 模型需要找出两段具体原文，分别说明「当年为什么这样判断」和「后来多知道了什么」。后端校验两段文字确实来自对应检索摘要。只有质量相当时才参考赞同、评论、讨论规模和当前热点。讨论规模最多补查两个能确定问题 ID 的来源，分页总数只作参考。缺失热度不扣分，无历史热榜数据。
4. 只对选中的两段材料写摘要。时间线按年对照，`EditTime` 标为「发布或更新」。由于目前没有可靠的发表时间，晚期回答须在原文中明确回顾较晚发生的事件，并标为「文中事件」。同年变化暂不出卡。两条原答均可点击，内容仅反映选中的答主观点。

`POST /api/trial` 接收 `{"question":"电动车适合跑长途吗？"}`，返回 `status`、`message`、`card`。只有 `ok` 携带卡片。其余业务状态为 `unsupported`（题型不支持）、`insufficient_evidence`（无可靠的时间对照）、`low_value`（有变化但论据不足）。模型或主检索失败返回 HTTP 502。历史检索失败且已有候选年份不足时，也会报告检索失败。每次完整出卡调用模型三次。历史检索最多逐年尝试至去年，可能增加等待时间和知乎接口用量。使用 [接口文档](http://127.0.0.1:8000/docs) 可直接检查响应。终端日志会记录站内搜索的关键词、结果数量、候选年份和未生成卡片的原因。

## 验证

```sh
# 新环境先安装测试依赖
.venv/bin/python -m pip install pytest httpx
.venv/bin/python -m pytest -q backend
```

离线测试无需密钥。真实联调先输入「AI 怎么证明黎曼猜想？」检查题型提示，再试「电动车适合跑长途吗？」或「AI 能辅助数学家证明定理吗？」。是否出卡取决于当次检索。出卡后点开两条原答，核对年份标签、作者和对照理由。校准时重点看两类材料，讨论很热但只有相反立场的应跳过，讨论量小但能讲清变化原因的应保留。

调试选材时，可在启动命令末尾加 `--log-level debug`。通过筛选后，终端会列出两条回答的 ID，以及模型提炼的早期理由和后期新增信息。默认日志不记录这两段内容。
