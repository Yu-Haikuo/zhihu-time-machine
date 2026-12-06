# 知识时光机

输入一个能用「是／否」回答的问题，试用版会去知乎找两条不同时期的回答，读一读当年的判断依据和后来出现的新证据。Demo 保留静态的黎曼猜想样板，可以直接打开 [HTML](frontend/knowledge-time-machine.html)。试用需要通过后端访问。

## 本机启动

在仓库根目录操作。准备 Python 3.12 虚拟环境和官方知乎 CLI，在 `.env` 填入 [OpenAI API key](https://platform.openai.com/api-keys) 和[知乎 Access Secret](https://developer.zhihu.com/profile)，对应 `OPENAI_API_KEY` 和 `ZHIHU_ACCESS_SECRET`。模型默认使用 `gpt-4.1-mini`，可以通过 `OPENAI_MODEL` 更改。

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
2. 历史检索通过 CLI 调用[知乎站内搜索](https://developer.zhihu.com/docs?key=zhihu_search)，用 `SortBy` 限定 `EditTime`。以普通搜索中最新的候选为参照。例如最新回答是 2026 年，会分别查 2016 年及以前、2017 至 2019 年。如果两次都没有新增候选，再查 2020 至 2025 年。每次最多取十项，按回答 ID 去重。候选只保留带时间、文字和原答链接的回答，不保证覆盖所有年份。
3. 模型先核对两条回答能否在同一范围内比较，再从每条回答中选择能说明「当年为什么这样判断」或「后来多知道了什么」的段落。模型返回段落编号，后端直接取出对应文字作为总结依据。质量相近时优先选更早的回答，再参考互动量和当前热点。讨论规模最多补查两个原问题，分页总数只作参考。
4. 卡片先回答用户的问题，再交代支持这个判断的具体变化。结论只覆盖两条原答能说明的范围。例如，新车销量可以说明购车选择的变化，要判断路上的燃油车是否都会被替代还需要其他证据。年份按来源标注，跨年编辑的文字按更新年展示。后期回答的创建年若不足以证明先后顺序，还需有原文记载的较晚事件。同年变化暂不出卡。

试用成功后可以从首页推荐、热榜页面、问题详情和搜索结果打开同一张卡。首页其余推荐和热榜背景沿用 Demo 的示例，榜单不代表实时排名。切到 Demo 可以继续看黎曼猜想的静态样板。

`POST /api/trial` 接收 `{"question":"电动车适合跑长途吗？"}`，返回 `status`、`message`、`card`。只有 `ok` 携带卡片。其余业务状态为 `unsupported`（题型不支持）、`insufficient_evidence`（无可靠的时间对照）、`low_value`（有变化但论据不足）。模型或主检索失败返回 HTTP 502。历史检索失败且已有候选年份不足时，也会报告检索失败。每次完整出卡调用模型三次。历史检索最多追加三次站内搜索，同一问题的搜索请求间隔一秒。使用 [接口文档](http://127.0.0.1:8000/docs) 可直接检查响应。终端日志会记录站内搜索的关键词、结果数量、候选年份和未生成卡片的原因。

## 验证

```sh
# 新环境先安装测试依赖
.venv/bin/python -m pip install pytest httpx
.venv/bin/python -m pytest -q backend
```

离线测试无需密钥。真实联调先输入「AI 怎么证明黎曼猜想？」检查题型提示，再试「新能源车会取代燃油车吗？」。检查候选年份、卡片首句是否直接回应“取代”，以及销量和保有量是否区分清楚。是否出卡取决于当次检索。出卡后点开两条原答，核对年份标签、作者和对照理由。校准时重点看两类材料，讨论很热但只有相反立场的应跳过，讨论量小但能讲清变化原因的应保留。

调试选材时，可在启动命令末尾加 `--log-level debug`。通过筛选后，终端会列出两条回答的 ID，以及模型提炼的早期理由和后期新增信息。默认日志不记录这两段内容。
