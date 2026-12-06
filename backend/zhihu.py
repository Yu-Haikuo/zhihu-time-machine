"""Read-only answer retrieval through the official zhihu-cli."""

import asyncio
import html
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .models import Candidate

LOCAL_CLI = Path(__file__).resolve().parents[1] / ".tools/zhihu-cli/current/zhihu-cli"
TZ = timezone(timedelta(hours=8))
ANSWER = re.compile(r"(?:/question/(\d+))?/answer/(\d+)/?")
log = logging.getLogger("uvicorn.error")


class ZhihuError(RuntimeError):
    pass


async def _call(*args: str) -> dict:
    cli = os.getenv("ZHIHU_CLI_PATH") or (str(LOCAL_CLI) if LOCAL_CLI.is_file() else "zhihu-cli")
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    try:
        proc = await asyncio.create_subprocess_exec(
            cli, *args, "--timeout", "12s", env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError as exc:
        raise ZhihuError("知乎 CLI 未就绪，请检查后端安装。") from exc
    output, _ = await proc.communicate()
    if proc.returncode == 3:
        raise ZhihuError("知乎检索未授权，请检查后端的知乎 Access Secret。")
    if proc.returncode == 4:
        raise ZhihuError("知乎检索达到调用限制，请稍后重试。")
    if proc.returncode:
        raise ZhihuError("知乎检索暂时不可用，请稍后重试。")
    try:
        result = json.loads(output)
        if result["Code"] != 0 or not isinstance(result["Data"]["Items"], list):
            raise ValueError
        return result["Data"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ZhihuError("知乎未返回有效的检索结果。") from exc


async def _optional(*args: str) -> dict:
    try:
        return await _call(*args)
    except ZhihuError as exc:
        log.warning("%s %s", args[0], exc)
        return {"Items": []}


async def _search_zhihu(query: str, index: int, required: bool) -> dict:
    try:
        log.info("知乎站内搜索 %d 关键词：%s", index, query)
        result = await _call("search", "zhihu", "--query", query, "--count", "10")
        count = sum(_candidate(item) is not None for item in result["Items"])
        log.info("知乎站内搜索 %d 成功，返回 %d 条结果，其中 %d 条可作为回答候选", index, len(result["Items"]), count)
        return result
    except ZhihuError as exc:
        log.warning("知乎站内搜索 %d 失败：%s", index, exc)
        if required:
            raise
        return None


def _plain(value: str) -> str:
    return html.unescape(re.sub(r"</?em>", "", value)).strip()


def _candidate(item: dict) -> Candidate | None:
    url = item.get("Url", "")
    parts = urlsplit(url)
    match = ANSWER.fullmatch(parts.path)
    if parts.scheme != "https" or parts.netloc not in ("www.zhihu.com", "zhihu.com") or not match:
        return None
    timestamp = item.get("EditTime")
    excerpt = _plain(item.get("ContentText") or "")
    if not excerpt or not timestamp or not 0 < timestamp <= datetime.now(TZ).timestamp():
        return None
    return Candidate(
        id=match[2], url=url, title=_plain(item["Title"]), author=item.get("AuthorName") or "",
        text=excerpt, year=datetime.fromtimestamp(timestamp, TZ).year, time_label="发布或更新",
        votes=item.get("VoteUpCount"), comments=item.get("CommentCount"),
    )


def _qid(answer: Candidate) -> str | None:
    return ANSWER.fullmatch(urlsplit(answer.url).path)[1]


async def search(queries: list[str]) -> tuple[list[Candidate], list[str]]:
    queries = list(dict.fromkeys(queries))[:3]
    candidates: dict[str, Candidate] = {}
    # The original query is required. Expansion and popularity are supplemental.
    for index, query in enumerate(queries, start=1):
        if index > 1:
            await asyncio.sleep(1)
        page = await _search_zhihu(query, index, required=index == 1)
        if page is None:
            continue
        for item in page["Items"]:
            if answer := _candidate(item):
                candidates.setdefault(answer.id, answer)

    # 年份只是关键词，候选日期仍以搜索结果本身的时间字段为准。
    latest = max((answer.year for answer in candidates.values()), default=datetime.now(TZ).year)
    historical_query = queries[1] if len(queries) > 1 else queries[0]
    for year in range(2012, datetime.now(TZ).year):
        log.info("尝试历史搜索关键词年份：%d", year)
        await asyncio.sleep(1)
        page = await _search_zhihu(f"{historical_query} {year}年", year, required=False)
        if page is None:
            if len({answer.year for answer in candidates.values()}) < 2:
                raise ZhihuError("历史回答检索暂时不可用或达到调用限制，请稍后重试。")
            break
        found_older = False
        for item in page["Items"]:
            if answer := _candidate(item):
                candidates.setdefault(answer.id, answer)
                found_older |= answer.year < latest
        if found_older:
            log.info("历史搜索找到比 %d 年更早发布或更新的回答", latest)
            break

    answers = list(candidates.values())
    log.info("知乎回答候选去重后共 %d 条，发布或更新年份：%s", len(answers), sorted({a.year for a in answers}))
    if len({a.year for a in answers}) < 2:
        return answers, []
    # Short /answer/<id> links have no question ID. Their discussion size stays unknown.
    ids = list(dict.fromkeys(q for a in answers if (q := _qid(a))))[:2]
    hot, *pages = await asyncio.gather(
        _optional("hot", "--limit", "30"),
        *(_optional("question", "answers", "--question-url", f"https://www.zhihu.com/question/{q}",
                    "--limit", "1") for q in ids),
    )
    sizes = {q: p.get("Paging", {}).get("Totals") for q, p in zip(ids, pages)}
    for answer in answers:
        answer.discussion_size = sizes.get(_qid(answer))
    return answers, [_plain(row["Title"]) for row in hot["Items"]]
