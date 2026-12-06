"""Read-only answer retrieval through the official zhihu-cli."""

import asyncio
import html
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from .models import Candidate

LOCAL_CLI = Path(__file__).resolve().parents[1] / ".tools/zhihu-cli/current/zhihu-cli"
SEARCH_URL = "https://developer.zhihu.com/api/v1/content/zhihu_search"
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
        if args[:2] == ("http", "request"):
            result = result["body"]
        if result["Code"] == 20001:
            raise ZhihuError("知乎检索未授权，请检查后端的知乎 Access Secret。")
        if result["Code"] == 30001:
            raise ZhihuError("知乎检索达到调用限制，请稍后重试。")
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


async def _search_zhihu(
    query: str, *, required: bool = False, years: tuple[int | None, int] | None = None,
) -> dict | None:
    try:
        log.info("知乎站内搜索：%s（年份范围：%s）", query, years or "不限")
        if years is None:
            result = await _call("search", "zhihu", "--query", query, "--count", "10")
        else:
            since, through = years
            start = int(datetime(since, 1, 1, tzinfo=TZ).timestamp()) if since is not None else ""
            end = int(datetime(through + 1, 1, 1, tzinfo=TZ).timestamp()) - 1
            params = urlencode({"Query": query, "Count": 10, "SortBy": f"EditTime:asc:({start},{end})"})
            result = await _call("http", "request", "--url", f"{SEARCH_URL}?{params}")
        count = sum(_candidate(item) is not None for item in result["Items"])
        log.info("返回 %d 条结果，其中 %d 条可作为回答候选", len(result["Items"]), count)
        return result
    except ZhihuError as exc:
        log.warning("知乎站内搜索失败：%s", exc)
        if required:
            raise
        return None


def _plain(value: str) -> str:
    return html.unescape(re.sub(r"</?em>", "", value)).strip()


def _year(timestamp: int | None) -> int | None:
    if isinstance(timestamp, int) and 0 < timestamp <= datetime.now(TZ).timestamp():
        return datetime.fromtimestamp(timestamp, TZ).year
    return None


def _candidate(item: dict) -> Candidate | None:
    url = item.get("Url", "")
    parts = urlsplit(url)
    match = ANSWER.fullmatch(parts.path)
    if parts.scheme != "https" or parts.netloc not in ("www.zhihu.com", "zhihu.com") or not match:
        return None
    edited = item.get("EditTime")
    created = item.get("CreateTime")
    year = _year(edited)
    created_year = _year(created)
    if year is not None and created_year is not None and created > edited:
        created_year = None
    excerpt = _plain(item.get("ContentText") or "")
    if not excerpt or (year is None and created_year is None):
        return None
    if year is None or created_year == year:
        year = created_year
        time_label = "创建"
    elif created_year is not None and created_year < year:
        time_label = "更新"
    else:
        created_year = None
        time_label = "发布或更新"
    return Candidate(
        id=match[2], url=url, title=_plain(item["Title"]), author=item.get("AuthorName") or "",
        text=excerpt, year=year, time_label=time_label, created_year=created_year,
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
        page = await _search_zhihu(query, required=index == 1)
        if page is None:
            continue
        for item in page["Items"]:
            if answer := _candidate(item):
                candidates.setdefault(answer.id, answer)

    # Search older versions within actual date bounds. Expand the date window if needed.
    latest = max((answer.year for answer in candidates.values()), default=datetime.now(TZ).year)
    historical_query = queries[1] if len(queries) > 1 else queries[0]
    historical_searches = [
        (queries[0], (None, latest - 10)),
        (historical_query, (latest - 9, latest - 7)),
        (historical_query, (latest - 6, latest - 1)),
    ]
    found_older = False
    for index, (query, window) in enumerate(historical_searches):
        if index == 2 and found_older:
            break
        await asyncio.sleep(1)
        page = await _search_zhihu(query, years=window)
        if page is None:
            if len({answer.year for answer in candidates.values()}) < 2:
                raise ZhihuError("历史回答检索暂时不可用或达到调用限制，请稍后重试。")
            break
        since, through = window
        for item in page["Items"]:
            if (answer := _candidate(item)) and (since or 0) <= answer.year <= through and answer.id not in candidates:
                candidates[answer.id] = answer
                found_older = True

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
