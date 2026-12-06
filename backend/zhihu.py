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
log = logging.getLogger(__name__)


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
    # The original query is required. Expansion, date windows and popularity are supplemental.
    first = await _call("search", "zhihu", "--query", queries[0], "--count", "10")
    extra = await asyncio.gather(*(
        _optional("search", "zhihu", "--query", q, "--count", "10") for q in queries[1:]
    ))
    for page in [first, *extra]:
        for item in page["Items"]:
            if answer := _candidate(item):
                candidates.setdefault(answer.id, answer)

    # Community search cannot filter by date. Use publication windows on the same host.
    years = sorted({a.year for a in candidates.values()})
    split = years[(len(years) - 1) // 2] if years else datetime.now(TZ).year - 1
    split = min(split, datetime.now(TZ).year - 1)
    boundary = int(datetime(split + 1, 1, 1, tzinfo=TZ).timestamp())
    windows = await asyncio.gather(*(
        _optional("search", "global", "--query", queries[0], "--count", "10",
                  "--filter", f'host=="www.zhihu.com" AND publish_time{op}{boundary}')
        for op in ("<", ">=")
    ))
    older_ids = set()
    for recent, page in enumerate(windows):
        for item in page["Items"]:
            if answer := _candidate(item):
                saved = candidates.setdefault(answer.id, answer)
                if not recent:
                    older_ids.add(answer.id)
                elif saved.year > split and answer.id not in older_ids:
                    saved.published_after_year = split

    answers = list(candidates.values())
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
