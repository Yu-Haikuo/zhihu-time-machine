import asyncio
from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from . import zhihu


@pytest.fixture(autouse=True)
def skip_search_delays(monkeypatch):
    monkeypatch.setattr(zhihu.asyncio, "sleep", AsyncMock())


def test_search_uses_only_zhihu_results_and_deduplicates(monkeypatch, caplog):
    def row(path, year):
        return {
            "Title": "电动车适合跑长途吗？",
            "ContentText": "<em>充电站</em>间距影响路线。",
            "Url": "https://www.zhihu.com" + path + "?utm_source=test",
            "EditTime": int(datetime(year, 6, 1, tzinfo=zhihu.TZ).timestamp()),
            "VoteUpCount": 5,
        }

    old = row("/question/42/answer/1", 2018)
    new = row("/answer/2", 2024)
    calls = []

    async def call(*args):
        calls.append(args)
        if args[:2] == ("search", "zhihu"):
            return {"Items": [old, new, row("/question/42", 2020)]}
        if args[0] == "hot":
            raise zhihu.ZhihuError("热榜暂不可用")
        return {"Items": [], "Paging": {"Totals": 7}}

    monkeypatch.setattr(zhihu, "_call", call)
    with caplog.at_level("INFO", logger="uvicorn.error"):
        (early, late), topics = asyncio.run(zhihu.search(["电动车适合跑长途吗？", "电动车取代燃油车"]))
    assert early.published_after_year is None
    assert late.published_after_year is None
    assert early.discussion_size == 7 and late.discussion_size is None
    assert early.text == "充电站间距影响路线。"
    assert late.url == new["Url"]
    assert topics == []
    assert all(args[:2] != ("search", "global") for args in calls)
    assert "返回 3 条结果，其中 2 条可作为回答候选" in caplog.text
    assert "去重后共 2 条" in caplog.text


def test_historical_search_tries_years_until_an_older_candidate(monkeypatch):
    calls = []

    def row(id, year):
        return {
            "Title": "新能源车能取代燃油车吗？",
            "ContentText": "电动车的续航和价格会影响普及。",
            "Url": f"https://www.zhihu.com/answer/{id}",
            "EditTime": int(datetime(year, 6, 1, tzinfo=zhihu.TZ).timestamp()),
        }

    async def call(*args):
        if args[:2] != ("search", "zhihu"):
            return {"Items": []}
        query = args[3]
        calls.append(query)
        return {"Items": [row(1, 2025), row(2, 2018)] if "2013年" in query else [row(1, 2025)]}

    monkeypatch.setattr(zhihu, "_call", call)
    answers, _ = asyncio.run(zhihu.search(["新能源车能取代燃油车吗？"]))
    assert calls == ["新能源车能取代燃油车吗？", "新能源车能取代燃油车吗？ 2012年", "新能源车能取代燃油车吗？ 2013年"]
    assert {answer.year for answer in answers} == {2018, 2025}


def test_historical_search_failure_is_reported_when_years_are_missing(monkeypatch):
    async def call(*args):
        if "2012年" in args[3]:
            raise zhihu.ZhihuError("知乎检索达到调用限制，请稍后重试。")
        return {"Items": []}

    monkeypatch.setattr(zhihu, "_call", call)
    with pytest.raises(zhihu.ZhihuError, match="历史回答检索"):
        asyncio.run(zhihu.search(["新能源车能取代燃油车吗？"]))


def test_one_second_between_searches_including_historical(monkeypatch):
    events = []

    async def sleep(seconds):
        events.append(("wait", seconds))

    async def call(*args):
        if args[:2] != ("search", "zhihu"):
            return {"Items": []}
        query = args[3]
        events.append(("search", query))
        year = 2018 if "2012年" in query else 2025
        return {"Items": [{
            "Title": "新能源车能取代燃油车吗？",
            "ContentText": "续航和价格影响普及。",
            "Url": f"https://www.zhihu.com/answer/{year}",
            "EditTime": int(datetime(year, 6, 1, tzinfo=zhihu.TZ).timestamp()),
        }]}

    monkeypatch.setattr(zhihu.asyncio, "sleep", sleep)
    monkeypatch.setattr(zhihu, "_call", call)
    asyncio.run(zhihu.search(["新能源车能取代燃油车吗？", "新能源车取代燃油车", "电动车替代燃油车"]))
    assert events == [
        ("search", "新能源车能取代燃油车吗？"), ("wait", 1),
        ("search", "新能源车取代燃油车"), ("wait", 1),
        ("search", "电动车替代燃油车"), ("wait", 1),
        ("search", "新能源车取代燃油车 2012年"),
    ]
