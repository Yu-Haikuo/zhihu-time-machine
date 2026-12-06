import asyncio
from datetime import datetime
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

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
    assert early.created_year is None
    assert late.created_year is None
    assert early.time_label == "发布或更新"
    assert early.discussion_size == 7 and late.discussion_size is None
    assert early.text == "充电站间距影响路线。"
    assert late.url == new["Url"]
    assert topics == []
    assert all(args[:2] != ("search", "global") for args in calls)
    assert "返回 3 条结果，其中 2 条可作为回答候选" in caplog.text
    assert "去重后共 2 条" in caplog.text


def test_historical_search_uses_bounded_date_windows(monkeypatch):
    calls = []

    def row(id, year):
        return {
            "Title": "新能源车能取代燃油车吗？",
            "ContentText": "电动车的续航和价格会影响普及。",
            "Url": f"https://www.zhihu.com/answer/{id}",
            "EditTime": int(datetime(year, 6, 1, tzinfo=zhihu.TZ).timestamp()),
            "CreateTime": int(datetime(year - 1, 6, 1, tzinfo=zhihu.TZ).timestamp()),
        }

    async def call(*args):
        if args[:2] == ("search", "zhihu"):
            return {"Items": [row(1, 2025), row(2, 2024)]}
        if args[:2] == ("http", "request"):
            params = parse_qs(urlsplit(args[3]).query)
            calls.append(params)
            return {"Items": [row(3, 2018), row(4, 2021), row(2, 2024)]}
        return {"Items": []}

    monkeypatch.setattr(zhihu, "_call", call)
    answers, _ = asyncio.run(zhihu.search(["新能源车能取代燃油车吗？"]))
    start = int(datetime(2016, 1, 1, tzinfo=zhihu.TZ).timestamp())
    end = int(datetime(2019, 1, 1, tzinfo=zhihu.TZ).timestamp()) - 1
    start_middle = int(datetime(2019, 1, 1, tzinfo=zhihu.TZ).timestamp())
    start_recent = int(datetime(2023, 1, 1, tzinfo=zhihu.TZ).timestamp())
    end_recent = int(datetime(2025, 1, 1, tzinfo=zhihu.TZ).timestamp()) - 1
    assert [params["Query"] for params in calls] == [["新能源车能取代燃油车吗？"]] * 4
    assert [params["SortBy"][0] for params in calls] == [
        f"EditTime:asc:(,{start - 1})", f"EditTime:asc:({start},{end})",
        f"EditTime:asc:({start_middle},{start_recent - 1})",
        f"EditTime:asc:({start_recent},{end_recent})",
    ]
    assert {answer.year for answer in answers} == {2018, 2021, 2024, 2025}
    historical = next(answer for answer in answers if answer.year == 2018)
    assert historical.created_year == 2017
    assert historical.created_at == int(datetime(2017, 6, 1, tzinfo=zhihu.TZ).timestamp())
    assert historical.time_label == "更新"


def test_historical_search_failure_is_reported_when_years_are_missing(monkeypatch):
    async def call(*args):
        if args[:2] == ("http", "request"):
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
        if args[:2] == ("http", "request"):
            events.append(("history", parse_qs(urlsplit(args[3]).query)["Query"][0]))
            return {"Items": []}
        if args[:2] != ("search", "zhihu"):
            return {"Items": []}
        query = args[3]
        events.append(("search", query))
        year = 2025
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
        ("history", "新能源车能取代燃油车吗？"), ("wait", 1),
        ("history", "新能源车取代燃油车"), ("wait", 1),
        ("history", "新能源车取代燃油车"),
        ("wait", 1), ("history", "新能源车取代燃油车"),
    ]
