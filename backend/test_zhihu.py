import asyncio
from datetime import datetime

from . import zhihu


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
