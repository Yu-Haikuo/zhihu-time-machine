import asyncio
from datetime import datetime

from . import zhihu


def test_date_window_adds_evidence_to_existing_answer(monkeypatch):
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
    since_2019 = int(datetime(2019, 1, 1, tzinfo=zhihu.TZ).timestamp())

    async def call(*args):
        if args[:2] == ("search", "zhihu"):
            return {"Items": [old, new, row("/question/42", 2020)]}
        if args[:2] == ("search", "global"):
            recent = args[-1].endswith(f"publish_time>={since_2019}")
            return {"Items": [new] if recent else [old]}
        if args[0] == "hot":
            raise zhihu.ZhihuError("热榜暂不可用")
        return {"Items": [], "Paging": {"Totals": 7}}

    monkeypatch.setattr(zhihu, "_call", call)
    (early, late), topics = asyncio.run(zhihu.search(["电动车适合跑长途吗？"]))
    assert early.published_after_year is None
    assert late.published_after_year == 2018
    assert early.discussion_size == 7 and late.discussion_size is None
    assert early.text == "充电站间距影响路线。"
    assert late.url == new["Url"]
    assert topics == []
