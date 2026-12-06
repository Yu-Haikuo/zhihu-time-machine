from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from . import main
from .models import AnswerCard, TrialCard, TrialResponse

client = TestClient(main.app)


def test_index_serves_frontend():
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "知识时光机" in response.text


def test_empty_question_is_rejected(monkeypatch):
    classify = AsyncMock()
    monkeypatch.setattr(main, "classify_question", classify)

    response = client.post("/api/trial", json={"question": "   "})

    assert response.status_code == 422
    classify.assert_not_called()


def test_unsupported_question_skips_retrieval(monkeypatch):
    monkeypatch.setattr(main, "classify_question", AsyncMock(return_value=None))
    search = AsyncMock()
    monkeypatch.setattr(main, "search", search)

    response = client.post("/api/trial", json={"question": "AI 怎么证明黎曼猜想？"})

    assert response.status_code == 200
    assert response.json() == {
        "status": "unsupported",
        "message": "目前试用版仅支持能用「是／否」回答的问题。",
        "card": None,
    }
    search.assert_not_called()


def test_trial_returns_the_judged_card(monkeypatch):
    question = "形式化验证能检查 AI 生成的证明吗？"
    queries = [question, "甲主题 早期观点"]
    early = AnswerCard(
        year=2018,
        title="早期观点",
        author="甲",
        url="https://www.zhihu.com/question/1/answer/2",
        summary="当时认为没有足够证据。",
        time_label="发布",
    )
    late = AnswerCard(
        year=2025,
        title="后续回顾",
        author="乙",
        url="https://www.zhihu.com/question/1/answer/3",
        summary="后来补足了证据。",
        time_label="发布",
    )
    result = TrialResponse(
        status="ok",
        message="找到一组时间对照。",
        card=TrialCard(question=question, contrast="证据从不足到补足。", early=early, late=late),
    )
    hot_titles = ["甲主题"]
    classify = AsyncMock(return_value=queries)
    search = AsyncMock(return_value=([], hot_titles))
    judge = AsyncMock(return_value=result)
    monkeypatch.setattr(main, "classify_question", classify)
    monkeypatch.setattr(main, "search", search)
    monkeypatch.setattr(main, "judge_trial", judge)

    response = client.post("/api/trial", json={"question": f" {question} "})

    assert response.status_code == 200
    assert response.json() == result.model_dump()
    classify.assert_awaited_once_with(question)
    search.assert_awaited_once_with(queries)
    judge.assert_awaited_once_with(question, [], hot_titles)


def test_source_failure_is_an_http_error(monkeypatch):
    question = "形式化验证能检查 AI 生成的证明吗？"
    message = "知乎接口暂时无法访问。"
    monkeypatch.setattr(main, "classify_question", AsyncMock(return_value=[question]))
    monkeypatch.setattr(main, "search", AsyncMock(side_effect=main.ZhihuError(message)))

    response = client.post("/api/trial", json={"question": question})

    assert response.status_code == 502
    assert response.json() == {"detail": message}


def test_judgment_failure_is_an_http_error(monkeypatch):
    message = "判断服务暂时无法访问。"
    monkeypatch.setattr(
        main, "classify_question", AsyncMock(side_effect=main.JudgmentError(message))
    )

    response = client.post("/api/trial", json={"question": "形式化验证能检查 AI 生成的证明吗？"})

    assert response.status_code == 502
    assert response.json() == {"detail": message}


def test_shared_card_opens_original_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "SHARES", tmp_path)

    def answer(year):
        return AnswerCard(
            year=year, title="原问题", author="答主", summary=f"{year} 年的看法",
            url=f"https://www.zhihu.com/answer/{year}", time_label="创建",
        )

    card = TrialCard(question="能跑长途吗？", contrast="沿途多了快充站。",
                     early=answer(2016), late=answer(2026)).model_dump()
    key = client.post("/api/shares", json=card).json()["id"]
    client.post("/api/shares", json={**card, "contrast": "另一组回答。"})
    assert client.get(f"/api/shares/{key}").json() == card
