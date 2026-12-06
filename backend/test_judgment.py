from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from datetime import datetime, timedelta, timezone

from . import judgment
from .models import Candidate


class JudgmentTest(IsolatedAsyncioTestCase):
    def setUp(self):
        self.older = Candidate(
            id="old",
            year=2018,
            title="较早回答",
            author="甲",
            url="https://www.zhihu.com/question/1/answer/1",
            text="当时模型只会处理训练过的题型，所以很难参与证明。",
            time_label="发布或更新",
        )
        self.newer = Candidate(
            id="new",
            year=2026,
            title="较新回答",
            author="乙",
            url="https://www.zhihu.com/question/1/answer/2",
            text="2025 年的案例表明，模型可为研究者检查证明步骤。",
            time_label="发布或更新",
            created_at=int(datetime.now(timezone.utc).timestamp()),
            votes=0,
        )
        self.pair = judgment._Pair(
            older_id=self.older.id,
            newer_id=self.newer.id,
            older_paragraphs=[1],
            newer_paragraphs=[1],
            older_reasoning="当时模型只能处理训练过的题型。",
            newer_gain="后来的案例表明模型能检查步骤。",
            event_year=2025,
            hot_topic=None,
        )

    async def test_logs_when_candidates_have_only_one_year(self):
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            result = await judgment.judge_trial("AI 能辅助证明吗？", [self.older], [])
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertIn("候选回答的发布或更新年份少于两个", logs.output[0])

    async def test_missing_or_old_creation_time_cannot_be_recent(self):
        for timestamp in (None, int((datetime.now(timezone.utc) - timedelta(days=800)).timestamp())):
            self.newer.created_at = timestamp
            with patch.object(judgment, "_run", AsyncMock()) as run:
                result = await judgment.judge_trial("AI 能辅助证明吗？", [self.older, self.newer], [])
            self.assertEqual(result.status, "insufficient_evidence")
            self.assertIn("最近两年", result.message)
            run.assert_not_awaited()

    async def test_model_cannot_select_an_answer_older_than_two_years(self):
        old_late = self.newer.model_copy(update={
            "id": "old_late", "created_at": int((datetime.now(timezone.utc) - timedelta(days=800)).timestamp())
        })
        pair = self.pair.model_copy(update={"newer_id": old_late.id})
        selection = judgment._Selection(has_comparable_change=True, pair=pair)
        with patch.object(judgment, "_run", AsyncMock(return_value=selection)) as run:
            result = await judgment.judge_trial("AI 能辅助证明吗？", [self.older, old_late, self.newer], [])
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(run.await_count, 1)
        self.assertEqual(run.await_args.args[2]["recent_answer_ids"], ["new"])

    async def test_requires_valid_paragraph_reference_before_summarizing(self):
        pair = self.pair.model_copy(update={"newer_paragraphs": [1, 2]})
        selection = judgment._Selection(has_comparable_change=True, pair=pair)
        with patch.object(judgment, "_run", AsyncMock(return_value=selection)) as run:
            result = await judgment.judge_trial("AI 能辅助证明吗？", [self.older, self.newer], [])
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(run.await_count, 1)

    async def test_popularity_cannot_override_missing_value(self):
        self.newer.votes = 9000
        selection = judgment._Selection(has_comparable_change=True, pair=None)
        with patch.object(judgment, "_run", AsyncMock(return_value=selection)) as run:
            result = await judgment.judge_trial(
                "AI 能辅助证明吗？", [self.older, self.newer], [self.newer.title]
            )
        self.assertEqual(result.status, "low_value")
        self.assertIsNone(result.card)
        self.assertEqual(run.await_count, 1)

    async def test_later_edit_alone_does_not_establish_sequence(self):
        self.newer.text += "\n\n模型也能帮助检查步骤。"
        pair = self.pair.model_copy(update={"newer_paragraphs": [2]})
        selection = judgment._Selection(has_comparable_change=True, pair=pair)
        with patch.object(judgment, "_run", AsyncMock(return_value=selection)) as run:
            result = await judgment.judge_trial("AI 能辅助证明吗？", [self.older, self.newer], [])
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(run.await_count, 1)

    async def test_dated_event_can_support_pair_without_votes(self):
        self.newer.text += "\n\n另一个话题。\n作者还提到，人类仍负责最后核对。"
        pair = self.pair.model_copy(update={"newer_paragraphs": [3, 1]})
        selection = judgment._Selection(has_comparable_change=True, pair=pair)
        summary = judgment._Summary(
            early_summary="当时模型只会处理训练过的题型。",
            late_summary="作者举例说明模型可以检查证明步骤。",
            contrast="模型可以辅助检查证明步骤。",
        )
        with patch.object(judgment, "_run", AsyncMock(side_effect=[selection, summary])) as run:
            result = await judgment.judge_trial("AI 能辅助证明吗？", [self.older, self.newer], [])
        late_input = run.await_args.args[2]["late"]
        self.assertEqual(
            late_input["evidence"],
            "2025 年的案例表明，模型可为研究者检查证明步骤。\n\n作者还提到，人类仍负责最后核对。",
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.card.late.year, 2025)
        self.assertEqual(result.card.late.time_label, "文中事件")
        self.assertEqual(result.card.late.url, self.newer.url)

    async def test_later_creation_year_can_support_pair_without_event_date(self):
        self.newer.created_year = datetime.now(timezone.utc).year
        self.newer.text = "有案例表明模型可为研究者检查证明步骤。"
        pair = self.pair.model_copy(update={"event_year": None})
        selection = judgment._Selection(has_comparable_change=True, pair=pair)
        summary = judgment._Summary(
            early_summary="早期的模型只能处理训练过的题型。",
            late_summary="较新的案例显示模型能检查证明步骤。",
            contrast="模型已经能辅助检查证明步骤。",
        )
        with patch.object(judgment, "_run", AsyncMock(side_effect=[selection, summary])):
            result = await judgment.judge_trial("AI 能辅助证明吗？", [self.older, self.newer], [])
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.card.late.year, self.newer.year)
        self.assertEqual(result.card.late.time_label, self.newer.time_label)
