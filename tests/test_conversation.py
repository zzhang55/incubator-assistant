import unittest

from src.incubator_assistant.adapters.feishu import IdeaDetail, IdeaSummary
from src.incubator_assistant.conversation import IncubatorConversation
from src.incubator_assistant.providers.deepseek import OpportunityAssessment, ResearchPlan


class StubAnalyst:
    def assess(self, idea: str) -> OpportunityAssessment:
        return OpportunityAssessment(
            title="测试项目",
            target_users="独立开发者",
            problem=idea,
            mvp=["建表", "记录", "复盘"],
            risks=["没有试点"],
            recommendation="立项",
        )

    def create_research_plan(self, **kwargs) -> ResearchPlan:
        return ResearchPlan(
            user_and_scenario="独立开发者在立项前筛选灵感",
            alternatives=["手工笔记"],
            validation_hypotheses=["用户会持续录入"],
            mvp_boundary="只做灵感收集和筛选，不做开发管理。",
            research_tasks=["访谈 3 位用户"],
            evidence_notes="以上均为待验证假设。",
        )


class StubStore:
    def __init__(self) -> None:
        self.ideas = {}
        self.completed = []
        self.updated = []
        self.projects = []
        self.documents = []

    def capture_idea(self, idea, source="飞书机器人"):
        record_id = "rec-idea"
        self.ideas[record_id] = IdeaSummary(record_id, idea, "待审核", "", source)
        return record_id

    def complete_idea_analysis(self, record_id, assessment):
        self.completed.append((record_id, assessment))
        self.ideas[record_id] = IdeaSummary(
            record_id, assessment.title, "待审核", assessment.recommendation, "飞书机器人"
        )

    def list_ideas(self, statuses=None):
        values = list(self.ideas.values())
        return [idea for idea in values if statuses is None or idea.status in statuses]

    def resolve_idea(self, query):
        for idea in self.ideas.values():
            if idea.record_id == query:
                return idea
        raise LookupError("没有找到对应灵感。先回复“待审核”查看编号。")

    def get_idea_detail(self, record_id):
        idea = self.ideas[record_id]
        return IdeaDetail(
            record_id=record_id,
            title=idea.title,
            ai_assessment="目标用户：独立开发者\n核心问题：项目分散",
            risks="没有试点",
            audit_conclusion="待决定是否进入研究",
            raw_description="做一个项目中枢",
            raw_material_link="",
            research_analysis="",
            source=idea.source,
        )

    def update_idea_decision(self, record_id, status, conclusion):
        self.updated.append((record_id, status, conclusion))

    def save_research_analysis(self, idea, plan):
        self.documents.append((idea, plan))

    def create_project_from_existing_idea(self, record_id):
        self.projects.append(record_id)
        return "rec-project"


class ConversationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = StubStore()
        self.conversation = IncubatorConversation(StubAnalyst(), self.store)

    def test_idea_is_captured_before_analysis(self) -> None:
        record_id = self.conversation.capture("做一个项目中枢")
        self.assertEqual("待审核", self.store.ideas[record_id].status)
        reply = self.conversation.analyze(record_id, "做一个项目中枢")
        self.assertIn("已完成初评", reply)
        self.assertEqual("待审核", self.store.ideas[record_id].status)

    def test_review_queue_does_not_invoke_the_model(self) -> None:
        record_id = self.conversation.capture("做一个项目中枢")
        self.conversation.analyze(record_id, "做一个项目中枢")
        reply = self.conversation.handle_command("ou-user", "待审核")
        self.assertIn("1. 测试项目", reply)

    def test_natural_language_review_question_is_not_a_new_idea(self) -> None:
        record_id = self.conversation.capture("做一个项目中枢")
        self.conversation.analyze(record_id, "做一个项目中枢")
        question = "@项目孵化助手 帮我看一下灵感库项目，有值得做的吗？"
        self.assertTrue(self.conversation.is_command(question))
        reply = self.conversation.handle_command("ou-user", question)
        self.assertIn("待审核灵感", reply)
        self.assertEqual(1, len(self.store.ideas))

    def test_research_updates_the_existing_idea(self) -> None:
        record_id = self.conversation.capture("做一个项目中枢")
        self.conversation.analyze(record_id, "做一个项目中枢")
        self.conversation.handle_command("ou-user", "待审核")
        self.conversation.handle_command("ou-user", "研究 1")
        self.assertEqual(
            ("rec-idea", "待审核", "已生成方案分析，等待立项或淘汰"),
            self.store.updated[0],
        )
        self.assertEqual(1, len(self.store.documents))

    def test_compact_action_does_not_create_a_new_idea(self) -> None:
        record_id = self.conversation.capture("做一个项目中枢")
        self.conversation.analyze(record_id, "做一个项目中枢")
        self.conversation.handle_command("ou-user", "待审核")
        self.assertTrue(self.conversation.is_command("看1"))
        reply = self.conversation.handle_command("ou-user", "看1")
        self.assertIn("测试项目", reply)
        self.assertEqual(1, len(self.store.ideas))

    def test_legacy_defer_command_keeps_the_idea_pending(self) -> None:
        record_id = self.conversation.capture("做一个项目中枢")
        self.conversation.analyze(record_id, "做一个项目中枢")
        self.conversation.handle_command("ou-user", "待审核")
        self.assertTrue(self.conversation.is_command("暂缓 1"))
        reply = self.conversation.handle_command("ou-user", "暂缓 1")
        self.assertIn("仍为待审核", reply)
        self.assertEqual(1, len(self.store.ideas))
        self.assertEqual([], self.store.updated)

    def test_show_renders_the_full_review_detail(self) -> None:
        record_id = self.conversation.capture("做一个项目中枢")
        self.conversation.analyze(record_id, "做一个项目中枢")
        self.conversation.handle_command("ou-user", "待审核")
        reply = self.conversation.handle_command("ou-user", "看 1")
        self.assertIn("项目名称：\n测试项目", reply)
        self.assertIn("AI 初步评价：\n目标用户：独立开发者", reply)
        self.assertIn("审核结论：\n待决定是否进入研究", reply)
        self.assertNotIn("当前状态", reply)

    def test_approval_keeps_the_source_idea(self) -> None:
        record_id = self.conversation.capture("做一个项目中枢")
        self.conversation.analyze(record_id, "做一个项目中枢")
        self.conversation.handle_command("ou-user", "待审核")
        reply = self.conversation.handle_command("ou-user", "立项 1")
        self.assertIn("原灵感已保留", reply)
        self.assertEqual(["rec-idea"], self.store.projects)


if __name__ == "__main__":
    unittest.main()
