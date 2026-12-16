import unittest
from urllib.error import HTTPError
from unittest import mock

from src.incubator_assistant.adapters.feishu import FeishuIncubatorAdapter, IdeaDetail
from src.incubator_assistant.providers.deepseek import OpportunityAssessment, ResearchPlan


class FeishuAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assessment = OpportunityAssessment(
            title="线索管理试点",
            target_users="小型服务团队",
            problem="线索跟进分散",
            mvp=["建立线索表", "建立逾期视图", "进行一次复盘"],
            risks=["缺少真实试点", "数据需脱敏"],
            recommendation="立项",
        )

    def test_card_requires_explicit_human_actions(self) -> None:
        card = FeishuIncubatorAdapter.render_confirmation_card(None, self.assessment)
        self.assertEqual(card["actions"], ["立项", "保留待审核", "继续补充"])

    def test_approved_idea_links_to_project_record(self) -> None:
        fields = FeishuIncubatorAdapter.idea_fields(
            "做一个 CRM", self.assessment, status="已立项", project_record_id="rec123"
        )
        self.assertEqual(fields["关联项目"], ["rec123"])
        self.assertEqual(fields["状态"], "已立项")

    def test_missing_base_scope_has_a_clear_message(self) -> None:
        error = HTTPError("https://example.test", 400, "Bad Request", {}, None)
        error.read = lambda: b'{"code":99991672,"msg":"Access denied"}'
        with self.assertRaisesRegex(RuntimeError, "base:record:create"):
            with mock.patch(
                "src.incubator_assistant.adapters.feishu.urlopen", side_effect=error
            ):
                FeishuIncubatorAdapter._post("https://example.test", {})

    def test_sends_text_through_the_bot_message_api(self) -> None:
        adapter = FeishuIncubatorAdapter.__new__(FeishuIncubatorAdapter)
        adapter._tenant_access_token = lambda: "test-token"
        captured = {}

        def fake_post(url, body, token=None):
            captured.update(url=url, body=body, token=token)
            return {"data": {"message_id": "om-test"}}

        adapter._post = fake_post
        self.assertEqual("om-test", adapter.send_text_message("oc-test", "你好"))
        self.assertIn("receive_id_type=chat_id", captured["url"])
        self.assertEqual("oc-test", captured["body"]["receive_id"])
        self.assertEqual('{"text": "你好"}', captured["body"]["content"])

    def test_empty_idea_list_has_no_items_key(self) -> None:
        adapter = FeishuIncubatorAdapter.__new__(FeishuIncubatorAdapter)
        adapter.config = type(
            "Config", (), {"base_token": "base", "ideas_table_id": "ideas"}
        )()
        adapter._tenant_access_token = lambda: "test-token"
        adapter._get = lambda url, token=None: {"data": {"has_more": False, "total": 0}}
        self.assertEqual([], adapter.list_ideas())

    def test_field_text_handles_base_url_values(self) -> None:
        self.assertEqual("https://example.test", FeishuIncubatorAdapter._field_text({"link": "https://example.test"}))

    def test_field_text_prefers_a_link_value(self) -> None:
        self.assertEqual(
            "https://example.test",
            FeishuIncubatorAdapter._field_text(
                {"text": "打开链接", "link": "https://example.test"}
            ),
        )

    def test_research_analysis_is_structured_text(self) -> None:
        idea = IdeaDetail(
            "rec", "测试项目", "初评", "风险", "待审核", "原始描述", "", "", "机器人"
        )
        plan = ResearchPlan("用户与场景", ["替代方案"], ["验证假设"], "MVP 边界", ["调研任务"], "均待验证")
        analysis = FeishuIncubatorAdapter.render_research_analysis(idea, plan)
        self.assertIn("目标用户与使用场景：\n用户与场景", analysis)
        self.assertIn("待验证假设：\n• 验证假设", analysis)


if __name__ == "__main__":
    unittest.main()
