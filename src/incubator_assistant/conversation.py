"""Business workflow for the project-incubation assistant.

Raw ideas are stored before AI analysis. Review commands only read or update
durable Base records, so they remain useful after the process restarts.
"""

from __future__ import annotations

import re
from typing import Protocol

from .adapters.feishu import IdeaDetail, IdeaSummary
from .providers.deepseek import OpportunityAssessment, OpportunityAnalyst, ResearchPlan


class IncubatorStore(Protocol):
    def capture_idea(self, idea: str, source: str = "飞书机器人") -> str: ...
    def complete_idea_analysis(self, record_id: str, assessment: OpportunityAssessment) -> None: ...
    def list_ideas(self, statuses: set[str] | None = None) -> list[IdeaSummary]: ...
    def resolve_idea(self, query: str) -> IdeaSummary: ...
    def get_idea_detail(self, record_id: str) -> IdeaDetail: ...
    def update_idea_decision(self, record_id: str, status: str, conclusion: str) -> None: ...
    def save_research_analysis(self, idea: IdeaDetail, plan: ResearchPlan) -> None: ...
    def create_project_from_existing_idea(self, record_id: str) -> str: ...


class IncubatorConversation:
    _ACTION_PATTERN = re.compile(r"^(看|研究|暂缓|淘汰|pass|立项)\s*(.+)$", re.IGNORECASE)

    def __init__(self, analyst: OpportunityAnalyst, store: IncubatorStore) -> None:
        self._analyst = analyst
        self._store = store
        self._review_lists: dict[str, list[IdeaSummary]] = {}

    def is_command(self, text: str) -> bool:
        message = self._normalized_command(text)
        return message in {"帮助", "help", "开始", "待审核", "查看待审核"} or bool(
            self._ACTION_PATTERN.match(message)
        )

    def handle_command(self, sender_id: str, text: str) -> str:
        message = self._normalized_command(text)
        if message in {"帮助", "help", "开始"}:
            return self.help_text()
        if message in {"待审核", "查看待审核"}:
            ideas = self._store.list_ideas({"待审核"})
            self._review_lists[sender_id] = ideas
            return self.render_review_queue(ideas)
        action = self._ACTION_PATTERN.match(message)
        if action:
            command, query = action.groups()
            command = command.lower()
            if command == "看":
                return self._show(sender_id, query)
            if command == "研究":
                return self._start_research(sender_id, query)
            if command == "暂缓":
                return self._keep_pending(sender_id, query)
            if command in {"淘汰", "pass"}:
                return self._set_status(sender_id, query, "已淘汰", "审核后 Pass")
            if command == "立项":
                return self._approve(sender_id, query)
        return self.help_text()

    def capture(self, idea: str) -> str:
        return self._store.capture_idea(idea)

    def analyze(self, record_id: str, idea: str) -> str:
        assessment = self._analyst.assess(idea)
        self._store.complete_idea_analysis(record_id, assessment)
        return self.render_assessment(record_id, assessment)

    @staticmethod
    def help_text() -> str:
        return (
            "直接发送一个灵感，我会先写入灵感库，再自动初评。\n\n"
            "审核指令：\n"
            "• 待审核：查看等待决策的灵感\n"
            "• 看 <序号>：查看项目概要\n"
            "• 研究 <序号>：补充方案分析，状态仍为待审核\n"
            "• Pass <序号>：标记已淘汰\n"
            "• 立项 <序号>：创建关联项目\n\n"
            "也可以直接问：灵感库里有什么值得做的吗？"
        )

    @staticmethod
    def _normalized_command(text: str) -> str:
        """Recognize common review questions without treating them as new ideas."""
        message = re.sub(r"^\s*@\S+\s*", "", text.strip())
        review_words = ("看", "查看", "有哪些", "值得", "审核", "项目")
        if "灵感库" in message and any(word in message for word in review_words):
            return "待审核"
        return message

    @staticmethod
    def render_assessment(record_id: str, assessment: OpportunityAssessment) -> str:
        return (
            "已完成初评并写入灵感库。\n\n"
            f"项目名称：{assessment.title}\n"
            f"目标用户：{assessment.target_users}\n"
            f"核心问题：{assessment.problem}\n\n"
            "MVP：\n• " + "\n• ".join(assessment.mvp) + "\n\n"
            "主要风险：\n• " + "\n• ".join(assessment.risks) + "\n\n"
            f"建议：{assessment.recommendation}\n\n"
            "稍后回复“待审核”统一查看，再按序号决定研究、Pass 或立项。"
        )

    @staticmethod
    def render_review_queue(ideas: list[IdeaSummary]) -> str:
        if not ideas:
            return "当前没有待审核灵感。"
        rows = [f"{index}. {idea.title}" for index, idea in enumerate(ideas, start=1)]
        return (
            f"待审核灵感（{len(ideas)}）：\n\n"
            + "\n".join(rows)
            + "\n\n回复：看 <序号> / 研究 <序号> / Pass <序号> / 立项 <序号>"
        )

    def _show(self, sender_id: str, query: str) -> str:
        try:
            idea = self._resolve(sender_id, query)
        except LookupError as error:
            return str(error)
        return self.render_idea_detail(self._store.get_idea_detail(idea.record_id))

    @staticmethod
    def render_idea_detail(idea: IdeaDetail) -> str:
        sections = [
            f"项目名称：\n{idea.title}",
            f"AI 初步评价：\n{idea.ai_assessment or '尚未填写'}",
            f"主要风险：\n{idea.risks or '尚未填写'}",
            f"审核结论：\n{idea.audit_conclusion or '尚未填写'}",
        ]
        if idea.raw_description:
            sections.append(f"原始描述：\n{idea.raw_description}")
        if idea.raw_material_link:
            sections.append(f"原始材料链接：\n{idea.raw_material_link}")
        if idea.research_analysis:
            sections.append(f"方案分析：\n{idea.research_analysis}")
        if idea.source:
            sections.append(f"来源：\n{idea.source}")
        return "\n\n".join(sections)

    def _set_status(self, sender_id: str, query: str, status: str, conclusion: str) -> str:
        try:
            idea = self._resolve(sender_id, query)
        except LookupError as error:
            return str(error)
        self._store.update_idea_decision(idea.record_id, status, conclusion)
        return f"已更新「{idea.title}」为：{status}。"

    def _start_research(self, sender_id: str, query: str) -> str:
        try:
            idea = self._resolve(sender_id, query)
        except LookupError as error:
            return str(error)
        detail = self._store.get_idea_detail(idea.record_id)
        if detail.research_analysis:
            return f"「{detail.title}」已有方案分析，可直接在灵感库中查看。"
        plan = self._analyst.create_research_plan(
            title=detail.title,
            raw_description=detail.raw_description,
            ai_assessment=detail.ai_assessment,
            risks=detail.risks,
        )
        self._store.save_research_analysis(detail, plan)
        self._store.update_idea_decision(
            idea.record_id, "待审核", "已生成方案分析，等待立项或淘汰"
        )
        return f"已为「{detail.title}」生成方案分析。\n状态仍为待审核，可继续立项或 Pass。"

    def _keep_pending(self, sender_id: str, query: str) -> str:
        try:
            idea = self._resolve(sender_id, query)
        except LookupError as error:
            return str(error)
        return f"「{idea.title}」仍为待审核。现在不再使用“暂缓”状态，可之后继续查看、研究、立项或 Pass。"

    def _approve(self, sender_id: str, query: str) -> str:
        try:
            idea = self._resolve(sender_id, query)
        except LookupError as error:
            return str(error)
        project_id = self._store.create_project_from_existing_idea(idea.record_id)
        return f"已立项「{idea.title}」。项目记录：{project_id}；原灵感已保留并关联到项目库。"

    def _resolve(self, sender_id: str, query: str) -> IdeaSummary:
        query = query.strip()
        if query.isdigit():
            index = int(query) - 1
            ideas = self._review_lists.get(sender_id, [])
            if 0 <= index < len(ideas):
                return ideas[index]
            raise LookupError("请先回复“待审核”查看最新清单，再使用其中的序号。")
        return self._store.resolve_idea(query)
