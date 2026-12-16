"""Feishu Base adapter for the project-incubation workflow."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from ..config import load_local_env
from ..providers.deepseek import OpportunityAssessment, ResearchPlan


@dataclass(frozen=True)
class FeishuBaseConfig:
    app_id: str
    app_secret: str
    base_token: str
    ideas_table_id: str
    projects_table_id: str

    @classmethod
    def from_environment(cls) -> "FeishuBaseConfig":
        load_local_env()
        names = (
            "FEISHU_APP_ID",
            "FEISHU_APP_SECRET",
            "FEISHU_BASE_TOKEN",
            "FEISHU_IDEAS_TABLE_ID",
            "FEISHU_PROJECTS_TABLE_ID",
        )
        values = {name: os.getenv(name, "").strip() for name in names}
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise ValueError("缺少飞书配置：" + "、".join(missing))
        return cls(
            app_id=values["FEISHU_APP_ID"],
            app_secret=values["FEISHU_APP_SECRET"],
            base_token=values["FEISHU_BASE_TOKEN"],
            ideas_table_id=values["FEISHU_IDEAS_TABLE_ID"],
            projects_table_id=values["FEISHU_PROJECTS_TABLE_ID"],
        )


@dataclass(frozen=True)
class IdeaSummary:
    record_id: str
    title: str
    status: str
    recommendation: str
    source: str


@dataclass(frozen=True)
class IdeaDetail:
    """The review-facing fields for one idea record."""

    record_id: str
    title: str
    ai_assessment: str
    risks: str
    audit_conclusion: str
    raw_description: str
    raw_material_link: str
    research_analysis: str
    source: str


class FeishuIncubatorAdapter:
    token_endpoint = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
    api_root = "https://open.feishu.cn/open-apis/bitable/v1"

    def __init__(self, config: FeishuBaseConfig | None = None) -> None:
        self.config = config or FeishuBaseConfig.from_environment()

    def render_confirmation_card(self, assessment: OpportunityAssessment) -> dict:
        """Return a provider-neutral card payload until the Feishu SDK is configured."""
        return {
            "title": "请确认立项建议",
            "summary": {
                "目标用户": assessment.target_users,
                "核心问题": assessment.problem,
                "最小 MVP": "；".join(assessment.mvp),
                "主要风险": "；".join(assessment.risks),
                "建议": assessment.recommendation,
            },
            "actions": ["立项", "保留待审核", "继续补充"],
        }

    def save_as_idea(self, idea: str, assessment: OpportunityAssessment) -> str:
        return self._create_record(
            self.config.ideas_table_id,
            self.idea_fields(idea, assessment, status="待审核"),
        )

    def capture_idea(self, idea: str, source: str = "飞书机器人") -> str:
        """Create the durable raw record before invoking any AI analysis."""
        title = idea.replace("\n", " ").strip()[:48] or "未命名灵感"
        return self._create_record(
            self.config.ideas_table_id,
            {
                "灵感名称": title,
                "原始描述": idea,
                "来源": source,
                "状态": "待审核",
            },
        )

    def complete_idea_analysis(self, record_id: str, assessment: OpportunityAssessment) -> None:
        self._update_record(
            self.config.ideas_table_id,
            record_id,
            {
                "灵感名称": assessment.title,
                "状态": "待审核",
                "AI 初评": (
                    f"目标用户：{assessment.target_users}\n"
                    f"核心问题：{assessment.problem}\n"
                    f"最小 MVP：{'；'.join(assessment.mvp)}"
                ),
                "建议": assessment.recommendation,
                "主要风险": "；".join(assessment.risks),
            },
        )

    def update_idea_decision(self, record_id: str, status: str, conclusion: str) -> None:
        if status not in {"待审核", "已立项", "已淘汰"}:
            raise ValueError("不支持的灵感状态：" + status)
        self._update_record(
            self.config.ideas_table_id,
            record_id,
            {"状态": status, "审核结论": conclusion},
        )

    def save_research_analysis(self, idea: IdeaDetail, plan: ResearchPlan) -> None:
        self._update_record(
            self.config.ideas_table_id,
            idea.record_id,
            {"方案分析": self.render_research_analysis(idea, plan)},
        )

    def list_ideas(self, statuses: set[str] | None = None) -> list[IdeaSummary]:
        token = self._tenant_access_token()
        path = (
            f"{self.api_root}/apps/{quote(self.config.base_token, safe='')}"
            f"/tables/{quote(self.config.ideas_table_id, safe='')}/records?page_size=100"
        )
        response = self._get(path, token=token)
        try:
            items = response["data"].get("items", [])
        except (KeyError, TypeError) as error:
            raise RuntimeError("飞书未返回灵感记录列表。") from error
        ideas = [self._idea_summary(item) for item in items]
        return [idea for idea in ideas if statuses is None or idea.status in statuses]

    def resolve_idea(self, query: str) -> IdeaSummary:
        query = query.strip()
        matches = [
            idea
            for idea in self.list_ideas()
            if idea.record_id == query or query.lower() in idea.title.lower()
        ]
        if not matches:
            raise LookupError("没有找到对应灵感。先回复“待审核”查看编号。")
        if len(matches) > 1:
            options = "；".join(f"{idea.title}（{idea.record_id}）" for idea in matches[:5])
            raise LookupError("找到多条相似灵感，请使用记录编号：" + options)
        return matches[0]

    def get_idea_detail(self, record_id: str) -> IdeaDetail:
        record = self._get_record(self.config.ideas_table_id, record_id)
        fields = record.get("fields", {})
        return IdeaDetail(
            record_id=record_id,
            title=self._field_text(fields.get("灵感名称")) or "未命名灵感",
            ai_assessment=self._field_text(fields.get("AI 初评")),
            risks=self._field_text(fields.get("主要风险")),
            audit_conclusion=self._field_text(fields.get("审核结论")),
            raw_description=self._field_text(fields.get("原始描述")),
            raw_material_link=self._field_text(fields.get("原始材料链接")),
            research_analysis=self._field_text(fields.get("方案分析")),
            source=self._field_text(fields.get("来源")),
        )

    def defer_idea(self, idea: str, assessment: OpportunityAssessment) -> str:
        return self._create_record(
            self.config.ideas_table_id,
            self.idea_fields(idea, assessment, status="待审核"),
        )

    def approve_and_create_project(self, idea: str, assessment: OpportunityAssessment) -> tuple[str, str]:
        project_record_id = self._create_record(
            self.config.projects_table_id,
            self.project_fields(assessment),
        )
        idea_record_id = self._create_record(
            self.config.ideas_table_id,
            self.idea_fields(
                idea,
                assessment,
                status="已立项",
                project_record_id=project_record_id,
            ),
        )
        return idea_record_id, project_record_id

    def create_project_from_existing_idea(self, record_id: str) -> str:
        idea = self._get_record(self.config.ideas_table_id, record_id)
        fields = idea.get("fields", {})
        project_record_id = self._create_record(
            self.config.projects_table_id,
            {
                "项目名称": str(fields.get("灵感名称", "未命名项目")),
                "阶段": "开发中",
                "项目简介": str(fields.get("AI 初评", fields.get("原始描述", ""))),
                "当前目标": "补充 PRD，明确首个验证步骤",
                "主要风险": str(fields.get("主要风险", "")),
            },
        )
        self._update_record(
            self.config.ideas_table_id,
            record_id,
            {
                "状态": "已立项",
                "审核结论": "已立项并转入项目库",
                "关联项目": [project_record_id],
            },
        )
        return project_record_id

    @staticmethod
    def idea_fields(
        idea: str,
        assessment: OpportunityAssessment,
        *,
        status: str,
        project_record_id: str | None = None,
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "灵感名称": assessment.title,
            "原始描述": idea,
            "状态": status,
            "AI 初评": (
                f"目标用户：{assessment.target_users}\n"
                f"核心问题：{assessment.problem}\n"
                f"最小 MVP：{'；'.join(assessment.mvp)}"
            ),
            "建议": assessment.recommendation,
            "主要风险": "；".join(assessment.risks),
        }
        if project_record_id:
            fields["关联项目"] = [project_record_id]
        return fields

    @staticmethod
    def project_fields(assessment: OpportunityAssessment) -> dict[str, Any]:
        return {
            "项目名称": assessment.title,
            "阶段": "开发中",
            "项目简介": assessment.problem,
            "当前目标": assessment.mvp[0],
            "主要风险": "；".join(assessment.risks),
        }

    def _create_record(self, table_id: str, fields: dict[str, Any]) -> str:
        token = self._tenant_access_token()
        path = (
            f"{self.api_root}/apps/{quote(self.config.base_token, safe='')}"
            f"/tables/{quote(table_id, safe='')}/records"
        )
        response = self._post(path, {"fields": fields}, token=token)
        try:
            return str(response["data"]["record"]["record_id"])
        except (KeyError, TypeError) as error:
            raise RuntimeError("飞书未返回新记录 ID。") from error

    def _update_record(self, table_id: str, record_id: str, fields: dict[str, Any]) -> None:
        token = self._tenant_access_token()
        path = (
            f"{self.api_root}/apps/{quote(self.config.base_token, safe='')}"
            f"/tables/{quote(table_id, safe='')}/records/{quote(record_id, safe='')}"
        )
        self._put(path, {"fields": fields}, token=token)

    def _get_record(self, table_id: str, record_id: str) -> dict[str, Any]:
        token = self._tenant_access_token()
        path = (
            f"{self.api_root}/apps/{quote(self.config.base_token, safe='')}"
            f"/tables/{quote(table_id, safe='')}/records/{quote(record_id, safe='')}"
        )
        response = self._get(path, token=token)
        try:
            return dict(response["data"]["record"])
        except (KeyError, TypeError) as error:
            raise RuntimeError("飞书未返回灵感记录。") from error

    @staticmethod
    def _idea_summary(item: dict[str, Any]) -> IdeaSummary:
        fields = item.get("fields", {})
        return IdeaSummary(
            record_id=str(item.get("record_id", "")),
            title=str(fields.get("灵感名称", "未命名灵感")),
            status=str(fields.get("状态", "")),
            recommendation=str(fields.get("建议", "")),
            source=str(fields.get("来源", "")),
        )

    @staticmethod
    def _field_text(value: Any) -> str:
        """Render common Base field values without leaking Python structures to chat."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            return "；".join(FeishuIncubatorAdapter._field_text(item) for item in value if item)
        if isinstance(value, dict):
            for key in ("link", "url", "text", "name"):
                if value.get(key):
                    return str(value[key]).strip()
            return ""
        return str(value).strip()

    @staticmethod
    def render_research_analysis(idea: IdeaDetail, plan: ResearchPlan) -> str:
        return (
            "项目背景：\n"
            f"{idea.raw_description or '原始描述未填写。'}\n\n"
            "目标用户与使用场景：\n"
            f"{plan.user_and_scenario}\n\n"
            "竞品与现有替代方案：\n• "
            + "\n• ".join(plan.alternatives)
            + "\n\n待验证假设：\n• "
            + "\n• ".join(plan.validation_hypotheses)
            + "\n\nMVP 边界：\n"
            + plan.mvp_boundary
            + "\n\n下一步调研任务：\n• "
            + "\n• ".join(plan.research_tasks)
            + "\n\n风险与证据说明：\n"
            + "已知风险："
            + (idea.risks or "未填写")
            + "\n"
            + plan.evidence_notes
        )

    def _tenant_access_token(self) -> str:
        response = self._post(
            self.token_endpoint,
            {"app_id": self.config.app_id, "app_secret": self.config.app_secret},
        )
        try:
            return str(response["tenant_access_token"])
        except (KeyError, TypeError) as error:
            raise RuntimeError("无法获取飞书应用访问令牌。") from error

    def send_text_message(self, chat_id: str, text: str) -> str:
        """Send a plain-text reply as the application bot."""
        token = self._tenant_access_token()
        path = "https://open.feishu.cn/open-apis/im/v1/messages?receive_id_type=chat_id"
        response = self._post(
            path,
            {
                "receive_id": chat_id,
                "msg_type": "text",
                "content": json.dumps({"text": text}, ensure_ascii=False),
            },
            token=token,
        )
        try:
            return str(response["data"]["message_id"])
        except (KeyError, TypeError) as error:
            raise RuntimeError("飞书未返回已发送消息的 ID。") from error

    @staticmethod
    def _post(url: str, body: dict[str, Any], token: str | None = None) -> dict[str, Any]:
        return FeishuIncubatorAdapter._request("POST", url, body, token)

    @staticmethod
    def _put(url: str, body: dict[str, Any], token: str | None = None) -> dict[str, Any]:
        return FeishuIncubatorAdapter._request("PUT", url, body, token)

    @staticmethod
    def _get(url: str, token: str | None = None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(url, headers=headers, method="GET")
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"飞书请求失败：HTTP {error.code}。{detail}") from error
        except URLError as error:
            raise RuntimeError(f"无法连接飞书：{error.reason}") from error
        if payload.get("code", 0) != 0:
            raise RuntimeError(f"飞书请求失败：{payload.get('msg', '未知错误')}。")
        return payload

    @staticmethod
    def _request(
        method: str, url: str, body: dict[str, Any], token: str | None = None
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method=method,
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            if "99991672" in detail:
                raise RuntimeError(
                    "飞书应用还没有写入多维表格的权限。请打开报错中的飞书授权链接，"
                    "在开发者后台申请并开通 `base:record:create`（或 `bitable:app`）后重试。"
                ) from error
            raise RuntimeError(f"飞书请求失败：HTTP {error.code}。{detail}") from error
        except URLError as error:
            raise RuntimeError(f"无法连接飞书：{error.reason}") from error
        if payload.get("code", 0) != 0:
            raise RuntimeError(f"飞书请求失败：{payload.get('msg', '未知错误')}。")
        return payload
