from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..config import load_local_env


@dataclass(frozen=True)
class OpportunityAssessment:
    title: str
    target_users: str
    problem: str
    mvp: list[str]
    risks: list[str]
    recommendation: str


@dataclass(frozen=True)
class ResearchPlan:
    """A validation-oriented plan generated only after explicit user approval."""

    user_and_scenario: str
    alternatives: list[str]
    validation_hypotheses: list[str]
    mvp_boundary: str
    research_tasks: list[str]
    evidence_notes: str


class OpportunityAnalyst(Protocol):
    def assess(self, idea: str) -> OpportunityAssessment: ...

    def create_research_plan(
        self, *, title: str, raw_description: str, ai_assessment: str, risks: str
    ) -> ResearchPlan: ...


class DeepSeekOpportunityAnalyst:
    """Minimal, stdlib-only DeepSeek client, isolated from Feishu integration."""

    endpoint = "https://api.deepseek.com/chat/completions"

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        load_local_env()
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
        if not self.api_key:
            raise ValueError("缺少 DEEPSEEK_API_KEY；请只在本机环境变量中配置它。")

    def assess(self, idea: str) -> OpportunityAssessment:
        prompt = f"""你是个人 FDE 项目孵化助手。评估以下项目灵感，并只返回合法 JSON。
不要把未验证的效果写成事实，不要承诺收入、转化率或自动化结果。

灵感：{idea}

JSON 必须严格包含：title(string), target_users(string), problem(string),
mvp(array of 3-5 strings), risks(array of 2-5 strings),
recommendation(one of 立项, 暂缓, 放弃)。"""
        result = self._request_json(prompt)
        try:
            recommendation = result["recommendation"]
            if recommendation not in {"立项", "暂缓", "放弃"}:
                raise ValueError("recommendation 不合法")
            return OpportunityAssessment(
                title=str(result["title"]),
                target_users=str(result["target_users"]),
                problem=str(result["problem"]),
                mvp=[str(item) for item in result["mvp"]],
                risks=[str(item) for item in result["risks"]],
                recommendation=recommendation,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("DeepSeek 返回的数据不符合立项建议结构。") from error

    def create_research_plan(
        self, *, title: str, raw_description: str, ai_assessment: str, risks: str
    ) -> ResearchPlan:
        prompt = f"""你是个人 FDE 项目孵化助手。用户已明确选择“研究”以下项目。
请生成用于验证项目可行性的方案分析文档内容，并只返回合法 JSON。

项目名称：{title}
原始描述：{raw_description or '未填写'}
已有 AI 初评：{ai_assessment or '未填写'}
已知风险：{risks or '未填写'}

要求：
- 这是研究计划，不是 PRD，不要把假设、预期效果或 KPI 写成既成事实。
- 不要编造真实竞品、客户、采访结果或数据；不确定时说明需要调研。
- MVP 要明确第一阶段做什么、不做什么，以及如何确认最小闭环跑通。

JSON 必须严格包含：user_and_scenario(string), alternatives(array of 2-5 strings),
validation_hypotheses(array of 3-5 strings), mvp_boundary(string),
research_tasks(array of 3-6 strings), evidence_notes(string)。"""
        result = self._request_json(prompt)
        try:
            return ResearchPlan(
                user_and_scenario=str(result["user_and_scenario"]),
                alternatives=[str(item) for item in result["alternatives"]],
                validation_hypotheses=[str(item) for item in result["validation_hypotheses"]],
                mvp_boundary=str(result["mvp_boundary"]),
                research_tasks=[str(item) for item in result["research_tasks"]],
                evidence_notes=str(result["evidence_notes"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("DeepSeek 返回的方案分析结构不符合要求。") from error

    def _request_json(self, prompt: str) -> dict:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "输出中文 JSON，不要 Markdown。"},
                    {"role": "user", "content": prompt},
                ],
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
                "stream": False,
            }
        ).encode("utf-8")
        request = Request(
            self.endpoint,
            data=body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=45) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return json.loads(payload["choices"][0]["message"]["content"])
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"DeepSeek 请求失败：HTTP {error.code}。{detail}") from error
        except URLError as error:
            raise RuntimeError(f"无法连接 DeepSeek：{error.reason}") from error
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError("DeepSeek 返回的数据不是合法 JSON。") from error
