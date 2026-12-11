from __future__ import annotations

import sys

from .adapters.feishu import FeishuIncubatorAdapter
from .providers.deepseek import DeepSeekOpportunityAnalyst


def main() -> None:
    idea = " ".join(sys.argv[1:]).strip()
    if not idea:
        raise SystemExit("用法：python -m src.incubator_assistant.incubate <项目灵感>")
    assessment = DeepSeekOpportunityAnalyst().assess(idea)
    print(f"项目名称：{assessment.title}")
    print(f"目标用户：{assessment.target_users}")
    print(f"核心问题：{assessment.problem}")
    print("MVP：\n- " + "\n- ".join(assessment.mvp))
    print("风险：\n- " + "\n- ".join(assessment.risks))
    print(f"建议：{assessment.recommendation}")
    choice = input("\n输入 i 写入灵感库、p 直接立项、或直接回车取消：").strip().lower()
    if not choice:
        print("已取消写入。")
        return
    adapter = FeishuIncubatorAdapter()
    if choice == "i":
        record_id = adapter.save_as_idea(idea, assessment)
        print(f"已写入灵感库：{record_id}")
    elif choice == "p":
        idea_id, project_id = adapter.approve_and_create_project(idea, assessment)
        print(f"已立项。灵感记录：{idea_id}；项目记录：{project_id}")
    else:
        raise SystemExit("无效操作；未写入飞书。")


if __name__ == "__main__":
    main()
