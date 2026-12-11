"""Feishu long-connection entry point for the project-incubation assistant."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import lark_oapi as lark

from .adapters.feishu import FeishuBaseConfig, FeishuIncubatorAdapter
from .conversation import IncubatorConversation
from .providers.deepseek import DeepSeekOpportunityAnalyst

LOGGER = logging.getLogger(__name__)


class FeishuMessageBot:
    """Translate Feishu events into background conversation work.

    The SDK acknowledges each event immediately.  Analysis and writes run in a
    worker so the 3-second Feishu event deadline cannot cause duplicate events.
    """

    def __init__(self, conversation: IncubatorConversation, adapter: FeishuIncubatorAdapter) -> None:
        self._conversation = conversation
        self._adapter = adapter
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="incubator")
        self._seen_message_ids: set[str] = set()
        self._seen_lock = Lock()

    def on_message(self, data: lark.im.v1.P2ImMessageReceiveV1) -> None:
        event = data.event
        if event is None or event.message is None or event.sender is None:
            return
        message = event.message
        sender = event.sender.sender_id
        if message.message_type != "text" or not message.chat_id or not sender or not sender.open_id:
            return
        if not self._mark_new(message.message_id):
            return
        text = self._text_content(message.content)
        self._executor.submit(self._reply_in_background, sender.open_id, message.chat_id, text)

    def _reply_in_background(self, sender_id: str, chat_id: str, text: str) -> None:
        if self._conversation.is_command(text):
            try:
                reply = self._conversation.handle_command(sender_id, text)
            except Exception:
                LOGGER.exception("Unable to process a Feishu command")
                reply = "处理这条指令时出现问题，项目状态没有完成更新；请稍后重试。"
            try:
                self._adapter.send_text_message(chat_id, reply)
            except Exception:
                LOGGER.exception("Unable to send Feishu command reply")
            return
        try:
            record_id = self._conversation.capture(text)
            self._adapter.send_text_message(chat_id, "已收录到灵感库，正在进行 AI 初评。")
            reply = self._conversation.analyze(record_id, text)
        except Exception:  # Keep implementation details and secrets out of chat replies.
            LOGGER.exception("Unable to process a Feishu message")
            reply = "处理这条消息时出现问题。若已收到“已收录”提示，原始灵感仍在表格中；请稍后重试分析。"
        try:
            self._adapter.send_text_message(chat_id, reply)
        except Exception:
            LOGGER.exception("Unable to send Feishu reply")

    def _mark_new(self, message_id: str | None) -> bool:
        if not message_id:
            return True
        with self._seen_lock:
            if message_id in self._seen_message_ids:
                return False
            self._seen_message_ids.add(message_id)
            if len(self._seen_message_ids) > 1_000:
                self._seen_message_ids.clear()
            return True

    @staticmethod
    def _text_content(content: str | None) -> str:
        if not content:
            return ""
        try:
            return str(json.loads(content).get("text", ""))
        except json.JSONDecodeError:
            return content


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = FeishuBaseConfig.from_environment()
    adapter = FeishuIncubatorAdapter(config)
    conversation = IncubatorConversation(DeepSeekOpportunityAnalyst(), adapter)
    bot = FeishuMessageBot(conversation, adapter)
    handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(bot.on_message)
        .build()
    )
    print("项目孵化助手正在连接飞书；按 Ctrl+C 停止。")
    lark.ws.Client(
        config.app_id,
        config.app_secret,
        event_handler=handler,
        log_level=lark.LogLevel.WARNING,
    ).start()


if __name__ == "__main__":
    main()
