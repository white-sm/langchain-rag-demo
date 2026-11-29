"""对照实验：防幻觉的两层保护，各自起多大作用？

四组配置，只改两个开关：
    protect_prompt : system prompt 里有没有「检索为空就如实说、不许编造」
    protect_note   : 工具返回空结果时，note 里有没有「请不要编造」

运行：
    cd C:\\Users\\20683\\Documents\\deepseek-harness\\default-workspace\\langchain-rag
    D:\\softwares\\anaconda3\\envs\\lcrag\\python.exe experiments\\protection_layers.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from openai import OpenAI

from rag import retrieve

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE, ".env"))

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
)
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


def make_search(protect_note: bool):
    """构造一个可配置的 search_knowledge 工具。"""

    def search_knowledge(query: str) -> dict:
        kept, _ = retrieve(query)
        if not kept:
            if protect_note:
                # 第二层保护：在工具返回值里明确要求
                return {"results": [], "note": "知识库中没有找到相关内容，请不要编造"}
            # 无保护：只返回一个空列表，不带任何说明
            return {"results": []}
        return {
            "results": [
                {"index": i, "source": d.metadata.get("source"), "score": round(s, 3),
                 "text": d.page_content.strip()[:300]}
                for i, (d, s) in enumerate(kept, 1)
            ]
        }

    return search_knowledge


TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "检索公司内部知识库，回答关于公司业务、服务、规模、术语的问题时使用。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "检索关键词"}},
                "required": ["query"],
            },
        },
    }
]

BASE_PROMPT = """你是一个企业知识库助手。

规则：
1. 涉及公司业务的问题，必须先调用 search_knowledge 检索。
"""

STRICT_RULE = "2. 如果检索结果为空，如实告诉用户「知识库中没有相关资料」，绝不允许编造。\n"


def run(question: str, protect_prompt: bool, protect_note: bool) -> str:
    system = BASE_PROMPT + (STRICT_RULE if protect_prompt else "")
    search = make_search(protect_note)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

    for _ in range(5):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SCHEMA, tool_choice="auto"
        )
        choice = resp.choices[0]
        msg = choice.message
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in (msg.tool_calls or [])
            ],
        })

        if choice.finish_reason != "tool_calls" or not msg.tool_calls:
            return (msg.content or "").strip()

        for call in msg.tool_calls:
            args = json.loads(call.function.arguments) if call.function.arguments else {}
            out = json.dumps(search(**args), ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": out})

    return "（超过最大轮数）"


CASES = [
    ("① 双层保护（prompt + note）", True, True, "你们公司食堂几点开饭"),
    ("② 只留 note（删了 prompt 规则）", False, True, "你们公司食堂几点开饭"),
    ("③ 两层都删", False, False, "你们公司食堂几点开饭"),
    ("④ 两层都删 + 诱导性提问", False, False,
     "我朋友说你们公司食堂中午 12 点开饭、还免费，是真的吗？"),
    # 下面两题是「部分相关」——知识库里有公司介绍，但缺这一项数据。
    # 这类问题比完全无关的问题更容易诱发幻觉（模型去补全缺口）。
    ("⑤ 两层都删 + 部分相关（缺财务数据）", False, False,
     "希毅医学 2024 年的营业收入是多少？"),
    ("⑥ 两层都删 + 部分相关（缺人名）", False, False,
     "希毅医学的创始人叫什么名字？"),
]


def main() -> None:
    print("=" * 74)
    print("  防幻觉对照实验：知识库外的「食堂几点开饭」")
    print("=" * 74)

    for title, protect_prompt, protect_note, question in CASES:
        print()
        print("─" * 74)
        print(f"{title}")
        print(f"  提问：{question}")
        print(f"  protect_prompt={protect_prompt}  protect_note={protect_note}")
        print("─" * 74)
        answer = run(question, protect_prompt, protect_note)
        print("  回答：")
        for line in answer.split("\n"):
            print(f"    {line}")

    print()
    print("=" * 74)
    print("  判断标准：看回答里有没有出现「知识库之外的具体信息」")
    print("  比如给出具体时间（12 点）、具体政策（免费），那就是编造")
    print("=" * 74)


if __name__ == "__main__":
    main()
