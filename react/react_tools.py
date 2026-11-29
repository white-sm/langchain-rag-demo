"""D4-b：同样的任务，用 function calling 实现。

和 react_text.py 对比着看，你会发现：
    · 没有正则表达式了
    · 没有 stop 序列了（不需要阻止模型继续写）
    · 温度可以不是 0（格式不会再跑偏）
    · 参数是 JSON 对象，不是"一行纯文本"

运行：
    cd C:\\Users\\20683\\Documents\\deepseek-harness\\default-workspace\\langchain-rag
    D:\\softwares\\anaconda3\\envs\\lcrag\\python.exe react\\react_tools.py
"""
from __future__ import annotations

import json
import os
import re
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


def search_knowledge(query: str) -> dict:
    kept, _ = retrieve(query)
    if not kept:
        return {"results": [], "note": "知识库中没有找到相关内容"}
    return {
        "results": [
            {"index": i, "source": d.metadata.get("source"), "text": d.page_content.strip()[:300]}
            for i, (d, _s) in enumerate(kept, 1)
        ]
    }


def calculate(expression: str) -> dict:
    if not re.match(r"^[\d\s\+\-\*/%\(\)\.\*]+$", expression):
        return {"error": "表达式含不允许的字符"}
    try:
        return {"expression": expression, "result": eval(expression, {"__builtins__": {}}, {})}  # noqa: S307
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


REGISTRY = {"search_knowledge": search_knowledge, "calculate": calculate}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "检索公司知识库，回答关于公司业务、规模、服务的问题时使用",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "检索关键词"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "如 100*30"}},
                "required": ["expression"],
            },
        },
    },
]


def chat(question: str, max_steps: int = 6) -> None:
    messages = [
        {"role": "system", "content": "你是企业知识库助手。需要公司信息时调用 search_knowledge，"
                                      "需要算数时调用 calculate。"},
        {"role": "user", "content": question},
    ]
    print("=" * 70)
    print(f"问题：{question}")
    print("=" * 70)

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.7,     # 注意：这里用 0.7 也不会出格式问题
        )
        choice = resp.choices[0]
        msg = choice.message
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments}}
                    for c in (msg.tool_calls or [])
                ],
            }
        )

        if choice.finish_reason != "tool_calls" or not msg.tool_calls:
            print(f"\n──── 第 {step} 步 · 最终答案 ────")
            print(msg.content)
            return

        print(f"\n──── 第 {step} 步 · 调用 {len(msg.tool_calls)} 个工具 ────")
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments) if call.function.arguments else {}
            print(f"  → {call.function.name}({json.dumps(args, ensure_ascii=False)})")
            out = json.dumps(REGISTRY[call.function.name](**args), ensure_ascii=False)
            print(f"  ← {out[:200]}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": out})

    print("\n[警告] 超过最大步数")


def main() -> None:
    chat("希毅医学的海外团队有多少人？如果每人每年成本 30 万元，这个团队一年的人力成本是多少？")
    print()
    chat("今天几号？")


if __name__ == "__main__":
    main()
