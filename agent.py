"""D3：把 RAG 变成 Agent 的一个工具。

════════════════════════════════════════════════════════════════
和上周 rag.py 的区别：

  rag.py        ：固定流程 —— 一定是「检索 → 生成」
                  用户问什么，都先检索一遍

  agent.py      ：模型自己决定 —— 要不要检索、检索什么词、要不要再试一次
                  检索不到时，它可能换个词再查，或者如实说"没有"

  这就是 Agent 和流水线的本质区别：
  流程的所有权从"代码"转移到了"模型"。
════════════════════════════════════════════════════════════════

运行：
    cd C:\\Users\\20683\\Documents\\deepseek-harness\\default-workspace\\langchain-rag
    D:\\softwares\\anaconda3\\envs\\lcrag\\python.exe agent.py "希毅医学主要做什么"
    D:\\softwares\\anaconda3\\envs\\lcrag\\python.exe agent.py "帮我算 2026 的 12 次方"
    D:\\softwares\\anaconda3\\envs\\lcrag\\python.exe agent.py "你们公司食堂几点开饭"
"""
from __future__ import annotations
from datetime import datetime

import json
import os
import re
import sys

from dotenv import load_dotenv
from openai import OpenAI

# 复用上周写好的检索逻辑 —— 这是关键：Agent 没有重写 RAG，只是调用它
from rag import retrieve

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
)
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


# =====================================================================
def get_current_time() -> dict:
    return{'now':datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
# 工具 1：知识库检索（包住上周的 retrieve）
# =====================================================================
def search_knowledge(query: str) -> dict:
    """检索公司知识库。

    注意返回值设计：
      找到 → {"results": [{index, source, score, text}, ...]}
      没找到 → {"results": [], "note": "..."}
    把"没找到"也作为正常结果返回（而不是抛异常），
    模型才能据此决定下一步 —— 这就是给它判断的依据。
    """
    kept, _dropped = retrieve(query)
    if not kept:
        return {"results": [], "note": "知识库中没有找到相关内容，请不要编造"}
    return {
        "results": [
            {
                "index": i,
                "source": doc.metadata.get("source", "未知"),
                "score": round(score, 3),
                "text": doc.page_content.strip()[:400],
            }
            for i, (doc, score) in enumerate(kept, 1)
        ]
    }


# =====================================================================
# 工具 2：计算器（演示多工具路由）
# =====================================================================
_SAFE_EXPR = re.compile(r"^[\d\s\+\-\*/%\(\)\.\*]+$")


def calculate(expression: str) -> dict:
    if not _SAFE_EXPR.match(expression):
        return {"error": "表达式包含不允许的字符"}
    try:
        # 生产环境请用 ast 白名单解析，不要直接用 eval
        value = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
        return {"expression": expression, "result": value}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"计算失败: {exc}"}


REGISTRY = {"search_knowledge": search_knowledge, "calculate": calculate, "get_current_time": get_current_time,}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "检索公司内部知识库，用于回答关于公司业务、服务、规模、术语的问题。"
                "凡是涉及公司具体信息的问题，都必须先调用它，不要凭你自己的知识回答。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词或一句话，尽量具体，例如「海外临床试验服务范围」",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式，支持 + - * / ** 和括号。需要精确算数时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "如 2026**12 或 (18-7)*3"}
                },
                "required": ["expression"],
            },
        },
    },
    {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "获取当前的日期和时间。用户问今天几号、现在几点时使用。",
        "parameters": {"type": "object", "properties": {}},
        },
    },
]

SYSTEM_PROMPT = """你是一个企业知识库助手。

规则：
1. 涉及公司业务、服务、规模、行业术语的问题，必须先调用 search_knowledge 检索，不要凭记忆回答。
2. 如果检索结果为空，如实告诉用户「知识库中没有相关资料」，绝不允许编造。
3. 需要精确计算时调用 calculate。
4. 回答简洁，不要复述问题，不要用 Markdown 加粗语法。"""


def run_tool(name: str, raw_args: str) -> str:
    """执行工具，任何异常都转成结构化错误回传，绝不让整个链路崩掉。"""
    if name not in REGISTRY:
        return json.dumps({"error": f"未知工具 {name}"}, ensure_ascii=False)
    try:
        args = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"参数不是合法 JSON: {exc}"}, ensure_ascii=False)
    try:
        return json.dumps(REGISTRY[name](**args), ensure_ascii=False)
    except TypeError as exc:
        return json.dumps({"error": f"参数不匹配: {exc}"}, ensure_ascii=False)


def chat(question: str, max_rounds: int = 6, verbose: bool = True) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    if verbose:
        print(f"\n{'=' * 66}")
        print(f"用户：{question}")
        print("=" * 66)

    for round_no in range(1, max_rounds + 1):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto"
        )
        choice = resp.choices[0]
        msg = choice.message
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": c.function.arguments,
                        },
                    }
                    for c in (msg.tool_calls or [])
                ],
            }
        )

        if choice.finish_reason != "tool_calls" or not msg.tool_calls:
            if verbose:
                print(f"\n[第 {round_no} 轮] 模型直接回答")
                print(f"\n助手：{msg.content}")
            return msg.content or ""

        if verbose:
            print(f"\n[第 {round_no} 轮] 模型要求调用 {len(msg.tool_calls)} 个工具")

        for call in msg.tool_calls:
            args = json.loads(call.function.arguments) if call.function.arguments else {}
            if verbose:
                print(f"   → 调用 {call.function.name}({json.dumps(args, ensure_ascii=False)})")
            output = run_tool(call.function.name, call.function.arguments)
            if verbose:
                preview = output if len(output) < 220 else output[:220] + "…"
                print(f"   ← 结果 {preview}")
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": output}
            )

    if verbose:
        print("[警告] 超过最大轮数")
    return ""


def main() -> None:
    if len(sys.argv) < 2:
        print('用法: python agent.py "你的问题"')
        return
    chat(sys.argv[1])


if __name__ == "__main__":
    main()
