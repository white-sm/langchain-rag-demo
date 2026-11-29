"""D5：用 LangChain 1.x 的 create_agent 重写同一个 Agent。

对比的对象是 langchain-rag/agent.py（手写循环）。

重点看三个地方：
    1. @tool 装饰器 —— 函数签名 + docstring 自动变成 JSON Schema
    2. create_agent() —— 那个 while 循环、tool_calls 解析、结果回填，全被框架吃了
    3. recursion_limit —— 框架版的 max_rounds 在哪设

运行：
    cd C:\\Users\\20683\\Documents\\deepseek-harness\\default-workspace\\langchain-rag
    D:\\softwares\\anaconda3\\envs\\lcrag\\python.exe framework\\agent_langchain.py
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from rag import retrieve

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE, ".env"))


# =====================================================================
# 关键对比点 1：@tool 装饰器
#
# 手写版你要自己写一段 JSON Schema：
#     {"type": "function", "function": {"name": ..., "description": ...,
#      "parameters": {...}}}
#
# 框架版不用。它从【函数名】拿 name，从【docstring】拿 description，
# 从【类型注解】拿 parameters 的 JSON Schema。
# 所以：docstring 写得烂 = 模型不会选这个工具。
# =====================================================================
@tool
def search_knowledge(query: str) -> str:
    """检索公司内部知识库，回答关于公司业务、服务、规模、行业术语的问题时使用。
    参数 query 是检索关键词或一句话描述，例如「海外临床试验服务范围」。"""
    kept, _ = retrieve(query)
    if not kept:
        return json.dumps(
            {"results": [], "note": "知识库中没有找到相关内容，请不要编造"},
            ensure_ascii=False,
        )
    return json.dumps(
        {
            "results": [
                {
                    "index": i,
                    "source": d.metadata.get("source"),
                    "score": round(s, 3),
                    "text": d.page_content.strip()[:300],
                }
                for i, (d, s) in enumerate(kept, 1)
            ]
        },
        ensure_ascii=False,
    )


@tool
def calculate(expression: str) -> str:
    """计算数学表达式，支持 + - * / ** 和括号。需要精确算数时使用。
    参数 expression 例如 2026**12 或 (18-7)*3。"""
    if not re.match(r"^[\d\s\+\-\*/%\(\)\.\*]+$", expression):
        return json.dumps({"error": "表达式含不允许的字符"}, ensure_ascii=False)
    try:
        value = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
        return json.dumps({"expression": expression, "result": value}, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


# =====================================================================
# 关键对比点 2：create_agent
#
# 手写版 agent.py 里那个 for round_no in range(...) 循环、
# 解析 msg.tool_calls、执行、append tool 消息 —— 这里一行都不用写。
# =====================================================================
def build_agent():
    llm = ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0.3,
    )
    # 关键对比点 3：框架有自己的默认提示词。不显式传 system_prompt 的话，
    # 「必须先检索」这类约束会丢失 —— 实测模型会跳过工具直接回答。
    return create_agent(
        model=llm,
        tools=[search_knowledge, calculate],
        system_prompt=(
            "你是企业知识库助手。"
            "涉及公司业务、服务、规模、行业术语的问题，必须先调用 search_knowledge 检索，"
            "不要凭你自己的知识回答。"
            "如果检索结果为空，如实告诉用户知识库中没有相关资料，绝不允许编造。"
            "需要精确计算时调用 calculate。回答简洁，不要使用 Markdown 加粗语法。"
        ),
    )


def ask(agent, question: str, limit: int = 12) -> str:
    print("\n" + "=" * 70)
    print(f"问题：{question}")
    print("=" * 70)

    # 关键对比点 3：max_rounds 在这里叫 recursion_limit
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": limit},
    )

    # 框架会把整段对话（含工具调用记录）都还给你
    for msg in result["messages"]:
        kind = msg.__class__.__name__
        if kind == "HumanMessage":
            continue
        if kind == "AIMessage":
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  → 调用 {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})")
            elif msg.content:
                print(f"  ← 回答 {msg.content}")
        elif kind == "ToolMessage":
            text = str(msg.content)
            print(f"    结果 {text[:160]}{'…' if len(text) > 160 else ''}")

    return result["messages"][-1].content


def main() -> None:
    agent = build_agent()

    ask(agent, "希毅医学主要做什么业务")
    ask(agent, "帮我算一下 2026 的 12 次方")
    ask(agent, "你们公司食堂几点开饭")
    ask(agent, "希毅医学的海外团队有多少人？如果每人每年成本 30 万元，一年成本是多少？")


if __name__ == "__main__":
    main()
