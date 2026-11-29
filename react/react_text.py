"""D4-a：经典 ReAct（纯文本解析，不用 tools API）。

════════════════════════════════════════════════════════════════
这是 2022 年 ReAct 论文的做法，比 function calling 更早：

  模型输出一段文本：
      Thought: 我需要先查一下公司人数
      Action: search_knowledge
      Action Input: 海外团队人数

  你用【正则表达式】把它抠出来 → 执行 → 把结果拼回对话
      Observation: {"results": [...]}

  然后让模型继续，直到它输出：
      Final Answer: 海外团队超过 100 人

  这就是 ReAct = Reasoning（Thought）+ Acting（Action）。

  今天用 function calling 是因为：
    · 模型直接返回结构化 JSON，不用正则抠
    · 不会因为模型多写一句话就解析失败
    · 参数是 schema 校验过的

  但 ReAct 的思路（思考 → 行动 → 观察 → 再思考）没有变，
  今天的 Agent 循环就是它。
════════════════════════════════════════════════════════════════

运行：
    cd C:\\Users\\20683\\Documents\\deepseek-harness\\default-workspace\\langchain-rag
    D:\\softwares\\anaconda3\\envs\\lcrag\\python.exe react\\react_text.py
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


# ---------------------------------------------------------------------
# 工具：和之前一样，但这次模型看不到 schema，只能从提示词里知道它们
# ---------------------------------------------------------------------
def get_current_time() -> dict:
    from datetime import datetime
    return {"now": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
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


TOOLS = {"search_knowledge": search_knowledge, "calculate": calculate,"get_current_time": get_current_time,}

TOOL_DOC = """你可以使用以下工具：

1. search_knowledge(query)
   检索公司知识库。query 是检索词，例如「海外团队人数」。
2. calculate(expression)
   计算数学表达式，例如 100*30。
3. get_current_time()
   获取当前日期和时间。这个工具没有参数，Action Input 写「无」。
回答格式必须严格遵守：

Thought: 你的思考过程
Action: 工具名（search_knowledge 或 calculate）
Action Input: 工具的输入（一行纯文本）

收到 Observation 后继续下一轮。当你已经能回答时，输出：

Thought: 我已经有足够信息
Final Answer: 你的最终回答
"""

# 解析模型输出用的正则 —— 这就是 ReAct 最脆的地方
ACTION_RE = re.compile(r"Action\s*:\s*([A-Za-z_]\w*)\s*\n+\s*Action\s*Input\s*:\s*(.+)", re.S)
FINAL_RE = re.compile(r"Final\s*Answer\s*:\s*(.+)", re.S)


def run_tool(name: str, arg: str) -> str:
    fn = TOOLS.get(name)
    if fn is None:
        return json.dumps({"error": f"未知工具 {name}"}, ensure_ascii=False)

    arg = arg.strip()
    try:
        # ★ 无参数工具：模型会写「无」「none」之类，不能当参数传进去
        if name == "get_current_time" or arg in ("", "无", "none", "None", "N/A", "n/a"):
            return json.dumps(fn(), ensure_ascii=False)  # ← 注意括号是空的

        return json.dumps(fn(arg), ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


def react(question: str, max_steps: int = 6) -> None:
    # 整个对话就是一个不断变长的文本
    transcript = f"{TOOL_DOC}\n\nQuestion: {question}\n"

    print("=" * 70)
    print(f"问题：{question}")
    print("=" * 70)

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": transcript}],
            temperature=0,          # ReAct 必须低温，否则格式容易跑偏
            # 必须加 stop：否则模型会替你把 Observation 也写出来，
            # 工具就白跑了。删掉这行的后果，我在下面第 0 步的守卫里演示了。
            stop=["Observation:"],
        )
        output = (resp.choices[0].message.content or "").strip()

        print(f"\n──── 第 {step} 步 · 模型输出 ────")
        print(output)

        # 0) 【守卫】检查模型有没有自己编 Observation
        #    即使 stop=["Observation:"] 加回来了，标点变体（全角冒号、多余空格）
        #    仍可能让 stop 失效。一旦失效，模型会把工具结果也一起编出来，
        #    而代码以为工具真的执行过了 —— 这是 ReAct 最危险的失败模式。
        if re.search(r"Observation\s*[:：]", output):
            print("\n" + "!" * 70)
            print("  [!!] 模型自己生成了 Observation —— 工具没有真正执行！")
            print("  → 它在心算或编造，答案不可信，也没有可追溯的执行记录。")
            print("  → 修复：① 把 stop=[\"Observation:\"] 加回来")
            print("          ② 保留这道检查作为第二道防线")
            print("          ③ 根本解法是 function calling（Observation 由代码构造，")
            print("             模型物理上无法伪造）")
            print("!" * 70)
            return

        # 1) 再看有没有 Final Answer
        final = FINAL_RE.search(output)
        if final:
            print("\n" + "=" * 70)
            print("最终答案：", final.group(1).strip())
            print("=" * 70)
            return

        # 2) 没有的话，得抠出 Action
        action = ACTION_RE.search(output)
        if not action:
            print("\n[!!] 解析失败：模型没有按格式输出 Action")
            print("     这就是 ReAct 的脆弱之处 —— 正则对不上就断了")
            print("     今天的 function calling 没有这个问题")
            return

        tool_name = action.group(1).strip()
        tool_input = action.group(2).strip().split("\n")[0]  # 只取第一行
        print(f"\n──── 第 {step} 步 · 本地执行 ────")
        print(f"  工具：{tool_name}")
        print(f"  输入：{tool_input}")

        observation = run_tool(tool_name, tool_input)
        print(f"  观察：{observation[:200]}")

        # 3) 把这次的动作和结果拼回对话，继续
        transcript += f"\n{output}\nObservation: {observation}\n"

    print("\n[警告] 超过最大步数")


def main() -> None:
    # 这个问题需要两步：先查人数，再算成本
    react("希毅医学的海外团队有多少人？如果每人每年成本 30 万元，这个团队一年的人力成本是多少？")
    print()
    react("今天几号？")


if __name__ == "__main__":
    main()
