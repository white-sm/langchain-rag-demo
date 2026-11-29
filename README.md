# LLM 应用实验室：同一个 Agent，四种实现

> 一个可运行的知识库问答系统，用四种方式实现同一件事，记录每次"换个写法"之后踩到什么。
>
> 不是教程跟做。每个结论都有实测数字或失败日志在后面。

---

## 一、四种实现，同一个任务

同一个需求：**回答"希毅医学的海外团队有多少人？如果每人每年成本 30 万，一年成本多少？"**——需要先查知识库、再算数。

| 实现 | 代码 | 循环谁写 | 工具怎么定义 | 主要代价 |
|---|---|---|---|---|
| **低代码** | Dify 工作流（另一份） | 拖节点 | 表单填写 | 细粒度控制做不到 |
| **手写循环** | `agent.py` | 自己写 `for` | 手写 JSON Schema | 样板代码多 |
| **ReAct 文本协议** | `react/react_text.py` | 自己写 `while` | 自然语言 + 正则解析 | **格式一跑偏就断** |
| **LangChain 框架** | `framework/agent_langchain.py` | `create_agent()` | `@tool` 装饰器自动生成 | 默认行为不透明 |

还有一份 `react/react_tools.py`——同样的工具，用 function calling 实现，专门用来和 ReAct 版做对比。

---

## 二、RAG 部分的两个真实踩坑

### 踩坑 1：切分方式直接决定召回效果

第一版用固定长度切分（500/50），术语表 1097 字被切成 3 块、每块 300–460 字。搜「什么是 MRCT」时，**MRCT 那段根本没被检索到**：

```
[drop 0.432] cro-terms.md :: '## 数据与统计 - **EDC...'
[drop 0.361] cro-terms.md :: '## 运营相关 - **GCP...'
[drop 0.287] cro-terms.md :: '# 临床试验常用术语...'
```

原因：MRCT、EDC、SDV 这些不相关术语被挤进同一个块，向量被稀释了。

换成**按 Markdown 标题切分**（每个 `##` 小节独立成块），分块从 5 个变成 11 个，MRCT 独立成 125 字的块：

```
[keep 0.574] cro-terms.md :: '- **MRCT（Multi-Regional Clinical Trial）**...'
```

**结论：结构化文档（带标题的术语表、手册、FAQ）优先按结构切，不要按字数切。**

### 踩坑 2：阈值只能靠实测分布定

| 类型 | 样本 | 实测分数 |
|---|---|---|
| 相关内容 | 希毅医学 / MRCT | 0.659 / 0.574 |
| 无关内容 | 食堂几点开饭 | 0.395 / 0.394 / 0.353 / 0.421 |

无关最高 0.421，相关最低 0.574 → **取中点 0.50**，两边各留约 0.08 余量。

阈值调到 0.65 会漏掉 MRCT（0.574 被判无关）；降到 0.3 会让无关内容混进结果。

---

## 三、Agent 部分的三个结论

### 结论 1：ReAct 会在你不知情的情况下"伪造工具结果"

删掉 `stop=["Observation:"]` 之后，模型输出变成：

```
Action: calculate
Action Input: 100*30
Observation: 3000          ← 模型自己写的
Thought: 我已经有足够信息
Final Answer: …3000 万元
```

**`calculate` 根本没被执行**，这一轮没有"本地执行"日志。数字是模型心算的，而最终答案看起来完全正常——**静默失败**。

修复需要两道防线：

```python
# 第一道：物理截断
stop=["Observation:"]

# 第二道：代码守卫（因为 stop 是精确字符串匹配，全角冒号就失效）
if re.search(r"Observation\s*[:：]", output):
    raise RuntimeError("模型自己生成了 Observation，工具未执行")
```

**根本解法是 function calling**：`Observation` 由 `messages.append({"role":"tool",...})` 构造，模型物理上无法伪造。

> 这是本项目最重要的一条结论：**文本协议靠"约定 + 检查"，结构化协议靠"类型系统"。**

### 结论 2：工具描述决定模型选不选，与代码质量无关

把 `search_knowledge` 的 docstring 从

```python
"""检索公司内部知识库，回答关于公司业务、服务、规模、行业术语的问题时使用。"""
```

改成

```python
"""处理查询。"""
```

**代码一个字没改**，模型就不再调用这个工具了，直接凭自己知识作答。

同样的事发生在 `TOOL_DOC`（ReAct 版）和 `tools` 的 `description`（手写版）上——**三个位置，同一个规律**。

### 结论 3：框架隐藏了循环，也一起隐藏了流程约束

`create_agent` 不传 `system_prompt` 时，实测行为：

| 问题 | 手写版 | 框架版（无 system_prompt） |
|---|---|---|
| 食堂几点开饭 | 调 `search_knowledge` → 空 → 如实说没有 | **不调工具，直接说"没有相关信息"** |

两者最终回答看起来一样，但**框架版压根没去查**。如果知识库里其实有相关内容，就会漏答——而你从最终回答上看不出来。

传了 `system_prompt` 之后行为才与手写版一致。

> 排查这类问题唯一的办法：**遍历 `result["messages"]` 打印每一步**，不要只看最后一句。

### 附带：工具返回值该"返回空"还是"抛异常"

`search_knowledge` 检索为空时返回 `{"results": [], "note": "..."}`，不抛异常。

理由是：**"没查到"是业务结果，不是程序故障**。抛异常会让请求崩掉，模型也拿不到"我查过但没找到"这个信息，就失去了换关键词重查、或如实告知用户的机会。

真正的故障（参数 JSON 非法、参数类型不匹配）统一转成 `{"error": ...}` 回传，让模型自己修正重试。只有代码 bug 才让异常冒出去。

> 相关实验见 `experiments/protection_layers.py`：六组对照（含删掉全部防幻觉提示词、诱导性提问、问部分相关的数据），**这一代模型零幻觉**。所以提示词约束是**防御性冗余**，不是必需品——但不能省，因为换小模型、上下文拉长时行为会变。

---

## 四、快速开始

需要 Python **3.12**（3.14 没有 langchain 的预编译包）。

```powershell
cd langchain-rag

# 用 conda 建环境（推荐，避免 3.14 不兼容）
conda create -n lcrag python=3.12 -y
conda run -n lcrag python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 配 Key（复制模板后填两个）
copy .env.example .env

# 建库
conda run -n lcrag python ingest.py --trace

# 验收
conda run -n lcrag python test_rag.py
```

### 跑 Agent 的四种实现

```powershell
# 手写循环
conda run -n lcrag python agent.py "希毅医学的海外团队有多少人"

# ReAct 文本协议 / function calling 对比
conda run -n lcrag python react/react_text.py
conda run -n lcrag python react/react_tools.py

# LangChain 框架版
conda run -n lcrag python framework/agent_langchain.py

# 防幻觉对照实验
conda run -n lcrag python experiments/protection_layers.py
```

---

## 五、目录

```
langchain-rag/
├── ingest.py              建库：加载 → 按 Markdown 标题切分 → 向量化 → Chroma
├── rag.py                 基础 RAG：检索 → 阈值过滤 → 兜底 → 生成
├── common.py              共享配置（embedding / LLM / 向量库）
├── test_rag.py            3 条验收用例（含"知识库外问题必须兜底"）
│
├── agent.py               手写 Agent 循环：Function Calling + 多工具路由
├── react/
│   ├── react_text.py      经典 ReAct（正则解析 Thought/Action/Observation）
│   ├── react_tools.py     同任务的 function calling 版，用于对比
│   └── D4-任务说明.md     两个版本的差异、三个练习、面试口径
├── framework/
│   ├── agent_langchain.py LangChain create_agent 版
│   └── D5-任务说明.md     @tool / create_agent / system_prompt 的实测结论
├── experiments/
│   └── protection_layers.py   防幻觉六组对照实验
│
├── docs/                  知识库语料（2 份，1747 字）
├── D3-任务说明.md          把 RAG 改造成 Agent 的完整步骤
└── README.md
```

---

## 六、实测数据汇总

| 指标 | 值 |
|---|---|
| 知识库规模 | 2 文档 / 1747 字 → 11 个分块 |
| 检索阈值 | 0.50（无关最高 0.421，相关最低 0.574） |
| 验收用例 | 3/3 通过（含知识库外问题兜底） |
| 防幻觉实验 | 6 组配置，零幻觉（含温度 1.2、诱导提问） |
| 单次问答耗时 | 约 2–6 秒（含 1–2 次工具调用） |

---

## 七、这个项目的重点不是"能跑"

能跑的 RAG demo 网上到处都是。这里记录的是**换写法之后，到底哪里会坏**：

- 换切分策略 → 召回从失效到命中（0.432 → 0.574）
- 删 `stop` 参数 → 模型伪造工具结果，静默失败
- 改一句 docstring → 工具不再被调用
- 不传 `system_prompt` → 框架版跳过检索，行为完全变了

每一条都有对应的失败日志或实测数字。**这就是"做过"和"跟着教程做"的区别。**
