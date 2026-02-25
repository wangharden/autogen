# AssistantAgent 和 Model backend 工作流图

本文件保存本轮最小原型测试生成的工作流图（Mermaid）以及各层职责说明。

```mermaid
flowchart TD
    U["上层调用者 / Team / 应用代码<br/>调用 AssistantAgent.on_messages(_stream)"] --> A1

    subgraph A["AssistantAgent 编排层"]
        A1["接收消息（用户/交接）"]
        A2["写入 ChatCompletionContext<br/>（Handoff context + 当前消息）"]
        A3["可选：Memory.update_context()<br/>补充记忆并产出 MemoryQueryEvent"]
        A4["组装推理输入：system + context<br/>收集 tools（Workbench + handoff tools）"]
        A5{"model_client_stream ?"}
        A6["调用 model_client.create_stream(...)"]
        A7["调用 model_client.create(...)"]
        A8["流式 chunk -> ModelClientStreamingChunkEvent"]
        A9["得到 CreateResult（content / tool_calls / thought / usage）"]
        A10["写回上下文：AssistantMessage（含 thought）"]
        A11{"模型输出类型"}
        A12["文本/结构化输出<br/>封装 Response(Text/Structured)"]
        A13["工具调用分支：<br/>ToolCallRequestEvent"]
        A14["并发执行工具（asyncio.gather）<br/>支持工具事件流"]
        A15["写回 FunctionExecutionResultMessage<br/>并产出 ToolCallExecutionEvent"]
        A16{"handoff 调用？"}
        A17["返回 HandoffMessage Response"]
        A18{"达到 max_tool_iterations ?"}
        A19["再次 _call_llm（工具循环）"]
        A20{"reflect_on_tool_use ?"}
        A21["反思推理（禁用工具 tool_choice=none）<br/>得到最终文本/结构化 Response"]
        A22["生成工具结果摘要<br/>ToolCallSummaryMessage Response"]
    end

    subgraph B["Model backend（模型后端层）"]
        B1["ChatCompletionClient 抽象接口<br/>create / create_stream"]
        B2["具体实现（如 OpenAIChatCompletionClient）<br/>消息转换、工具/参数校验、tool_choice/json_output"]
        B3["Provider SDK / HTTP 请求"]
        B4["结果标准化：CreateResult<br/>（text 或 tool_calls、thought、usage、logprobs）"]
    end

    M["外部模型服务<br/>OpenAI / Azure / 本地兼容端点"]:::ext

    A4 --> A5
    A5 -- "是" --> A6
    A5 -- "否" --> A7

    A6 --> B1
    A7 --> B1
    B1 --> B2 --> B3 --> M
    M --> B3 --> B4
    B4 --> B1

    B1 -->|"stream chunks"| A8
    A8 --> A9
    B1 -->|"final CreateResult"| A9
    A9 --> A10 --> A11

    A11 -- "文本/结构化" --> A12
    A11 -- "tool_calls" --> A13 --> A14 --> A15 --> A16
    A16 -- "是" --> A17
    A16 -- "否" --> A18
    A18 -- "否（继续）" --> A19 --> A4
    A18 -- "是（退出循环）" --> A20
    A20 -- "是" --> A21
    A20 -- "否" --> A22

    classDef ext fill:#eef,stroke:#557,stroke-width:1px;
```

## 各层职责（简要）

1. `调用入口层`
负责把用户请求/上游消息交给 `AssistantAgent`，接收最终 `Response` 或流式事件。

2. `AssistantAgent 编排层`
负责消息接入、上下文维护、首轮推理、工具循环、handoff 判断，以及最终响应封装。

3. `上下文/记忆/工具层（被 AssistantAgent 调用）`
`ChatCompletionContext` 管理历史消息；`Memory` 补充检索结果；`Workbench/Tools` 执行工具调用并返回结果。

4. `Model backend 抽象层`
`ChatCompletionClient` 提供统一接口（`create/create_stream`），屏蔽不同模型供应商差异。

5. `Model backend 实现层`
如 `OpenAIChatCompletionClient`：做消息格式转换、工具参数处理、SDK/API 调用、把返回结果标准化为 `CreateResult`。

6. `外部模型服务层`
实际完成生成（文本、工具调用、推理内容/thought），并返回 token usage 等元数据。
