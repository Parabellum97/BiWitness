# 示例输出

一份真实的运行结果，只截取了开头几段，用来看清三份产物长什么样、审阅时要看哪几列。

- 源视频：[Agent 每一步都要用最强模型吗？拆解 vLLM Semantic Router 语义路由](https://www.bilibili.com/video/BV1z7ss6NEdh)（B 站，UP：唐国梁Tommy）
- 时长 11:47｜26 块｜字符一致率 99.73%｜分歧 11（实质 3）｜采纳 5｜未解决 0
- 耗时：Qwen 37.6s（18.8x）+ Cohere 27.1s（26.1x），端到端 160s，LLM 3 次调用 / 1734 prompt tokens

| 文件 | 这里展示了什么 |
|---|---|
| [transcript.md](transcript.md) | 定稿文稿的头部与开头两段（真实产物是全文） |
| [arbitration.md](arbitration.md) | **完整**仲裁报告：每处分歧的 A/B 读法、模型选择、实际采用 |
| [summary.md](summary.md) | 总结的头部、一句话概述、内容脉络首节、识别存疑处 |

> 内容版权归原作者，这里只作输出格式说明，不含完整文稿。想自己生成请在本地跑 `.\biw BV1z7ss6NEdh`。
