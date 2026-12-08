"""手写、公开可查看的合成任务；调参与测试提示词严格分离。"""


def workloads():
    tuning = [
        dict(id="tune_text_short", task="text", context="short", max_new_tokens=48,
             prompt="用三句话解释计算机为什么需要缓存。"),
        dict(id="tune_code_short", task="code", context="short", max_new_tokens=48,
             prompt="只写Python代码，实现一个函数求整数列表的最大值，不用max。"),
        dict(id="tune_text_long", task="text", context="long", max_new_tokens=48,
             prompt=("系统背景：单卡推理服务有请求队列、KV缓存和性能计时。需要控制内存并记录请求完成状态。\n" * 8)
                    + "根据以上背景，说明为什么必须在请求结束时释放缓存引用。"),
        dict(id="tune_code_long", task="code", context="long", max_new_tokens=48,
             prompt=("项目约定：Python函数必须处理空输入，不修改原列表，返回新结果，保留原有顺序。\n" * 8)
                    + "按上述约定写一个删除列表中重复整数的函数。只输出代码。"),
    ]
    test = []
    prompts = {
        ("text", "short"): "用几句话解释为什么磁盘通常比内存慢。",
        ("code", "short"): "只输出Python代码：实现二分查找函数，找不到时返回-1。",
        ("text", "long"): ("产品背景：一个本地助手接收用户问题，先排队，再读取历史上下文，生成回复并统计延迟。用户重视快速看到首个有用的回答片段。\n" * 7)
                            + "请给出三条改善这个助手交互等待体验的建议。",
        ("code", "long"): ("接口约定：函数接收整数数组，不能修改输入，空数组合法，使用标准库，需保持结果可复现。\n" * 8)
                            + "只输出Python代码：返回数组中出现频率最高的整数，平局取最小值，空数组返回None。",
    }
    for (task, context), prompt in prompts.items():
        for output in (16, 64):
            test.append(dict(id=f"test_{task}_{context}_{output}", task=task, context=context,
                             prompt=prompt, max_new_tokens=output))
    return dict(description="手写合成文本/代码提示词，非公开榜单；性能回放禁用EOS以控制输出长度。",
                tuning=tuning, test=test)
