# CRD 字段映射与数据边界

代码依据本仓库 `k8s-extension-go/internal/system/plan.go`、`cmd/planner-controller/main.go`、`cmd/transition-executor/main.go` 及 `manifests/crds/core-crds.yaml` 实现。支持当前对象形状；不是通用 MIG CRD 适配器。

| 展示 | 字段 | 解释 |
| --- | --- | --- |
| GPU、节点、观测布局、状态、工作负载 | PhysicalGpuRegistry.status.currentAllocation.gpus.* 的 node / migDevices[].profile / state / runtimeBindings[].model | canonical gpus 缺失或空时回退到 status.bindings；不把状态转换为 OK |
| 计划名、排序 | metadata.name / creationTimestamp | 创建时间倒序；时间缺失时排末尾 |
| TRIGGER | spec.planningInput.triggerReason | 不推断漂移百分比或 SLO 触发 |
| GPUs | spec.summary.sourceGpuCount / targetGpuCount | 目标数缺失时回退 spec.targetGpuCount；缺失源数不推断 |
| DURATION | status.transitionExecution.durationsSeconds.total | 执行器墙钟总耗时；缺失不累加动作 |
| RESULT | status.phase | 原始阶段 |
| 目标布局 | spec.targetAllocationPlan.gpuLayouts[].slots[].profile | 无 slots 时显示 template |
| 动作与依赖 | spec.actionDag.nodes[]，回退 spec.abstractActions[] | id / type / dependsOn |
| 动作状态和错误 | status.actionStatuses[] | 按 id 关联 status / message；计划消息来自 status.message |
| KEPT、旧布局、容量满足 | 无可直接证明的历史字段 | unknown；currentAllocationRef 是引用，不是历史快照 |

本版不会验证快照和计划是否来自同一采集时刻，不会持久化历史。动作中间状态是否可见取决于上游写入频率。合成示例使用真实字段结构，但内容与数量均为演示设计。
