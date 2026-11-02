# 5 分钟看懂这次变更

这是一个个人概念项目。工具读取已有 CRD 的离线导出，不连接或修改集群；演示数据是合成数据，不代表实验结果。需要 Python 3.9+；JSON 不依赖第三方包。

## 第 1 分钟：运行演示

在仓库根目录执行：

```bash
export PATH="$PWD/tools/migctl:$PATH"
migctl --file tools/migctl/examples/demo.json status
migctl --file tools/migctl/examples/demo.json history
migctl --file tools/migctl/examples/demo.json explain demo-plan-12
```

`status` 中 `OBSERVED LAYOUT` 是注册表的观测分区，`STATE` 是原始 GPU 状态，不能直接理解为服务健康。`WORKLOADS` 按 runtimeBindings 中的模型计数。输出是一个快照，不能判断数据现在是否仍有效。

## 第 2 分钟：读历史

示例历史的核心内容：

```text
PLAN          TRIGGER               GPUs  KEPT     DURATION  RESULT
demo-plan-12  demo demand decrease  3→2   unknown  14.2s     Executed
```

`3→2` 是规划摘要的源/目标 GPU 数；`14.2s` 是执行器记录的总耗时，不能累加并行动作耗时代替。`Executed` 是记录的阶段；它不单独证明 SLO 达标或 GPU 已实际释放。`KEPT` 暂无可靠字段，始终显示 `unknown`。

## 第 3 分钟：解释计划

`explain` 显示触发原因、目标布局、目标 GPU 数减少量以及每个动作的状态和依赖。`+1` 表示目标 GPU 数比源少 1，负数表示扩容。`depends on a1` 表示动作依赖 a1；未记录动作状态时显示 `unknown`，不能认定仍在执行。错误消息原样展示，排障时还需结合对应组件日志。

旧布局没有随计划保存，因此显示 `Before layout: unknown`。不要把今天的注册表快照当成历史计划的前态。

## 第 4 分钟：读取自己的导出

在有集群权限的环境自行导出一个命名空间的数据，再交给 CLI：

```bash
kubectl -n YOUR_NAMESPACE get physicalgpuregistries,migactionplans -o json > snapshot.json
migctl --file snapshot.json status
migctl --file snapshot.json history
migctl --file snapshot.json explain YOUR_PLAN_NAME
```

也可分别导出注册表和计划，用对应文件执行命令。YAML 需要在自己的 Python 环境安装 `PyYAML`；支持 `---` 多文档。CLI 不会自动安装依赖。不要将真实导出直接提交到公开仓库。

## 第 5 分钟：常见问题

- 为什么是 `unknown`？导出中缺少字段，或系统尚未保存相应证据。未知不能当作 0 或成功。
- 为什么没有历史？只能读取导出文件中仍存在的 MigActionPlan，不是独立审计数据库。没有匹配资源时退出码为 2。
- 失败时看哪里？看 `RESULT`、`explain` 的动作状态与 Message，再查执行器/节点代理日志。CLI 的退出码 0 只说明读取成功，并不代表计划执行成功。
- 能看实时进度吗？不能。重导出可获取较新记录，但上游可能尚未持久化中间动作状态。
- 能证明省了多少 GPU 吗？目前只能计算目标数量差。实际释放需追加完成后的注册表证据及其与计划的对应关系。
- 重名或坏文件怎么办？按命名空间重新导出，检查 JSON/YAML；CLI 会把错误写到 stderr 并返回 2。

字段来源和实现边界见 [字段映射](field-mapping.md)，需求与未验证目标见 [PRD](PRD.md)。
