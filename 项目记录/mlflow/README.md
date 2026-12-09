# MLflow 实验看板（本项目专用）

把 `实验结果\实验0` … `实验9` 下所有 RUN 汇总到 MLflow，用来浏览、比较和查看每组实验的指标与工件。
**只读**：导入脚本不修改 `实验结果\` 下的任何文件。

## 一键启动

双击 **`启动MLflow.cmd`**。

- 会自动在本机启动服务，地址 **http://127.0.0.1:5000**，浏览器几秒后自动打开。
- 第一次运行如果还没导入过数据，会先自动导入。
- 关闭那个黑色命令行窗口 = 停止服务。

## 目录里有什么

| 文件 | 作用 |
|---|---|
| `启动MLflow.cmd` | 一键启动服务并打开浏览器 |
| `更新数据.cmd` | 把 `实验结果\` 里**新增**的 RUN 增量导入（服务开着也能导，刷新页面即可看到） |
| `安装MLflow.cmd` | 重新创建 `.venv` 并安装 MLflow（换电脑或环境损坏时用；需联网） |
| `import_results.py` | 导入脚本本体（可加 `--rebuild` 清空重建；重建前要先关掉服务） |
| `.venv\` | 本项目专用的 MLflow 运行环境（不改动系统全局 Python） |
| `mlflow.db` | MLflow 的跟踪数据库（SQLite，导入后生成） |
| `mlruns\` | MLflow 工件目录（导入后生成） |

## 数据是怎么组织的

- 10 个 MLflow 实验：`Lab0` … `Lab9`，与 `实验结果\实验N` 一一对应。
- 每个 RUN 目录导入为一条 MLflow run，命名形如 `E2-3 · 6b3e1f2a`（标签 + RUN_ID 后 8 位）。
- **标签（Tags）**：`lab`、`course_run_id`（完整 RUN_ID）、`exp_id`、`status`、`label`、`profile_id`、`git_commit`、`git_dirty`、`source_dir`（相对项目根的路径）。
- **参数（Params）**：`summary.*` 里的 seed/model/dataset 等，以及 `config.resolved.yaml` 展开后的 `cfg.*`。
- **指标（Metrics）**：
  - `summary.*`：该次运行的最终指标；
  - `curve.*`：`metrics.jsonl` / `train_steps.jsonl` 的逐步曲线（按 epoch/step）；
  - `eval.*`：`evaluation.json` 里的独立评估指标。
- **工件（Artifacts）**：manifest、summary、配置、environment、evaluation 等文本文件，以及 `plots\` 下的图（每 run 最多 6 张）。不包含 checkpoint 与数据集。

## 常见用法

1. **看某个实验的全部运行**：左侧选择 `Lab5`，中间表格按列排序（例如按 `summary.final_val_accuracy` 排）。
2. **比较同一次实验的不同 seed**：勾选多行 → `Compare`，可以叠加曲线、对比参数。
3. **看一张图或一份配置**：点开某个 run → `Artifacts` 标签页。
4. **只看某类运行**：用搜索框过滤标签，例如 `tags.label = "E2-3"` 或 `tags.git_dirty = "True"`。
5. **新增实验结果后**：双击 `更新数据.cmd`，再刷新页面。

## 常见问题

- **端口 5000 被占用**：修改 `启动MLflow.cmd` 里的 `--port 5000` 为其它端口，并同步修改 `start "" http://127.0.0.1:5000` 那一行。Windows 上 5000 端口有时被系统服务 `HTTP.sys` 占用。
- **想彻底重建数据库**：关掉服务，在 `.venv` 里执行 `python import_results.py --rebuild`。
- **不想保留看板**：直接删除 `项目记录\mlflow` 整个文件夹即可，不影响实验结果与报告。
