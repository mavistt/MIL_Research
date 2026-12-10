# GitHub 提交流程

## 仓库分工

- `main`：稳定代码、V0/V1/V2/V3 的实现、轻量配置、测试和可复现报告。
- `research/*`：较大的新方向或尚未确认的机制实验，短期使用。
- `experiments/*`：如果只是一次小实验，不再建立长期 worktree；在 `main` 下增加独立配置、结果摘要和 README 即可。

## 推荐流程

```bash
git switch main
git pull --ff-only origin main
git switch -c research/<short-name>       # 只有需要隔离时才建立
# 修改代码、配置、轻量报告
git status
git add <明确的文件>
git commit -m "..."
git push -u origin research/<short-name>
# 验证通过后合并到 main，删除临时 worktree/分支
```

小改动可以直接在 `main` 提交，但每次提交前先运行对应测试。

## 永远不提交的内容

原始 WSI、HDF5/NPY 特征、checkpoint、`.venv`、缓存、完整 logs、批量 predictions 和临时下载目录都留在 HPC，不进入 GitHub。`.gitignore` 已覆盖常见扩展名；如果某个文件很大，先检查 `git status` 和 `git diff --stat`，不要用 `git add .` 盲目提交。

## 需要提交的内容

提交配置、代码、测试、数据来源说明、manifest 摘要、实验 README、指标汇总和必要的小型图表。大结果用路径、commit、seed、配置和摘要引用，原始文件留在 HPC。

## 当前项目的执行约定

V0/V1/V2/V3 作为模型版本保留；新架构先在短期 `research/*` 分支验证，确认后把代码、配置、测试和轻量报告合并到 `main`。不要再长期维护大量同一仓库 worktree。
