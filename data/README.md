# 数据目录说明

- `raw/`：本地原始标注和下载资料，不纳入仓库。
- `processed/images/`：本地固定子集图片，不纳入仓库。
- `processed/manifest.json`：随代码提供，记录实际 split、图片 ID、尺寸、SHA-256、类别、实例总数和来源。
- `processed/audit/dataset_report.json`：随代码提供，记录 split 与类别支持审计。
- `processed/audit/category_support.csv`：随代码提供，可直接用于论文数据表。
- `processed/audit/ground_truth_samples.png`：仅保留在本机用于人工核查，不默认公开发布。

当前固定子集为 1,400 张、7,159 个实例，train/val/test = 1,000/200/200。官方 val JSON 无 annotations，本项目的 val/test 都是从官方 train 标注中固定划分的自定义课程子集，不是官方 leaderboard 结果。

原图及标注具有各自许可，详见 `docs/THIRD_PARTY.md`。
