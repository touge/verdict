# Changelog

## [v0.2.1] - 2027-01-01

### 🚀 新增预上传接口 `POST /v1/upload` 与 `task_id` 原地复用

- **新增 `POST /v1/upload` (`src/api/v1/reviews.py`, `src/api/schemas.py`, `src/main.py`)**:
  - 支持零排队、零显存预上传 `wav`（兼容字段 `audio`）与可选 `srt`，支持一次上传或携带同一 `task_id` 分步补传；
  - 原子落盘至 `tasks/<task_id>/` 并写入 `upload_meta.json`，严格校验 `task_id` 格式（防路径遍历，返回 `400`）与执行中覆盖保护（返回 `409`）。
- **扩展 `POST /v1/reviews/audio` 支持复用预上传目录**:
  - 支持传入 `task_id` 直接复用 `tasks/<task_id>/` 内已上传的 `input.*` 与 `input.srt` 原地入队执行，并自动写入 `request.json` 参数快照便于复盘排查；
  - 完整保留原有直接上传与同机路径兼容。
