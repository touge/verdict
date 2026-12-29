# 黄金测试集规范（gold_audio_cases）

在锁定 Stage 3（多音字）与 Stage 4（Omni 听审）模型和阈值前，先准备 20–30 条带人工标注真值的短切片（每条 2–8 秒）：

## 建议覆盖的 4 类样本
1. **真错读多音字（5–8 条）**：如 `地壳` 错读为 `dì ké`、`重新` 错读为 `zhòng xīn`、`供给` 错读为 `gōng gěi`、`露出` 读音争议。
2. **正确多音字（5–8 条）**：同一批字词的正确读法，用来测**误报率**。
3. **爆破音/吞字尾样本（5–8 条）**：清洗前后对照，确认能抓出误吞字尾的真缺陷。
4. **真/假语速与停顿异常（5–8 条）**：包含自然排比紧凑短句（假抢拍）与真正 AI 乱断句/吞音抢拍（真问题）。

## 标注文件格式：`manifest.jsonl`
```json
{"id":"g_001","wav":"clips/g_001.wav","subtitle":"当年苏联人差点就把地球的地壳挖穿了","category":"polyphone","expected_pinyin":"dì qiào","gold_verdict":"red","note":"故意造错读成 di ke"}
{"id":"g_002","wav":"clips/g_002.wav","subtitle":"一百八十摄氏度","category":"rate","expected_pinyin":null,"gold_verdict":"green","note":"三连排比短句，紧凑自然"}
```
