from modelscope import snapshot_download

# 下载 Qwen2.5-0.5B-Instruct
model_dir = snapshot_download(
    "Qwen/Qwen2.5-0.5B-Instruct",
    cache_dir="./"  # 下载到当前文件夹，不会占C盘
)

print("模型下载完成！路径：", model_dir)