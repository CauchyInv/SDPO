import json
import os
from datasets import load_dataset

# 1. 尝试通过 revision 加载特定版本
# 在 HF 页面上，release_v6 通常对应一个特定的 branch 或 tag
try:
    dataset = load_dataset(
        "livecodebench/code_generation", 
        revision="release_v6", 
        trust_remote_code=True
    )
    
    # 2. 确保目录存在
    os.makedirs("datasets", exist_ok=True)

    # 3. 提取数据（LCB 通常只有 test 分片）
    # 如果不确定，可以 print(dataset.keys()) 查看
    split_name = "test" if "test" in dataset else list(dataset.keys())[0]
    data_list = [item for item in dataset[split_name]]

    # 4. 写入文件
    output_path = "datasets/lcb_v6.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data_list, f, ensure_ascii=False, indent=4)

    print(f"成功！已保存 {len(data_list)} 条数据到 {output_path}")

except Exception as e:
    print(f"加载失败: {e}")