# 成语接龙（严格按TXT词库 + 违规直接判负）
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 模型路径
MODEL_PATH = "F:\\Bigmodel\\Qwen\\Qwen2___5-0___5B-Instruct"
IDIOM_FILE = "成语接龙.txt"

# 加载成语库
def load_idioms():
    with open(IDIOM_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    return set(lines)

idiom_set = load_idioms()
print(f"✅ 加载成语 {len(idiom_set)} 个")

# 加载模型
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto"
)

def is_valid(idiom, prev_last_char, used):
    if idiom not in idiom_set:
        return False, "❌ 不在词库，你输了！"
    if idiom in used:
        return False, "❌ 已经用过，你输了！"
    if not idiom.startswith(prev_last_char):
        return False, f"❌ 必须以【{prev_last_char}】开头，你输了！"
    return True, "✅ 合法"

def ai_generate(last_char, used):
    prompt = f"""
你只允许输出成语接龙.txt里的成语。
必须以【{last_char}】开头。
不能重复：{used}。
只输出成语，不要任何其他字。
"""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=10, temperature=0.1)
    res = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return res.strip()

# 游戏开始
used = set()
print("=== 成语接龙游戏（违规直接判负）===")

# 用户先出
while True:
    user = input("你先出：").strip()
    ok, msg = is_valid(user, "", used)
    if not ok:
        print(msg)
        exit()
    used.add(user)
    last = user[-1]
    print(f"你：{user}")
    break

# 循环接龙
while True:
    # AI
    ai_idiom = None
    for _ in range(5):
        candidate = ai_generate(last, used)
        ok, _ = is_valid(candidate, last, used)
        if ok:
            ai_idiom = candidate
            break
    if not ai_idiom:
        print("🎉 AI接不上，你赢了！")
        exit()
    used.add(ai_idiom)
    last = ai_idiom[-1]
    print(f"AI：{ai_idiom}")

    # 用户
    user = input(f"请接【{last}】：").strip()
    ok, msg = is_valid(user, last, used)
    print(msg)
    if not ok:
        exit()
    used.add(user)
    last = user[-1]