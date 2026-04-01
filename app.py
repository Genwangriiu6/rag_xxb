import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 加载你的 Qwen2.5 模型（GPU 加速）
model_path = "F:\\Bigmodel\\Qwen\\Qwen2___5-0___5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)

def chat(
    message,
    history,
    system_prompt,
    max_history,
    temperature,
    top_p,
    max_tokens,
    stream
):
    # 构建对话历史
    messages = [{"role": "system", "content": system_prompt}]
    
    # 只保留最近 max_history 轮对话
    history = history[-int(max_history):] if max_history > 0 else []
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})
    
    # 添加当前用户输入
    messages.append({"role": "user", "content": message})
    
    # 应用 Qwen 对话模板
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # 生成回复
    outputs = model.generate(
        **inputs,
        max_new_tokens=int(max_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        do_sample=True
    )
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    
    # 流式输出（可选，和截图一致）
    if stream:
        for i in range(1, len(response)+1):
            yield response[:i]
    else:
        yield response

# 构建 Gradio 界面（完全匹配截图）
with gr.Blocks(title="聊天机器人") as demo:
    gr.Markdown("# 🤖 聊天机器人")
    
    with gr.Row():
        # 左侧控制面板
        with gr.Column(scale=1):
            system_prompt = gr.Textbox(
                label="系统提示词",
                value="You are a helpful assistant",
                lines=2
            )
            max_history = gr.Slider(
                minimum=1,
                maximum=10,
                value=1,
                step=1,
                label="保留历史对话的数量"
            )
            temperature = gr.Slider(
                minimum=0.01,
                maximum=2,
                value=0.5,
                step=0.01,
                label="temperature"
            )
            top_p = gr.Slider(
                minimum=0.01,
                maximum=1,
                value=0.5,
                step=0.01,
                label="top_p"
            )
            max_tokens = gr.Slider(
                minimum=512,
                maximum=4096,
                value=1024,
                step=128,
                label="max_tokens"
            )
            stream = gr.Checkbox(
                label="stream",
                value=True
            )
        
        # 右侧聊天窗口
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="Chatbot", height=500)
            msg = gr.Textbox(label="发送消息", placeholder="输入你的问题...")
            clear = gr.Button("清空对话")
    
    # 绑定聊天逻辑
    msg.submit(
        chat,
        [msg, chatbot, system_prompt, max_history, temperature, top_p, max_tokens, stream],
        chatbot
    )
    msg.submit(lambda: "", None, msg)  # 清空输入框
    clear.click(lambda: None, None, chatbot, queue=False)  # 清空对话

# 启动服务（端口 7860，和截图一致）
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )