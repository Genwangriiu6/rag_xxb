from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

app = FastAPI(title="Qwen2.5 对话服务")

model_path = "F:\\Bigmodel\\Qwen\\Qwen2___5-0___5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)

class ChatRequest(BaseModel):
    prompt: str

# 加一个首页路由
@app.get("/")
async def root():
    return {"message": "Qwen2.5 对话服务正常运行中", "status": "ok"}

@app.post("/chat")
async def chat(request: ChatRequest):
    messages = [{"role": "user", "content": request.prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=512)
    outputs = outputs[:, inputs.input_ids.shape[1]:]
    reply = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {"reply": reply}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)