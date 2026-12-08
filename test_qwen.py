from openai import OpenAI

client = OpenAI(
    base_url="https://qwen.dasomx.com/v1",
    api_key="qwen_c3R1ZGVudDAxOjIwMjYwNzE2VDAxMDgxMFo6YzhjOTExZjRjY2M5ZjEwNQ_J0H1ql_Tt1M840BZdw8Z6eAUxprKSyQNdCogT-RnjLQ",  # ← 받으신 실제 키로 교체
)

resp = client.chat.completions.create(
    model="Qwen3.6-35B-A3B",
    messages=[{"role": "user", "content": "안녕하세요. 한 문장으로 답하세요."}],
    max_tokens=512,
    temperature=0.2,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

print(resp.choices[0].message.content)
