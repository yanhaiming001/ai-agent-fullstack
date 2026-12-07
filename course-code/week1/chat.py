#! /user/bin/env python
# -*- coding:utf-8 -*- 
"""
# ------------------------------------
# Name: chat.py
# Author: yhm
# Date: 2026/12/3 15:44
# Description:  



# ------------------------------------
"""
import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()


client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://ark.cn-beijing.volces.com/api/plan/v3",
    timeout=30.0,
    max_retries=0,  # 本节由应用层统一管理重试，避免双重重试
)

messages = [
    {
        "role": "system",
        "content": (
            "你是代码审查助手。只指出会影响正确性的问题，"
            "没有证据时不要猜测。"
        ),
    },
    {
        "role": "user",
        "content": "审查：def divide(a, b): return a / b",
    },
]


completion = client.chat.completions.create(
    model="deepseek-v4-flash",
    messages=messages,
    max_tokens=512,
    extra_body={"thinking": {"type": "disabled"}},
)

print("=============================")
print(completion)
print("=============================")
print("本次请求我们的请求id:{0}".format(completion.id))


print("=============")
print(completion)
print("=============")
choice = completion.choices[0]
print(choice.message.content)
print("finish_reason:", choice.finish_reason)
print("usage:", completion.usage)