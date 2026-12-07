#! /user/bin/env python
# -*- coding:utf-8 -*- 
"""
# ------------------------------------
# Name: response.py
# Author: yhm
# Date: 2026/12/4 14:44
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
    max_retries=0,
)


response = client.responses.create(
    model="deepseek-v4-flash",
    instructions=(
        "你是代码审查助手。只指出会影响正确性的问题，"
        "没有证据时不要猜测。"
    ),
    input="审查：def divide(a, b): return a / b",
    max_output_tokens=512,
    reasoning={"effort": "none"},
)

print("=================")
print(response)
print("=================")

print(response.output_text)
print("status:", response.status)
print("usage:", response.usage)

for item in response.output:
    print(item)
    print("item type:", item.type)