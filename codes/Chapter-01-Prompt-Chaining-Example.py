import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Colab 代码链接：https://colab.research.google.com/drive/15XCzDOvBhIQaZ__xkvruf5sP9OznAbK9

# 安装依赖
# pip install langchain langchain-community langchain-openai langgraph

# For better security, load environment variables from a .env file
# 为了更好的安全性，建议从 .env 文件加载环境变量
from dotenv import load_dotenv
load_dotenv()
# Make sure your OPENAI_API_KEY is set in the .env file
# 确保你的 OPENAI_API_KEY 已在 .env 文件中设置

# Initialize the Language Model (using ChatOpenAI is recommended)
# 初始化语言模型（推荐使用 ChatOpenAI）
llm = ChatOpenAI(temperature=0)

# --- Prompt 1: Extract Information ---
# --- 提示 1: 提取信息 ---
prompt_extract = ChatPromptTemplate.from_template(
    "Extract the technical specifications from the following text:\n\n{text_input}"
)

# --- Prompt 2: Transform to JSON ---
# --- 提示 2: 转换为 JSON ---
prompt_transform = ChatPromptTemplate.from_template(
    "Transform the following specifications into a flat JSON object with EXACT keys \"cpu\", \"memory\", and \"storage\". "
    "Return ONLY the JSON object and NOTHING ELSE (no explanation, no markdown). "
    "Each value must be a simple string (e.g., \"16GB\", \"3.5 GHz octa-core\", \"1TB NVMe SSD\"). "
    "If a specification is missing, set its value to an empty string.\n\n{specifications}"
)

# --- Build the Chain using LCEL ---
# The StrOutputParser() converts the LLM's message output to a simple string.
# --- 使用 LCEL 构建链 ---
# StrOutputParser() 会将 LLM 的消息输出转换为一个简单的字符串。
extraction_chain = prompt_extract | llm | StrOutputParser()

# The full chain passes the output of the extraction chain into the 'specifications'
# variable for the transformation prompt.
# 完整的链将提取链的输出传递给转换提示中的 'specifications' 变量。
full_chain = (
    {"specifications": extraction_chain}
    | prompt_transform
    | llm
    | StrOutputParser()
)

# --- Run the Chain ---
# --- 运行链 ---
input_text = "The new laptop model features a 3.5 GHz octa-core processor, 16GB of RAM, and a 1TB NVMe SSD."

# Execute the chain with the input text dictionary.
# 接收输入文本并执行链。
final_result = full_chain.invoke({"text_input": input_text})

print("\n--- Final JSON Output (raw) ---")
print(final_result)

# Try to parse the LLM output as JSON and normalize common nesting patterns
import json
import re

def _extract_json(text: str):
    # attempt direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # try to extract a JSON object substring
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None

def _normalize(data: dict) -> dict:
    """Flatten simple one-key nested objects into string values.
    e.g. {"cpu": {"processor": "3.5 GHz"}} -> {"cpu": "3.5 GHz"}
    """
    out = {}
    for k, v in data.items():
        if isinstance(v, dict) and len(v) == 1:
            sole = next(iter(v.values()))
            out[k] = sole
        else:
            out[k] = v
    return out

parsed = _extract_json(final_result)
if parsed is None:
    print("\nCould not parse LLM output as JSON. Using raw output above.")
else:
    normalized = _normalize(parsed)
    print("\n--- Final JSON Output (normalized) ---")
    print(json.dumps(normalized, indent=4, ensure_ascii=False))

"""
输出示例 | Example Output:
--- Final JSON Output ---
{
    "cpu": "3.5 GHz octa-core",
    "memory": "16GB",
    "storage": "1TB NVMe SSD"
}
"""