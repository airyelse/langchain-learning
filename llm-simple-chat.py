from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, BaseMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from typing import List
import mysql.connector

# 连接数据库
conn = mysql.connector.connect(
    host="10.0.4.252",  # 数据库主机名
    user="root",  # 用户名
    password="IpgVJhy6pM",  # 密码
    database="oab"  # 要连接的数据库名
)


@tool
def calculator(expression: str) -> str:
    """计算一个数学表达式。"""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算出错: {e}"


llm = ChatOllama(
    base_url="http://10.5.31.83:3336",
    model="qwen3:32b",
    temperature=0,
).bind_tools([calculator])

# ========== 对话历史 ==========
# 使用 BaseMessage 类型注解，它是所有消息类型的基类
history: List[BaseMessage] = [
    SystemMessage(content="你是一个乐于助人的助手。"),
]


def chat(user_input: str):
    history.append(HumanMessage(content=user_input))

    # 必须传列表
    result = llm.invoke(history)

    if isinstance(result, AIMessage) and result.tool_calls:
        for call in result.tool_calls:
            tool_name = call["name"]
            args = call["args"]
            print(f"模型请求调用工具: {tool_name} 参数: {args}")

            if tool_name == "calculator":
                tool_result = calculator.invoke(args)
                print(f"工具执行结果: {tool_result}")

                # 保存工具调用过程
                history.append(result)  # 模型的工具调用意图
                # 注意：这里应该使用 ToolMessage，但如果没有，可以使用 AIMessage
                # 更好的做法是使用适当的消息类型
                history.append(AIMessage(
                    content=tool_result,
                    additional_kwargs={
                        "name": tool_name,
                        "tool_call_id": call.get("id", "unknown")
                    }
                ))

                # 再次调用 LLM
                result = llm.invoke(history)

    history.append(result)
    print("模型回答:", result.content)
    return result.content


# ========== 聊天模式 ==========
def chat_mode():
    """启动聊天模式，持续与用户交互直到用户输入'退出'"""
    print("欢迎使用聊天模式！输入'退出'结束对话。")

    while True:
        try:
            user_input = input("\n请输入您的问题: ")
            if user_input.lower() in ['退出', 'quit', 'exit']:
                print("感谢使用，再见！")
                break

            chat(user_input)

        except KeyboardInterrupt:
            print("\n\n程序被中断，再见！")
            break
        except Exception as e:
            print(f"发生错误: {e}")


# ========== 测试多轮 ==========
if __name__ == "__main__":
    # 运行聊天模式
    chat_mode()

    # 原有的测试代码可以注释掉或者删除
    # chat("你好，可以帮我算一下 (123 + 456) * 2 吗？")
    # chat("再算一下 1000 / 25")
    # chat("结果是多少的平方？")