from typing import TypedDict, Annotated
import operator
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from IPython.display import Image, display

# ====== Step 1: 定义 State ======
class RouterState(TypedDict):
    messages: Annotated[list, operator.add]
    question: str
    category: str
    response: str
    
# ====== Step 2: 初始化 LLM ======
llm = ChatOpenAI(
    model='<模型类型>',
    openai_api_base="<大模型接口的url地址>",
    openai_api_key='<大模型厂商的api_key>',
    temperature=0,
)

# ====== Step 3: 定义 Node 函数 ======
def classify(state: RouterState) -> dict:
    """分类节点：判断问题类型"""
    question = state["question"]
    response = llm.invoke([
        SystemMessage(content=""" 
            请判断用户问题的类型，只返回以下三个标签之一：
            - tech: 技术问题（变成、软件、AI等）
            - chat: 闲聊（打招呼、聊天气、讲笑话等）
            - other: 其它
        """),
        HumanMessage(content=question)
    ])
    category = response.content.strip().lower()
    return {"category": category}
    
def tech_response(state: RouterState) -> dict:
    """技术问题回答节点"""
    response = llm.invoke([
        SystemMessage(content="你是一个专业的技术顾问。用准确、专业的语气回答。"),
        HumanMessage(content=state["question"])
    ])
    return {"response": response.content}
    
def chat_response(state: RouterState) -> dict:
    """闲聊回答节点"""
    response = llm.invoke([
        SystemMessage(content="你是一个有趣的聊天伙伴。用轻松、幽默的语气回答。"),
        HumanMessage(content=state["question"])
    ])
    return {"response": response.content}
    
def other_response(state: RouterState) -> dict:
    """通用回答节点"""
    response = llm.invoke([
        SystemMessage(content="你是一个友好的助手。用通用、友好的语气回答。"),
        HumanMessage(content=state["question"])
    ])
    return {"response": response.content}
    
# ====== Step 4: 路由函数 ======
def route_question(state: RouterState) -> str:
    """根据分类结果路由到不同节点"""
    category = state["category"]
    if "tech" in category:
        return "tech_response"
    elif "chat" in category:
        return "chat_response"
    else:
        return "other_response"

# ====== Step 5: 构建 Graph ======
graph = StateGraph(RouterState)

##添加节点
graph.add_node("classify", classify)
graph.add_node("tech_response", tech_response)
graph.add_node("chat_response", chat_response)
graph.add_node("other_response", other_response)

##添加边
graph.add_edge(START, "classify")
graph.add_conditional_edges("classify", route_question)
graph.add_edge("tech_response", END)
graph.add_edge("chat_response", END)
graph.add_edge("other_response", END)

# ====== Step 6: 编译并运行 ======
app = graph.compile()
display(Image(app.get_graph().draw_mermaid_png()))

##测试不同类型的问题
questions = [
    "Python 的 GIL 是什么？",
    "今天心情不错，聊聊天呗！",
    "推荐一个好看的电影",
]

for q in questions:
    result = app.invoke({"question": q, "messages": []})
    print(f"问题：{q}")
    print(f"分类：{result['category']}")
    print(f"回答：{result['response'][:80]}...")
    print("---")












