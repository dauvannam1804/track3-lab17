import os
from typing import TypedDict, Annotated, List, Union
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from memory.redis_store import RedisLongTermMemory
from memory.chroma_store import ChromaSemanticMemory
from memory.episodic_store import EpisodicMemory

# Define the state of the agent based on Rubric
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages] # Sử dụng add_messages reducer
    user_id: str
    user_profile: dict      # Từ Redis
    episodes: List[dict]    # Từ JSON
    semantic_hits: List[str] # Từ Chroma
    memory_budget: int      # Token limit

class MultiMemoryAgent:
    def __init__(self, model_name="gpt-4o-mini"):
        self.llm = ChatOpenAI(model=model_name, max_retries=3)
        self.redis_mem = RedisLongTermMemory()
        self.chroma_mem = ChromaSemanticMemory()
        self.episodic_mem = EpisodicMemory()
        
        # Setup the graph
        workflow = StateGraph(AgentState)
        
        workflow.add_node("router", self.router_node)
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("generate", self.generate_node)
        workflow.add_node("update_memory", self.update_memory_node)
        
        workflow.set_entry_point("router")
        workflow.add_edge("router", "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "update_memory")
        workflow.add_edge("update_memory", END)
        
        # Use a checkpointer for Short-term memory (Conversation Buffer)
        self.checkpointer = MemorySaver()
        self.graph = workflow.compile(checkpointer=self.checkpointer)

    def router_node(self, state: AgentState):
        """Analyze intent and manage token budget."""
        last_message = state['messages'][-1].content
        
        # Basic token trim logic (sliding window)
        messages = state['messages']
        if len(messages) > 10: # Giả lập trim sau 10 tin nhắn
            messages = messages[-10:]

        prompt = f"""Phân tích câu hỏi: "{last_message}"
        Trả về JSON: {{"prefs": bool, "episodic": bool, "semantic": bool}}
        """
        response = self.llm.invoke([SystemMessage(content="Bạn là router bộ nhớ."), HumanMessage(content=prompt)])
        
        import json, re
        try:
            match = re.search(r'\{.*\}', response.content, re.DOTALL)
            intent = json.loads(match.group()) if match else {"prefs": True, "episodic": True, "semantic": True}
        except:
            intent = {"prefs": True, "episodic": True, "semantic": True}
            
        return {"messages": messages, "user_profile": intent} # Temporarily reuse field for intent

    def retrieve_node(self, state: AgentState):
        user_id = state['user_id']
        intent = state['user_profile'] # Intent saved here from router
        last_message = state['messages'][-1].content
        
        profile = self.redis_mem.get_user_preferences(user_id) if intent.get('prefs') else {}
        episodes = self.episodic_mem.get_recent_episodes(user_id) if intent.get('episodic') else []
        hits = self.chroma_mem.query_memory(last_message) if intent.get('semantic') else []
            
        return {
            "user_profile": profile,
            "episodes": episodes,
            "semantic_hits": hits
        }

    def generate_node(self, state: AgentState):
        context = f"""
        USER PROFILE: {state['user_profile']}
        PAST EXPERIENCES: {state['episodes']}
        SIMILAR MEMORIES: {state['semantic_hits']}
        """
        
        system_prompt = f"Bạn là trợ lý AI có trí nhớ đa tầng. Ngữ cảnh cũ:\n{context}"
        messages = [SystemMessage(content=system_prompt)] + state['messages']
        response = self.llm.invoke(messages)
        return {"messages": [response]}

    def update_memory_node(self, state: AgentState):
        user_id = state['user_id']
        
        # Kiểm tra độ dài tin nhắn để tránh IndexError
        if len(state['messages']) < 2:
            return state
            
        last_human = state['messages'][-2].content
        last_ai = state['messages'][-1].content
        
        # 1. LLM-based Fact Extraction & Conflict Handling
        extraction_prompt = f"""
        Dựa vào hội thoại:
        User: {last_human}
        AI: {last_ai}
        
        Hãy trích xuất các thông tin cá nhân (preferences/facts) của user.
        Nếu thông tin mới mâu thuẫn với thông tin cũ (VD: đổi sở thích), hãy chỉ lấy cái mới nhất.
        Trả về JSON: {{"key": "value", ...}} hoặc {{}} nếu không có thông tin mới.
        """
        res = self.llm.invoke([HumanMessage(content=extraction_prompt)])
        import json, re
        try:
            match = re.search(r'\{.*\}', res.content, re.DOTALL)
            new_facts = json.loads(match.group()) if match else {}
            for k, v in new_facts.items():
                self.redis_mem.set_user_preference(user_id, k, v)
        except: pass

        # 2. Semantic Save
        self.chroma_mem.add_memory(f"U: {last_human} | A: {last_ai}", {"user_id": user_id})
        
        # 3. Episodic Save (Chỉ lưu nếu có outcome quan trọng hoặc confusion)
        if any(word in last_human.lower() for word in ["bối rối", "không hiểu", "hoàn thành", "xong"]):
            self.episodic_mem.add_episode(user_id, last_human)
            
        return state

    def run(self, user_id: str, query: str, thread_id: str = "1"):
        config = {"configurable": {"thread_id": thread_id}}
        input_state = {
            "messages": [HumanMessage(content=query)],
            "user_id": user_id
        }
        
        result = self.graph.invoke(input_state, config=config)
        return result['messages'][-1].content
