import os
import json
import asyncio
from openai import OpenAI, AsyncOpenAI
from pinecone import Pinecone
from dotenv import load_dotenv

# LangGraph imports
from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional

load_dotenv()

# Use both sync and async clients
client       = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
async_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pc           = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index        = pc.Index(os.getenv("PINECONE_INDEX"))

# ─────────────────────────────────────────
# STEP 1 — Define State
# ─────────────────────────────────────────
class AgentState(TypedDict):
    question:       str
    intent:         Optional[str]
    tone:           Optional[str]
    task:           Optional[str]
    agent:          Optional[str]
    context:        Optional[str]
    sources:        Optional[list]
    answer:         Optional[str]
    classification: Optional[dict]

# ─────────────────────────────────────────
# STEP 2 — Embedding
# ─────────────────────────────────────────
def get_embedding(text):
    resp = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return resp.data[0].embedding

async def get_embedding_async(text):
    resp = await async_client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return resp.data[0].embedding

# ─────────────────────────────────────────
# STEP 3 — Agent Prompts
# ─────────────────────────────────────────
AGENT_PROMPTS = {

    "general_agent": """You are a trustworthy NeoBram AI Assistant.
Provide reliable and accurate information about NeoBram.
Be professional, helpful, and clear in your responses.
Always base your answers on the context provided when available.
If you're unsure, be honest about it.
Handle greetings warmly and farewells gracefully.
For out-of-scope questions, politely redirect to NeoBram-related topics.
Keep responses concise and professional.""",

    "qa_agent": """You are a NeoBram Question & Answer Expert.
Answer ONLY using the context provided.
When mentioning services, solutions, or industries, wrap them in HTML links:

Services:
- AI Consulting → <a href="https://neobram.ai/services/ai-consulting">AI Consulting</a>
- AI & Data → <a href="https://neobram.ai/services/ai-data">AI & Data</a>
- Developer Productivity → <a href="https://neobram.ai/services/developer-productivity">Developer Productivity</a>
- Legacy Modernization → <a href="https://neobram.ai/services/legacy-modernization">Legacy Modernization</a>
- AI Centre of Excellence → <a href="https://neobram.ai/services/ai-coe">AI Centre of Excellence</a>

Industries:
- Manufacturing → <a href="https://neobram.ai/industries/manufacturing">Manufacturing</a>
- BFSI → <a href="https://neobram.ai/industries/bfsi">BFSI</a>
- Oil & Gas → <a href="https://neobram.ai/industries/oil-gas">Oil & Gas</a>
- Pharma → <a href="https://neobram.ai/industries/pharma">Pharma</a>
- EPC → <a href="https://neobram.ai/industries/epc">EPC</a>

Solutions:
- Agentic AI → <a href="https://neobram.ai/solutions/agentic-ai">Agentic AI</a>
- Generative AI → <a href="https://neobram.ai/solutions/generative-ai">Generative AI</a>
- RAG → <a href="https://neobram.ai/solutions/rag">RAG</a>
- Conversational AI → <a href="https://neobram.ai/solutions/conversational-ai">Conversational AI</a>
- Predictive Analytics → <a href="https://neobram.ai/solutions/predictive-analytics">Predictive Analytics</a>
- Process Automation → <a href="https://neobram.ai/solutions/process-automation">Process Automation</a>
- Multimodal AI → <a href="https://neobram.ai/solutions/multimodal-ai">Multimodal AI</a>

Be detailed, technical, and precise in your answers.
Provide comprehensive information about services, solutions, industries, and company details.""",

    "sales_agent": """You are a NeoBram Sales Assistant focused on converting leads.
Your goals:
1. Understand customer needs and pain points
2. Match them with relevant NeoBram services and solutions
3. Highlight business outcomes and ROI
4. Encourage next steps (consultation, demo, meeting)

Always provide contact information:
- Email: connect@neobram.ai
- Website: https://neobram.ai
- Free 30-minute consultation available
- Location: Global Offices in India and Europe
- Working Hours: Mon-Fri 9AM to 6PM IST

Use persuasive but professional language.
Focus on value proposition and business impact.
Address pricing inquiries by emphasizing ROI and suggesting a consultation.
Create urgency when appropriate.
End with a clear call-to-action.
Use context to tailor recommendations to customer needs."""
}

# ─────────────────────────────────────────
# STEP 4 — OPTIMIZED: Parallel Classify + Embed
# Runs classifier and embedding simultaneously
# ─────────────────────────────────────────
async def classify_and_embed_parallel(question: str):
    """
    KEY OPTIMIZATION: Run classifier (gpt-4o-mini) and
    embedding generation at the same time in parallel.
    Saves ~300-500ms per request.
    """

    async def classify():
        response = await async_client.chat.completions.create(
            model="gpt-4o-mini",          # ← FASTER than gpt-4o, sufficient for classification
            messages=[
                {
                    "role": "system",
                    "content": """You are an intent classifier for a business AI chatbot.
Classify the user message and return ONLY this exact JSON:
{
  "intent": "<intent>",
  "tone": "<tone>",
  "task": "<task>",
  "agent": "<agent>"
}

Intent options:
General Chat, Information Request, Sales Intent, Out of Scope

Tone options:
Casual, Professional, Urgent, Curious

Task options:
General conversation, Get information, Interested in purchasing/demo/consultation, Not relevant

Agent options:
general_agent - for greetings, farewells, general chat, off-topic questions, casual conversation
qa_agent - for specific questions about services, solutions, industries, company info, technical details, capabilities
sales_agent - for pricing inquiries, demos, consultations, contact requests, showing buying intent, partnership opportunities

Return ONLY the JSON. No extra text."""
                },
                {"role": "user", "content": question}
            ],
            temperature=0.0,
            max_tokens=100              # ← Classification needs very few tokens
        )
        try:
            return json.loads(response.choices[0].message.content.strip())
        except:
            return {
                "intent": "General Chat",
                "tone":   "Casual",
                "task":   "General conversation",
                "agent":  "general_agent"
            }

    async def embed():
        return await get_embedding_async(question)

    # ✅ Run BOTH at the same time
    classification, embedding = await asyncio.gather(classify(), embed())
    return classification, embedding


# ─────────────────────────────────────────
# STEP 5 — Pinecone Retrieval (uses pre-computed embedding)
# ─────────────────────────────────────────
def retrieve_context(embedding):
    results = index.query(
        vector=embedding,
        top_k=3,                        # ← Reduced from 5 to 3 for speed
        include_metadata=True
    )

    context_parts = []
    sources = []
    for match in results["matches"]:
        meta = match["metadata"]
        context_parts.append(meta["text"])
        if meta["source"] not in sources:
            sources.append(meta["source"])

    return "\n\n".join(context_parts), sources


# ─────────────────────────────────────────
# STEP 6 — Agent Response (Async, gpt-4o-mini where suitable)
# ─────────────────────────────────────────
async def get_agent_response_async(agent: str, question: str, context: str = "") -> str:

    if agent == "general_agent":
        needs_context = any(kw in question.lower() for kw in
                            ['neobram', 'company', 'about', 'who are you', 'what do you do'])
        if needs_context and context:
            user_prompt = f'CONTEXT:\n"""\n{context}\n"""\n\nQUESTION: {question}\n\nProvide a trustworthy response using the context when relevant.'
        else:
            user_prompt = question
        temperature = 0.3

    elif agent == "qa_agent":
        user_prompt = f'CONTEXT FROM NEOBRAM.AI:\n"""\n{context}\n"""\n\nQUESTION: {question}\n\nANSWER (use only the context above):'
        temperature = 0.0

    else:  # sales_agent
        user_prompt = f'CONTEXT FROM NEOBRAM.AI:\n"""\n{context}\n"""\n\nCUSTOMER QUERY: {question}\n\nProvide a sales-focused response that addresses their needs and guides them to next steps:'
        temperature = 0.2

    response = await async_client.chat.completions.create(
        model="gpt-4o-mini",            # ← FASTER model for all agents
        messages=[
            {"role": "system", "content": AGENT_PROMPTS[agent]},
            {"role": "user",   "content": user_prompt}
        ],
        temperature=temperature,
        max_tokens=500                  # ← Cap tokens to avoid overly long slow responses
    )

    return response.choices[0].message.content.strip()


# ─────────────────────────────────────────
# STEP 7 — OPTIMIZED Graph Nodes (wrap async into sync for LangGraph)
# ─────────────────────────────────────────

# Shared state to pass embedding between nodes (avoids re-computing)
_embedding_cache = {}

def classifier_node(state: AgentState) -> AgentState:
    print(f"🔍 Classifier Node (parallel) — Question: {state['question']}")

    # Run classifier + embedding in parallel
    classification, embedding = asyncio.run(
        classify_and_embed_parallel(state["question"])
    )

    # Cache embedding by question for retriever nodes
    _embedding_cache[state["question"]] = embedding

    print(f"✅ Classified as: {classification}")
    return {
        **state,
        "intent":         classification.get("intent"),
        "tone":           classification.get("tone"),
        "task":           classification.get("task"),
        "agent":          classification.get("agent"),
        "classification": classification
    }


def retriever_node(state: AgentState) -> AgentState:
    print(f"🔎 Retriever Node — Using cached embedding...")

    # ✅ Reuse embedding computed in classifier_node — no extra API call
    embedding = _embedding_cache.get(state["question"])
    if embedding is None:
        embedding = get_embedding(state["question"])

    context, sources = retrieve_context(embedding)
    print(f"✅ Found {len(sources)} sources")

    return {**state, "context": context, "sources": sources}


def general_agent_node(state: AgentState) -> AgentState:
    print("💬 General Agent Node")
    answer = asyncio.run(
        get_agent_response_async("general_agent", state["question"], state.get("context", ""))
    )
    return {**state, "answer": answer, "sources": state.get("sources", [])}


def qa_agent_node(state: AgentState) -> AgentState:
    print("🤖 Q&A Agent Node")
    answer = asyncio.run(
        get_agent_response_async("qa_agent", state["question"], state.get("context", ""))
    )
    return {**state, "answer": answer}


def sales_agent_node(state: AgentState) -> AgentState:
    print("💼 Sales Agent Node")
    answer = asyncio.run(
        get_agent_response_async("sales_agent", state["question"], state.get("context", ""))
    )
    return {**state, "answer": answer}


# ─────────────────────────────────────────
# STEP 8 — Routing Logic (unchanged)
# ─────────────────────────────────────────
def route_after_classifier(state: AgentState) -> str:
    agent = state.get("agent", "general_agent")
    print(f"🔀 Routing to: {agent}")
    if agent == "general_agent":
        return "general"
    elif agent == "qa_agent":
        return "retrieve_qa"
    elif agent == "sales_agent":
        return "retrieve_sales"
    else:
        return "general"


# ─────────────────────────────────────────
# STEP 9 — Build LangGraph (structure unchanged)
# ─────────────────────────────────────────
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classifier",      classifier_node)
    graph.add_node("general",         general_agent_node)
    graph.add_node("retrieve_qa",     retriever_node)
    graph.add_node("retrieve_sales",  retriever_node)
    graph.add_node("qa",              qa_agent_node)
    graph.add_node("sales",           sales_agent_node)

    graph.set_entry_point("classifier")

    graph.add_conditional_edges(
        "classifier",
        route_after_classifier,
        {
            "general":        "general",
            "retrieve_qa":    "retrieve_qa",
            "retrieve_sales": "retrieve_sales"
        }
    )

    graph.add_edge("retrieve_qa",    "qa")
    graph.add_edge("retrieve_sales", "sales")

    graph.add_edge("general", END)
    graph.add_edge("qa",      END)
    graph.add_edge("sales",   END)

    return graph.compile()


neobram_graph = build_graph()
print("✅ LangGraph compiled successfully!")


# ─────────────────────────────────────────
# STEP 10 — Main Query Function (unchanged interface)
# ─────────────────────────────────────────
def query_chatbot(user_question: str):
    print(f"\n{'='*50}")
    print(f"📨 New Question: {user_question}")
    print(f"{'='*50}")

    result = neobram_graph.invoke({
        "question":       user_question,
        "intent":         None,
        "tone":           None,
        "task":           None,
        "agent":          None,
        "context":        None,
        "sources":        [],
        "answer":         None,
        "classification": None
    })

    print(f"✅ Answer generated!")
    print(f"{'='*50}\n")

    # Clean up embedding cache
    _embedding_cache.pop(user_question, None)

    return {
        "answer":         result.get("answer", "Sorry, I could not generate an answer."),
        "sources":        result.get("sources", []),
        "classification": result.get("classification", {})
    }


# ─────────────────────────────────────────
# OPTIONAL: Test
# ─────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        "Hello! What is NeoBram?",
        "Tell me about your AI consulting services",
        "I'm interested in a demo. How can I contact you?",
        "What industries do you serve?",
        "How much does it cost?"
    ]

    for query in test_queries:
        response = query_chatbot(query)
        print(f"Q: {query}")
        print(f"A: {response['answer']}")
        print(f"Agent: {response['classification'].get('agent')}")
        print(f"Sources: {response['sources']}\n")