from langgraph.graph import StateGraph, MessagesState, START, END, add_messages
# from langchain_openrouter import ChatOpenRouter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_tavily import TavilySearch
from langgraph.types import Command
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel
from typing import Literal, List, Any
from dotenv import load_dotenv
from time import sleep


load_dotenv()


# llm = ChatOpenRouter(model="openai/gpt-6-luna")
# llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm = ChatOllama(model="gemma3")

class AgentState(MessagesState):
    topic: str
    research_notes: dict[str, Any]
    outline: str
    key_insights: list
    reference_links: List[str]
    blog: str


class AnalyserAgentSchema(BaseModel):
    outline: str
    key_insights: List[str]
    reference_links: List[str]


class SupervisorStateResonseSchema(BaseModel):
    next_agent: Literal["researcher", "analyser", "writer"]
    reasoning: str


def supervisor_node(state: AgentState):
    SUPERVISOR_PROMPT = f""""
    Act as an supervisor agent, your work is to manage work among the different subagents that we have created for the blog generation.
    We have these three agents - Researcher agent, Analyser agent, Writer agent.

    Your task is to manage workflow between these subagents in linear way.

    you will have a topic on which you need to write blog, for that you need to do research, analyse and then finally write the blog.
    First you need to do research, then based on the research you need to do analysis of the research and then finally you need to write the blog.

    your topic is - {state["topic"]}.
    Reasoning is a one liner reason why you will go to next particular agent and that reasoning should be as first person like i do not have any resources on me so i will first research on the given topic.
    Reasoning should not be more than 15 words.
    """
    result = llm.with_structured_output(SupervisorStateResonseSchema).invoke([SUPERVISOR_PROMPT] + state["messages"])
    print("--"*20 + "supervisor output" + "-"*20)
    return Command(goto=result.next_agent, update={"messages": AIMessage(content=result.reasoning)})


def researcher_node(state: AgentState):
    print("--"*20 + "Inside researcher node" + "--"*20)
    tavily_client = TavilySearch(max_results=20)
    response = tavily_client.invoke({"query": state["topic"]})
    return Command(goto="supervisor", update={"research_notes": response["results"], 
                                              "messages": [HumanMessage(content="Research is done and stored in state. Proceed to next step.", name="Researcher agent")]})

def analyser_node(state: AgentState):
    print("--"*20 + "inside analyser node" + "--"*20)
    ANALYST_PROMPT_TEMPLATE = PromptTemplate(template="""
    You are an professional analyst which reviews blog topic and its corresponding research notes.

    Here is the topic of the blog - {topic}
    Here is the research notes: {research_notes}

    Your task is to extract the key insights from the research notes provided to you and organise them to logical structure and outline.
    Also i want you to extract the links from the research notes and provide seperate reference links so it can be added to generated blog.

    Instructions:
    1. Outline should have 4-7 sections.
        - Start with "Introduction"
        - Flow logically from basic to advanced concepts
        - End with "Conclusion"
        - Are specific and informative
        - Cover all key aspects of the topic
    
    """, input_variables=["topic", "research_notes"])

    prompt = ANALYST_PROMPT_TEMPLATE.format_prompt(topic=state["topic"], research_notes=state["research_notes"])

    response = llm.with_structured_output(AnalyserAgentSchema).invoke(prompt)
    return Command(goto="supervisor", update={"messages": [HumanMessage(content="Analysis done and stored in state. Proceed to next step", name="Analysis agent")], 
                                              "outline": response.outline, "key_insights": response.key_insights, 
                                              "reference_links": response.reference_links})

def writer_node(state: AgentState):
    print("--"*20 + "insider writer node" + "--"*20)

    WRITER_PROMPT_TEMPLATE = PromptTemplate(template="""
    You are a professional blog writer.
    You need to write blog on this topic - {topic}

    You need to write blog in this given outline format - {outline}

    Here are the key insights for the topic - {key_insights}.

    Start blog with appropriate topic based on the content.

    At the end of the blog you need to add the links in bullet points format. Here are the reference links - {reference_links}
    Entire blog should be between 2500 - 5500 words. If topic is complex then keet blog length to 5000-5500 otherwise keep it near 2500-3000 words.

    Make sure to write blog in markdown format and Use all the features of Markdown so we get very rich blog in terms of view.
    Do not add any images or image place holders in the blog. 
    Also do not add any diagram that is generated using characters.
    Use all features of textual formatting only. Do not provide any images, images place holders, diagrams generated.

    Instructions:
    1. Write approximately 500 words for this section based on complexity:
    - Simple topics (length="simple"): ~400 words per section
    - Complex topics (length="complex"): ~600 words per section
    2. Use the research context to ensure accuracy and add depth
    3. Use the appropriate tone.
    4. Make it engaging and informative for the target audience
    5. Write in markdown format
    6. Use clear subheadings (###) if the section needs organization
    7. Start directly with the content (no need to repeat the section title as a heading)
    8. Include specific examples, data points, or insights from the context when relevant
    9. Include code block placeholders with prompts for code snippets and images wherever required
    10. Ensure smooth flow and readability
    11. Be factual and authoritative while remaining accessible
    12. Use inline links in the blog content as well as references both.
    13. Use inline links to highlight the reference in blog. It should not be too much or too low. Use it when necessary.
    14. When you need to add the inline links in the blog use (Word)[link] format so in MD preview we can get link over that word.

    Style Guidelines:
    - Use active voice
    - Vary sentence length for rhythm
    - Include transitions between paragraphs
    - Use bullet points or numbered lists when appropriate
    - Add emphasis with **bold** or *italic* sparingly

    Write ONLY the section content. Do not include meta-commentary, explanations, or the section title itself.
    At the end of the blog you need to add one more section of references. You need to put all the distinct reference links that you have found inside this section in bulletted point format.
    """, input_variables=["topic", "outline", "key_insights", "reference_links"])

    writer_prompt = WRITER_PROMPT_TEMPLATE.format_prompt(
        reference_links=state["reference_links"],
        key_insights=state["key_insights"],
        outline=state["outline"],
        topic=state["topic"]
    )

    response = llm.invoke(writer_prompt)
    print(response)

    with open(f'{state['topic']}.md', 'w') as file:
        file.write(response.content)
    return {"blog": response}


builder = StateGraph(AgentState)

builder.add_node("supervisor", supervisor_node)
builder.add_node("researcher", researcher_node)
builder.add_node("analyser", analyser_node)
builder.add_node("writer", writer_node)


builder.add_edge(START, "supervisor")
builder.add_edge("writer", END)

graph = builder.compile()

# messages = graph.invoke({"topic": "When to Use an Agent as a Tool vs. an Agent as a Sub-Agent"})

# print(messages["final_draft"])
