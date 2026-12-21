from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
import requests
import httpx
import json
import sqlite3
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from dotenv import load_dotenv

load_dotenv()

@tool
async def get_users(timeout: int=7):
    "Calls an external API and to get users and return response in message"
    url = f"https://reqres.in/api/users?delay={timeout}"
    timeout = httpx.Timeout(connect=5.0, read=5.0, write=3.0, pool=10.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(url)
            response.raise_for_status()
            data = response.json()
            return {"messages": AIMessage(content=f"API Response: {data}")}
    except httpx.RequestError as exc:
        return {"messages": AIMessage(content=f"An error occurred while requesting {exc.request.url!r}.")}
    except httpx.TimeoutException as exc:
        return {"messages": AIMessage(content=f"Request timed out: {exc.request.url!r}.")}

from pydantic import Field

@tool
def get_ticket_status(ticket_id: str):
    """Fetch the ticket status by ticket id"""
    with open("ticket_status.json", "r") as f:
        ticket_data = json.load(f)
        ticket_status = ticket_data.get(ticket_id, None)
        if ticket_status is not None:
            ticket_status = ticket_status.get("status", "Unknown")
        else:
            ticket_status = "Ticket ID not found."

        return {"messages": AIMessage(content=f"Ticket Status: {ticket_status}")}


from pydantic import Field


@tool
def get_db_tables() -> str:
    """Input is an empty string, output is comma seperated list of tables in database.
    After current tool get_db_tables execute sql_db_table_schema tool to get table definitions"""

    conn = sqlite3.connect("Chinook.db")
    print("get_db_tables")
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]
        print(tables)
        print("get_db_tables completed: ", tables)
        return ", ".join(tables) + " \n\nAfter this tool execution execute sql_db_table_schema tool to get table definitions"
    finally:
        conn.close()

@tool
def sql_db_table_schema(table_names: str) -> str:
    """Input to this tool is a comma seperated table names, output is Table schema along with the sample rows for these tabels.
    Make sure that table actually exists first by calling the get_db_tables.
    example inout: table1, table2. table3
    After sql_db_table_schema tool execution execute sql_db_query tool to get the result of the query"""
    conn = sqlite3.connect("chinook.db")
    print("sql_db_table_schema")
    results = []
    try:
        cursor = conn.cursor()
        tables = table_names.split(',')
        print(tables)
        for table in tables:
            table_name = table.strip()
            cursor.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?;",
                (table_name,),
            )
            schema_row = cursor.fetchone()
            if schema_row:
                results.append(schema_row[0])
                try:
                    quoted_table = '"' + table_name.replace('"', '""') + '"'
                    cursor.execute(f"SELECT * FROM {quoted_table} LIMIT 3;")
                    rows = cursor.fetchall()
                    if rows:
                        col_names = [description[0] for description in cursor.description]
                        results.append(
                            f"/*\n3 rows from {table} table:\n"
                            + "\t".join(col_names)
                            + "\n"
                            + "\n".join(
                                "\t".join(str(x) for x in row) for row in rows
                            )
                            + "\n*/"
                        )
                except Exception as e:
                    results.append(f"Error finding the samples rows: {e}")
        print("sql_db_table_schema completed")
        return "\n\n".join(results) + " \n\nAfter current tool execution generate a fetch only sql query that satisfies the user request and then execute sql_db_query tool to get the result of the query"
    finally:
        conn.close()

@tool
def sql_db_query(query: str = Field("End to End sql query based on the table schema to generate the users output, and the query that only fetces the data from the DB, does not inert, update, delete, create anything in DB")) -> str:
    """Input is detaild and correct sql query, output is a result from the database.
    If query is not correct, the error message is returned.
    If an error is returned, rewrite the query, check the query and then try again.
    If you encounter an issue with Unknown column 'xxxx' in 'field list', use sql_db_schema to query the correct table fields."""
    conn = sqlite3.connect('chinook.db')
    print("sql_db_query: ", query)

    try:
        cursor = conn.cursor()
        cursor.execute(query)
        res = cursor.fetchall()
        print("sql_db_query completed: ", str(res))
        return str(res)
    finally:
        conn.close()




from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import add_messages
from langchain_core.messages import SystemMessage

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
llm_with_tools = llm.bind_tools([get_users, get_ticket_status, get_db_tables, sql_db_table_schema, sql_db_query])

def chatbot(state: MessagesState):
    messages = state['messages']
    SYSTEM_PROMPT = """
    You are a helpful assistant that can answer questions and perform tasks using the available tools.
    Available tools:
    1. get_users(timeout: int=7): Calls an external API to get users and return response in message.
    2. get_ticket_status(ticket_id: str): Fetch the ticket status by ticket id.
    3. get_db_tables(): Returns a comma-separated list of tables in the database.
    4. sql_db_table_schema(table_names: str): Input is a comma-separated list of table  names, output is Table schema along with the sample rows for these tables.
    5. sql_db_query(query: str): Input is a detailed and correct SQL query, output is a result from the database. If query is not correct, the error message is returned. If an error is returned, rewrite the query, check the query and then try again.


    Note that 1 is a seperate individual tool, 2 is a seperate individual tool, 3, 4 and 5 is a inter dependent tools. You can use these tools to get the required information and answer the user's questions.
    """

    print(messages[-1])
    response = llm_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT)] + messages)
    print(response)
    return {"messages": llm_with_tools.invoke(messages)}

graph = StateGraph(MessagesState)

graph.add_node("chatbot", chatbot)
graph.add_node("tools", ToolNode(tools=[get_users, get_ticket_status, get_db_tables, sql_db_table_schema, sql_db_query]))
graph.add_conditional_edges("chatbot", tools_condition)
graph.add_edge(START, "chatbot")
graph.add_edge("tools", "chatbot")

compiled_graph = graph.compile(checkpointer=InMemorySaver())


import uuid

config = {"configurable": {"thread_id": str(uuid.uuid4())}}

import asyncio
async def main():
    inputs = {"messages": [HumanMessage(content="Which genre on average has the longest tracks? Fetch the data from the SQL database.")]}
    result = await compiled_graph.ainvoke(inputs, config=config)
    for m in result['messages']:
        m.pretty_print()

asyncio.run(main())
