import pathlib
import requests
import httpx


from dotenv import load_dotenv
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import Literal
from langchain_openrouter import ChatOpenRouter

load_dotenv()

def log_request(request: httpx.Request):
    body = request.read().decode("utf-8")
    print("\n=== EXACT GEMINI REQUEST BODY ===")
    try:
        print(json.dumps(json.loads(body), indent=2))
    except Exception:
        print(body)
    print("=================================\n")

http_client = httpx.Client(event_hooks={"request": [log_request]})

url = "https://storage.googleapis.com/benchmarks-artifacts/chinook/Chinook.db"
local_path = pathlib.Path("Chinook.db")

if local_path.exists():
    print(f"{local_path} already exists, skipping download.")
else:
    response = requests.get(url, timeout=60)
    if response.status_code == 200:
        local_path.write_bytes(response.content)
        print(f"File downloaded and saved as {local_path}")
    else:
        print(f"Failed to download the file. Status code: {response.status_code}")


import sqlite3

con = sqlite3.connect("Chinook.db")
cursor = con.cursor()

cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]

print("Dialect: sqlite")
print(f"Available tables: {tables}")

cursor.execute("SELECT * FROM Artist LIMIT 5;")
print(f"Sample output: {cursor.fetchall()}")
con.close()

from langchain_core.tools import tool

model = ChatOpenRouter(model="openai/gpt-6-luna")

@tool
def get_db_tables() -> str:
    """Input is an empty string, output is comma seperated list of tables in database"""

    conn = sqlite3.connect("Chinook.db")
    print("get_db_tables")
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]
        print("get_db_tables completed")
        return ", ".join(tables)
    finally:
        conn.close()


@tool
def sql_db_table_schema(table_names: str) -> str:
    """Input to this tool is a comma seperated table names, output is Table schema along with the sample rows for these tabels.
    Make sure that table actually exists first by calling the get_db_tables.
    example inout: table1, table2. table3"""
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
        return "\n\n".join(results)
    finally:
        conn.close()

@tool
def sql_db_query(query: str) -> str:
    """Input is detaild and correct sql query, output is a result from the database.
    If query is not correct, the error message is returned.
    If an error is returned, rewrite the query, check the query and then try again.
    If you encounter an issue with Unknown column 'xxxx' in 'field list', use sql_db_schema to query the correct table fields."""
    conn = sqlite3.connect('chinook.db')
    print("sql_db_query")

    try:
        cursor = conn.cursor()
        cursor.execute(query)
        res = cursor.fetchall()
        print("sql_db_query completed")
        return str(res)
    finally:
        conn.close()

tool_list = [get_db_tables, sql_db_table_schema, sql_db_query]

get_schema = ToolNode([sql_db_table_schema], name="get_schema")
execute_query = ToolNode([sql_db_query], name="execute_query")

def list_tables(state: MessagesState):
    tool_call = {
        "name": "get_db_tables",
        "args": {},
        "id": "msg123",
        "type": "tool_call"
    }

    tool_call_messsage = AIMessage(content="", tool_calls=[tool_call])
    tool_message = get_db_tables.invoke(tool_call)
    # response = AIMessage(content=f"Available tables: {tool_message.content}")

    return {"messages": [tool_call_messsage, tool_message]}

def call_get_schema(state: MessagesState):
    print("call_get_schema")
    llm_with_tools = model.bind_tools([sql_db_table_schema], tool_choice="any")
    print(state["messages"])
    response = llm_with_tools.invoke(state["messages"])
    print("call_get_schema compleed")
    return {"messages": [response]}


generate_query_system_prompt = """
You are an agent designed to interact with a SQL database.
Given an input question, create a syntactically correct {dialect} query to run,
then look at the results of the query and return the answer. Unless the user
specifies a specific number of examples they wish to obtain, always limit your
query to at most {top_k} results.

You can order the results by a relevant column to return the most interesting
examples in the database. Never query for all the columns from a specific table,
only ask for the relevant columns given the question.

DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the database.
""".format(
    dialect="sqlite",
    top_k=5,
)


def generate_query(state: MessagesState):
    print("generate_query")
    system_msg = SystemMessage(content=generate_query_system_prompt)
    print(state["messages"][-2])
    print(state["messages"][-1])
    llm_with_tools = model.bind_tools([sql_db_query], tool_choice="any")
    response = llm_with_tools.invoke([system_msg] + state["messages"])
    print(f"generate_query completed: {response}")
    return {"messages": [response]}

check_query_system_prompt = """
You are a SQL expert with a strong attention to detail.
Double check the {dialect} query for common mistakes, including:
- Using NOT IN with NULL values
- Using UNION when UNION ALL should have been used
- Using BETWEEN for exclusive ranges
- Data type mismatch in predicates
- Properly quoting identifiers
- Using the correct number of arguments for functions
- Casting to the correct data type
- Using the proper columns for joins

If there are any of the above mistakes, rewrite the query. If there are no mistakes,
just reproduce the original query.

You will call the appropriate tool to execute the query after running this check.
""".format(dialect="sqlite")


def check_query(state: MessagesState):
    print("check_query")
    system_msg = SystemMessage(content=check_query_system_prompt)
    tool_call = state["messages"][-1].tool_calls[0]
    user_message = {"role": "user", "content": tool_call["args"]["query"]}

    llm_with_tools = model.bind_tools([sql_db_query])
    response = llm_with_tools.invoke([system_msg, user_message])
    response.id = state["messages"][-1].id

    print("check_query completed")
    return {"messages": [response]}


def should_continue(state: MessagesState) -> Literal['check_query', END]:
    last_msg = state["messages"][-1]
    if not last_msg.tool_calls:
        return END
    return "check_query"


builder = StateGraph(MessagesState)

builder.add_node(list_tables)
builder.add_node(call_get_schema)
builder.add_node(get_schema)
builder.add_node(generate_query)
builder.add_node(check_query)
builder.add_node(execute_query)


builder.add_edge(START, "list_tables")
builder.add_edge("list_tables", "call_get_schema")
builder.add_edge("call_get_schema", "get_schema")
builder.add_edge("get_schema", "generate_query")
builder.add_conditional_edges("generate_query", should_continue)
builder.add_edge("check_query", "execute_query")
builder.add_edge("generate_query", END)
builder.add_edge("execute_query", "generate_query")

agent = builder.compile()

question = "Which genre on average has the longest tracks?"

response = agent.invoke(
    {"messages": HumanMessage(content=question)}
)
for message in response["messages"]:
    message.pretty_print()

# final_state = stream.output