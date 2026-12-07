from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate

# prompt = PromptTemplate(template="You are an expert doctor with 30 years of service. I want you to explain {topic} in {word_count} words",
#                         input_variables=["topic", "word_count"])

# user_topic = input("\n Enter the topic: ")
# word_count = input("\n Enter the word count: ")

# formatted_prompt = prompt.format(topic=user_topic, word_count=word_count)
# print(formatted_prompt)


# examples = [{
#     "vehicle":"car",  "tyres_count": 4},
#     {"vehicle": "Tractor", "tyres_count": 4},
#     {"vehicle": "Bike", "tyres_count":2},
# ]

# example_prompt = PromptTemplate(
#     template="Vehicle: {vehicle} \n No. of tyres: {tyres_count}",
#     input_variables=["vehicle", "tyres_count"]
# )


# few_shot = FewShotPromptTemplate(
#     examples=examples,
#     example_prompt=example_prompt,
#     prefix="Understand the given pattern and then answer the query.",
#     suffix="Vehicle: {vehicle}",
#     input_variables=["vehicle"]
# )

# formatted_few_shot = few_shot.format(vehicle="Rickshaw")
# print(formatted_few_shot)

# few_shot.save("few_shot_temnplate.json")