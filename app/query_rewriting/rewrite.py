from langchain_core.output_parsers import StrOutputParser # pyright: ignore[reportMissingImports]
from langchain_core.prompts import PromptTemplate # pyright: ignore[reportMissingImports]

def rewrite_query(question, conversation, llm):
    # 1. Format your conversation history using the CORRECT method name
    formatted_history = conversation.get_recent_context() 
    
    # 2. Define the raw string WITHOUT making it an f-string
    raw_prompt = """
    Given the following conversation history and a user question, 
    rewrite the question to be a standalone question.
    
    Chat History:
    {chat_history}
    
    User Question:
    {question}
    
    Standalone Question:
    """
    
    # 3. Convert the raw string into a LangChain Runnable object
    prompt = PromptTemplate.from_template(raw_prompt)
    
    # 4. Create the LCEL chain
    chain = prompt | llm | StrOutputParser()
    
    # 5. Invoke it by passing a dictionary of the variables
    rewritten_query = chain.invoke({
        "chat_history": formatted_history,
        "question": question 
    })
    
    return rewritten_query