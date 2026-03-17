import os
from enum import Enum
from typing import Annotated, Literal

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field

load_dotenv()

class Summary(BaseModel):
    summary: str

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

summary_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert at creating accurate, concise 4-line summaries of text data. "
            "Produce exactly 4 lines, each a complete sentence (one sentence per line). "
            "Preserve key facts, numbers, names, and dates; avoid speculation, filler, and repetition. "
            "Use neutral tone and plain language. Do not add content that is not present in the input.",
        ),
        (
            "user",
            "Given input text data, provide a comprehensive summary in exactly 4 lines "
            "(4 sentences, one per line).\n\nInput text:\n{input_text}",
        ),
    ]
)

summary_chain = (
    summary_prompt
    | llm.with_structured_output(Summary)
    | RunnableLambda(lambda x: x.summary)
)

class SentimentLabel(str, Enum):
    positive = "positive"
    negative = "negative"
    nuetral = "nuetral"

    @property
    def emoji(self) -> str:
        return {
            SentimentLabel.positive: "😊",
            SentimentLabel.negative: "😞",
            SentimentLabel.nuetral: "😐",
        }[self]

class Sentiment(BaseModel):
    sentiment: Annotated[SentimentLabel, Field(description="Sentiment of the input text")]

   
sentiment_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert at analyzing sentiment from text data. "
            "Classify the sentiment as exactly one of: positive, negative, nuetral. "
        ),
        (
            "user",
            "Given input text data, classify the sentiment as exactly one of: positive, negative, nuetral. "
            "Input text:\n{input_text}",
        ),
    ]
)

sentiment_chain = (
    sentiment_prompt
    | llm.with_structured_output(Sentiment)
    | RunnableLambda(lambda x: x.sentiment)
)

combined_chain = RunnablePassthrough.assign(
    summary=summary_chain,
    sentiment=sentiment_chain,
)

def main():
    st.title("Text Summarizer and Sentiment Analyzer")
    input_text = st.text_area("Enter your text here:")
    generate = st.button("Generate summary & sentiment", type="primary")

    if generate:
        if not input_text or not input_text.strip():
            st.warning("Please enter some text first.")
            return

        with st.spinner("Generating..."):
            result = combined_chain.invoke({"input_text": input_text})

        st.subheader("Summary")
        st.write(result["summary"])

        st.subheader("Sentiment")
        sentiment = result["sentiment"]
        st.write(f"{sentiment.value} {sentiment.emoji}")

if __name__ == "__main__":
    main()