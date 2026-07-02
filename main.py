import time
from typing import List, Literal

import pandas as pd
import requests
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError
from pydantic import BaseModel, Field

load_dotenv()


# 1. Use Multi Entity Analysis for better parsing of large text bodies, such as newspaper articles, research papers, or long-form content. This allows the model to identify and extract multiple entities, sentiments, and relationships within the text, providing a more comprehensive analysis.
class EntitySentiment(BaseModel):
    entity: str = Field(
        description="The person, company, country or concept being discussed (eg. 'Bank of England', 'Donald Trump', 'Keir Starmer', etc.)."
    )
    sentiment: Literal["Positive", "Negative", "Neutral"]
    impact_explanation: str = Field(
        description="Brief explanation of how this entity is affected or portrayed in this article."
    )


class ArticleAnalysis(BaseModel):
    overall_tonality: Literal[
        "Objective/Neutral", "Biased/Opinionated", "Sensationalist/Clickbait"
    ]
    primary_theme: str = Field(
        description="The main topic of the article (e.g. 'Politics', 'Technology', 'Health', etc.)"
    )
    summary: str = Field(
        description="A concise 2-sentence executive summary of the article."
    )
    tracked_entities: List[EntitySentiment] = Field(
        description="A list of key entities mentioned and their specific sentiment tracking."
    )


def get_clean_article_text(url: str) -> str:
    # Adding https://r.jina.ai in front of any URL converts it to clean text
    jina_url = f"https://r.jina.ai/{url}"
    response = requests.get(jina_url)
    return response.text


# 2. Initialise the client
client = genai.Client()


def analyse_text_retry_loop(text: str, max_retries: int = 5) -> ArticleAnalysis:
    delay = 1  # Initial delay in seconds

    for attempt in range(max_retries):
        try:
            # Attempt API call
            return analyse_text_sentiment(text)

        except ServerError as e:
            # Catch 503 (High Server Demand) errors specifically
            if e.code == 503 and attempt < max_retries - 1:
                print(f"Server busy, retrying in {delay} seconds...")
                time.sleep(delay)
                delay *= 2  # Exponential backoff
            else:
                raise e  # If it fails after max_retries raise the error

        except Exception as e:
            # Catch all other exceptions and raise them
            raise e


def analyse_text_sentiment(text: str) -> ArticleAnalysis:

    prompt = f"Analyse the sentiment of the following text: \n\n'{text}'"

    # Use gemini-2.5-flash as it is fast, cheap and suited for pure language based tasks.
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            # Force the model to strictly follow the pydantic schema defined above
            response_mime_type="application/json",
            response_schema=ArticleAnalysis,
            temperature=0.1,  # Low temperature to reduce randomness in the output
        ),
    )

    # The SDK automatically validates and parses the JSON into our pydantic model
    return response.parsed


if __name__ == "__main__":
    # Mock dataset representing customer feedback
    url = input("Enter the URL of the article to analyze: ")
    article_text = get_clean_article_text(url)

    analysis = analyse_text_retry_loop(article_text)
    results = pd.DataFrame(
        {
            "overall_tonality": analysis.overall_tonality,
            "primary_theme": analysis.primary_theme,
            "summary": analysis.summary,
            "tracked_entities": analysis.tracked_entities,
        }
    )

    print(results.to_string())
    results.to_csv("article_analysis_results.csv", index=False)
