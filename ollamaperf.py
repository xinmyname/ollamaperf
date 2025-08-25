import argparse
import ollama

from dataclasses import dataclass

@dataclass
class FilmResult:
    title: str
    summary: str
    summary_thinking_tokens: int
    summary_response_tokens: int
    summary_duration_seconds: float

def main():
    parser = argparse.ArgumentParser(description="Summarize films using Ollama.")
    parser.add_argument("--model", required=True, help="Ollama model name (e.g., gemma3:4b)")
    parser.add_argument("--show-summary", action="store_true", help="Print the film summary after each request")
    args = parser.parse_args()

    films = get_films()
    results = []

    ollama_client = ollama.OllamaClient(model_name=args.model)

    grand_total_tokens: int = 0
    grand_total_seconds: float = 0

    for film in films:
        title, year = film

        print(f"{title} ({year}) ... ", end="", flush=True)

        prompt = f"Without mentioning the name of the film, or any of its characters, give me a one paragraph summary of the film {title} ({year})."
        response = ollama_client.generate(prompt) #, status_callback=lambda status: print(status))

        total_tokens = response.thinking_tokens + response.response_tokens
        tps = total_tokens / response.duration_seconds if response.duration_seconds > 0 else 0.0

        print(f"{response.duration_seconds:.1f}s {response.thinking_tokens} thinking tokens {response.response_tokens} response tokens {tps:.2f} tokens/sec")

        if args.show_summary:
            print()
            print(response.text)
            print()

        results.append(FilmResult(
            title=title,
            summary=response.text,
            summary_thinking_tokens=response.thinking_tokens,
            summary_response_tokens=response.response_tokens,
            summary_duration_seconds=response.duration_seconds
        ))

        grand_total_tokens += total_tokens
        grand_total_seconds += response.duration_seconds

    gttps: float = grand_total_tokens / grand_total_seconds if grand_total_seconds > 0 else 0.0
    print()
    print(f"{gttps:.2f} tokens/sec")

def get_films():
    return [
        ("The Dark Knight", 2008),
        ("The Godfather", 1972),
        ("Fight Club", 1999),
        ("Forrest Gump", 1994),
        ("Inception", 2010),
        ("Michael Clayton", 2007),
        ("Schindler's List", 1993),
        ("The Shawshank Redemption", 1994),
        ("The Silence of the Lambs", 1991),
        ("Star Wars", 1977),
    ]

if __name__ == "__main__":
    main()


