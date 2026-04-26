from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Callable, List, Tuple


LABELS = ("simple", "medium", "complex")
DOMAINS = ("factual", "reasoning", "coding", "conversational")


def build_simple_factual() -> str:
    subjects = [
        "the capital of Japan",
        "the boiling point of water in Celsius",
        "the largest planet in our solar system",
        "who wrote Pride and Prejudice",
        "the tallest mountain in the world",
        "the currency used in Canada",
        "the year the first iPhone was released",
        "what photosynthesis means",
        "how many continents there are",
        "what DNA stands for",
    ]
    styles = [
        "What is {subject}?",
        "Give me a quick answer: {subject}.",
        "Can you tell me {subject}?",
        "In one sentence, explain {subject}.",
    ]
    return random.choice(styles).format(subject=random.choice(subjects))


def build_simple_reasoning() -> str:
    prompts = [
        "If a train travels 60 km in 1 hour, what is its speed?",
        "A shop gives 10% off a $50 item. What is the final price?",
        "If today is Monday, what day will it be in 3 days?",
        "I have 12 apples and eat 4. How many are left?",
        "If x + 5 = 12, what is x?",
        "A rectangle has length 8 and width 3. What is its area?",
        "If a recipe needs 2 eggs per cake, how many eggs for 5 cakes?",
        "What is 15% of 200?",
        "A car uses 5 liters for 100 km. How much for 200 km?",
        "If one shirt costs $20, what is the cost of 4 shirts?",
    ]
    return random.choice(prompts)


def build_simple_coding() -> str:
    tasks = [
        "reverse a string in Python",
        "check if a number is even in JavaScript",
        "sort a list in ascending order in Python",
        "write a for loop from 1 to 10 in Java",
        "create a dictionary in Python",
        "print hello world in C++",
        "read a text file in Python",
        "define a function with two parameters in JavaScript",
        "convert a string to lowercase in Python",
        "get current date in Python",
    ]
    formats = [
        "Show a short code snippet to {task}.",
        "How do I {task}?",
        "Give me the simplest way to {task}.",
        "Write minimal code to {task}.",
    ]
    return random.choice(formats).format(task=random.choice(tasks))


def build_simple_conversational() -> str:
    prompts = [
        "Write a polite email asking for a meeting tomorrow.",
        "Suggest a friendly way to say thank you to my manager.",
        "How can I introduce myself in a professional chat?",
        "Give me a short apology message for replying late.",
        "Help me write a casual birthday wish for a friend.",
        "Draft a quick message to reschedule a call.",
        "What is a nice way to greet a new teammate?",
        "Can you suggest a short follow-up message after an interview?",
        "Write a kind response to someone who shared good news.",
        "Help me respond politely to a customer complaint.",
    ]
    return random.choice(prompts)


def build_medium_factual() -> str:
    topics = [
        ("renewable energy", "global adoption trends"),
        ("inflation", "consumer spending behavior"),
        ("remote work", "urban transportation patterns"),
        ("vaccination campaigns", "public health outcomes"),
        ("cloud computing", "startup cost structures"),
        ("electric vehicles", "charging infrastructure needs"),
        ("social media algorithms", "news consumption habits"),
        ("5G deployment", "industrial automation"),
        ("online education", "learning accessibility"),
        ("tourism policy", "local economies"),
    ]
    a, b = random.choice(topics)
    templates = [
        "Explain how {a} influences {b}, with 3 key points.",
        "Compare the impact of {a} on {b} in developed vs developing regions.",
        "Provide a concise overview of the relationship between {a} and {b}.",
        "Summarize recent patterns linking {a} and {b}.",
    ]
    return random.choice(templates).format(a=a, b=b)


def build_medium_reasoning() -> str:
    scenarios = [
        "a team has 6 engineers and 2 designers and needs to split into two balanced squads",
        "a store has rising demand but limited storage capacity",
        "a student has 4 exams in one week with different difficulty levels",
        "a startup must choose between hiring now or outsourcing for 6 months",
        "a city wants to reduce traffic congestion without increasing taxes",
        "a manager must prioritize 8 tasks with tight deadlines",
        "a family is planning a vacation with a fixed budget and three destination options",
        "a small business needs to improve customer retention with limited staff",
        "a nonprofit is deciding how to allocate donations across programs",
        "an app has declining user engagement after a redesign",
    ]
    asks = [
        "reason through the trade-offs and suggest the best approach",
        "analyze constraints and provide a step-by-step solution",
        "evaluate two strategies and justify one recommendation",
        "identify risks and propose a practical decision framework",
    ]
    return (
        f"Given that {random.choice(scenarios)}, "
        f"{random.choice(asks)}."
    )


def build_medium_coding() -> str:
    tasks = [
        "build a Python function that groups a list of dicts by a key",
        "write a JavaScript utility to debounce an input handler",
        "implement pagination logic for a REST API endpoint in Python",
        "refactor a nested loop into a more efficient approach",
        "parse a CSV file and compute summary statistics with pandas",
        "create a FastAPI endpoint with request validation and error handling",
        "write SQL to return top 5 products by monthly sales",
        "design a class in Python to manage a task queue",
        "build a regex-based validator for email and phone input",
        "add unit tests for a function that transforms JSON payloads",
    ]
    constraints = [
        "and explain time complexity",
        "with clear comments and edge-case handling",
        "using clean, modular structure",
        "and include a short example input/output",
    ]
    return f"{random.choice(tasks)} {random.choice(constraints)}."


def build_medium_conversational() -> str:
    situations = [
        "declining a job offer while keeping a positive relationship",
        "asking a client for missing project requirements",
        "giving constructive feedback to a teammate",
        "responding to a delayed delivery complaint",
        "requesting deadline extension from a professor",
        "announcing a pricing change to existing customers",
        "explaining a technical issue to non-technical stakeholders",
        "following up after a networking event",
        "addressing misunderstandings in a team chat",
        "negotiating meeting times across time zones",
    ]
    styles = [
        "Write a professional message for {situation}.",
        "Draft a clear and empathetic response for {situation}.",
        "Create two tone variants (formal and friendly) for {situation}.",
        "Help me phrase a concise message for {situation}.",
    ]
    return random.choice(styles).format(situation=random.choice(situations))


def build_complex_factual() -> str:
    topics = [
        "global semiconductor supply chains",
        "monetary policy transmission mechanisms",
        "climate adaptation financing models",
        "cross-border data regulation frameworks",
        "national cybersecurity resilience strategies",
        "urban housing affordability dynamics",
        "public transit decarbonization pathways",
        "long-term labor market automation effects",
        "healthcare workforce shortage drivers",
        "food security under climate volatility",
    ]
    asks = [
        "Provide a structured analysis with assumptions, causal links, and policy implications.",
        "Compare at least three regions and discuss trade-offs in detail.",
        "Synthesize evidence and produce a nuanced executive briefing.",
        "Develop a framework that includes stakeholders, risks, and measurable outcomes.",
    ]
    return f"Analyze {random.choice(topics)}. {random.choice(asks)}"


def build_complex_reasoning() -> str:
    prompts = [
        "Design an optimization strategy for allocating hospital staff across shifts with uncertain demand and fairness constraints.",
        "Propose a decision model for selecting suppliers under volatile prices, quality uncertainty, and geopolitical risk.",
        "Develop a multi-step reasoning plan to prioritize climate interventions under budget, political, and timeline constraints.",
        "Construct a robust argument evaluating whether a city should invest in rail, bus rapid transit, or mixed mobility systems.",
        "Create a formal reasoning approach to resolve conflicting product roadmap priorities from four departments.",
        "Build a scenario-based framework for cybersecurity incident response with incomplete information and cascading failures.",
        "Formulate a strategy to rebalance an investment portfolio during recession signals while controlling downside risk.",
        "Develop a constraint-based approach for school scheduling with teacher availability and classroom capacity conflicts.",
        "Design a policy evaluation method to compare universal basic income pilots across regions with different demographics.",
        "Reason through merger integration options balancing culture, systems interoperability, and customer retention.",
    ]
    return random.choice(prompts)


def build_complex_coding() -> str:
    prompts = [
        "Design a production-ready FastAPI service for asynchronous document ingestion, vector indexing, and semantic retrieval with retries and observability.",
        "Implement a scalable Python pipeline to process streaming events, detect anomalies in near real time, and persist enriched outputs.",
        "Create a modular ML training framework with config-driven experiments, cross-validation, model registry integration, and reproducibility guarantees.",
        "Build a robust data validation layer for nested JSON schemas with detailed error reporting and versioned compatibility rules.",
        "Write an end-to-end test strategy for a microservice architecture including contract tests, fault injection, and rollout safety checks.",
        "Develop a high-performance API caching solution with adaptive TTL, cache invalidation hooks, and concurrency-safe operations.",
        "Implement a resumable ETL workflow with checkpointing, idempotency, and dead-letter handling for failed records.",
        "Design an authorization subsystem with role- and attribute-based checks, audit logs, and policy simulation tools.",
        "Build a distributed task orchestration component with retries, backoff, rate limits, and workload prioritization.",
        "Create a feature store ingestion module that enforces schema evolution rules and supports point-in-time joins.",
    ]
    return random.choice(prompts)


def build_complex_conversational() -> str:
    prompts = [
        "Draft a negotiation strategy memo for resolving a contract dispute between a vendor and enterprise client while preserving long-term partnership.",
        "Write a diplomatic multi-part response to a public criticism thread that addresses concerns, clarifies facts, and restores trust.",
        "Compose a leadership communication plan for announcing layoffs with transparency, empathy, and actionable support resources.",
        "Prepare a difficult conversation script for addressing repeated underperformance with clear expectations and legal-safe wording.",
        "Create a conflict mediation dialogue between two senior team members with opposing priorities and high organizational impact.",
        "Draft a stakeholder update after a major outage covering root causes, mitigation timeline, and accountability commitments.",
        "Write a nuanced response to a customer escalation involving billing errors, SLA breaches, and reputational risk.",
        "Develop a cross-cultural communication guide for handling tense negotiations in a multinational project context.",
        "Create a board-level briefing narrative that explains a failed initiative and secures support for a corrective strategy.",
        "Draft a crisis communication sequence for social channels, press statements, and internal teams during a compliance incident.",
    ]
    return random.choice(prompts)


BUILDERS: dict[Tuple[str, str], Callable[[], str]] = {
    ("simple", "factual"): build_simple_factual,
    ("simple", "reasoning"): build_simple_reasoning,
    ("simple", "coding"): build_simple_coding,
    ("simple", "conversational"): build_simple_conversational,
    ("medium", "factual"): build_medium_factual,
    ("medium", "reasoning"): build_medium_reasoning,
    ("medium", "coding"): build_medium_coding,
    ("medium", "conversational"): build_medium_conversational,
    ("complex", "factual"): build_complex_factual,
    ("complex", "reasoning"): build_complex_reasoning,
    ("complex", "coding"): build_complex_coding,
    ("complex", "conversational"): build_complex_conversational,
}


def decorate_prompt(base_prompt: str, domain: str) -> str:
    """Add light stylistic variation to increase prompt diversity."""
    prefixes_by_domain = {
        "factual": ["Quick check:", "For reference,", "In brief,", "Fact-check:"],
        "reasoning": ["Think step by step:", "Reason briefly:", "Analyze this:", "Work this out:"],
        "coding": ["Coding task:", "Developer request:", "Implementation help:", "Code support:"],
        "conversational": ["Context:", "Please help me phrase this:", "Communication request:", "Draft this:"],
    }
    suffixes = [
        "Keep it concise.",
        "Give a direct answer.",
        "Include one short example.",
        "Use clear language.",
        "Prioritize practical guidance.",
        "Keep the tone natural.",
        "Return a structured response.",
        "Focus on key points only.",
    ]
    prefix = random.choice(prefixes_by_domain[domain])
    suffix = random.choice(suffixes)
    return f"{prefix} {base_prompt} {suffix}"


def make_dataset(samples_per_pair: int = 30, seed: int = 42) -> List[dict[str, str]]:
    """Generate a balanced synthetic prompt dataset.

    samples_per_pair=30 yields:
    3 labels * 4 domains * 30 = 360 rows
    """
    random.seed(seed)
    rows: List[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for label in LABELS:
        for domain in DOMAINS:
            builder = BUILDERS[(label, domain)]
            added = 0
            max_attempts = samples_per_pair * 20
            attempts = 0

            while added < samples_per_pair and attempts < max_attempts:
                attempts += 1
                base_prompt = builder().strip()
                prompt = decorate_prompt(base_prompt, domain)
                key = (prompt, label)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"prompt": prompt, "label": label})
                added += 1

            if added < samples_per_pair:
                raise RuntimeError(
                    f"Could not generate enough unique prompts for {label}/{domain}. "
                    f"Generated {added}."
                )

    random.shuffle(rows)
    return rows


def save_csv(rows: List[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["prompt", "label"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "prompts.csv"

    rows = make_dataset(samples_per_pair=30, seed=42)
    save_csv(rows, output_path)
    print(f"Saved {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()

