import json
import os
import random

random.seed(42)

out = []

first_names = [
    "John", "Alice", "Bob", "Priya", "David", "Sara", "Mike", "Ankit", "Neha", "Chris",
    "Emma", "Liam", "Olivia", "Noah", "Ava", "Ethan", "Sophia", "Mason", "Isabella", "James"
]
last_names = ["Smith", "Johnson", "Lee", "Patel", "Brown", "Davis", "Wilson", "Moore", "Taylor", "Anderson"]
companies = ["OpenAI", "Google", "Microsoft", "Amazon", "Meta", "Apple", "Netflix", "Tesla", "IBM", "Oracle"]
cities = ["New York", "San Francisco", "Seattle", "Austin", "Dallas", "Boston", "Chicago", "Denver", "Atlanta", "Miami"]
products = ["laptop", "phone", "tablet", "camera", "watch", "headphones", "speaker", "monitor", "keyboard", "printer"]
sentiments = [
    "I loved this product and would buy it again.",
    "This was the worst purchase I have made.",
    "It was okay, neither great nor terrible.",
    "Amazing experience and excellent quality.",
    "I am disappointed with the service.",
    "The movie was average and forgettable.",
    "Fantastic support and fast delivery.",
    "The item broke after one day.",
    "The meal was fine, nothing special.",
    "Absolutely wonderful and worth the money."
]
bad_json_templates = [
    '{name: "%s", age: %d, city: "%s"}',
    '{"name": "%s", age: %d, "city": "%s"}',
    '{"product": "%s", "price": %d, "in_stock": tru}',
    '{company: "%s", location: "%s"}',
    '{"a": 1 "b": 2}',
    '{"origin": "%s", "destination": "%s", "date": "2026-04-20", passengers: 2}',
    '{"user": "%s", "email": %s@example.com}',
    '{skills: ["python", "ml"], years: %d}',
    '{"price": %d, "currency": USD}',
    '{"city": "%s", "zip": 12345'
]
dates = ["2026-04-20","2026-05-05","2026-06-12","2026-07-01","2026-08-10","2026-09-15","2026-10-22","2026-11-03","2026-12-14","2027-01-08"]

for _ in range(100):
    first = random.choice(first_names)
    last = random.choice(last_names)
    name = f"{first} {last}"
    company = random.choice(companies)
    city = random.choice(cities)
    email = f"{first.lower()}.{last.lower()}@example.com"
    text = f"{name} works at {company} and lives in {city}. Their email is {email}."
    out.append({
        "task_type": "json_extraction",
        "instruction": "Extract the requested information from the text and return only valid JSON.",
        "input": f"Text: {text}",
        "schema_hint": "{\"name\": \"string\", \"company\": \"string\", \"city\": \"string\", \"email\": \"string\"}"
    })

for _ in range(100):
    product = random.choice(products)
    out.append({
        "task_type": "schema_generation",
        "instruction": "Generate a valid JSON object that follows the provided schema. Return only JSON.",
        "input": f"Schema: {{\"product\": \"string\", \"price\": \"number\", \"in_stock\": \"boolean\"}}. Create an example for a {product}.",
        "schema_hint": "{\"product\": \"string\", \"price\": \"number\", \"in_stock\": \"boolean\"}"
    })

for _ in range(100):
    text = random.choice(sentiments)
    out.append({
        "task_type": "json_classification",
        "instruction": "Classify the text into one of the allowed labels and return only valid JSON.",
        "input": f"Text: {text} Allowed labels: positive, negative, neutral.",
        "schema_hint": "{\"label\": \"positive|negative|neutral\"}"
    })

for _ in range(100):
    first = random.choice(first_names)
    city = random.choice(cities)
    company = random.choice(companies)
    product = random.choice(products)
    age = random.randint(21, 60)
    price = random.randint(50, 2000)
    origin = random.choice(cities)
    destination = random.choice([c for c in cities if c != origin])
    template = random.choice(bad_json_templates)
    vals = []
    specs = template.split("%")[1:]
    for s in specs:
        if s.startswith("s"):
            vals.append(random.choice([first, city, company, product, origin, destination]))
        elif s.startswith("d"):
            vals.append(random.choice([age, price, random.randint(1, 100)]))
    malformed = template % tuple(vals)
    out.append({
        "task_type": "json_repair",
        "instruction": "Fix the malformed JSON and return only valid corrected JSON.",
        "input": f"Malformed JSON: {malformed}",
        "schema_hint": "{\"fixed_json\": \"object\"}"
    })

for _ in range(100):
    origin = random.choice(cities)
    destination = random.choice([c for c in cities if c != origin])
    date = random.choice(dates)
    passengers = random.randint(1, 4)
    out.append({
        "task_type": "tool_call_args",
        "instruction": "Create a JSON object representing the function arguments. Return only valid JSON.",
        "input": f"Function: book_flight(origin, destination, date, passengers). User request: Book a flight from {origin} to {destination} for {date} for {passengers} passengers.",
        "schema_hint": "{\"origin\": \"string\", \"destination\": \"string\", \"date\": \"string\", \"passengers\": \"number\"}"
    })

os.makedirs("prompts", exist_ok=True)
with open("prompts/json_tasks_seed_expanded.json", "w") as f:
    json.dump(out, f, indent=2)

print("Saved", len(out), "prompts to prompts/json_tasks_seed_expanded.json")
