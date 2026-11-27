
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the pre-trained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Input sentence
sentence = "The cat sat on the mat"

# Generate embedding
embedding = model.encode(sentence)

print("=== PART 1: Embeddings ===")
print(f"Sentence : {sentence}")
print(f"Shape    : {embedding.shape}")
print(f"First 10 : {embedding[:10].round(3)}")
print()

#Part 2
import numpy as np

def cosine_similarity(a, b):
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )

pairs = [
    ("I love pizza", "Pizza is my favorite food"),
    ("The dog barked loudly", "A canine made a loud noise"),
    ("I love pizza", "The stock market crashed today"),
    ("How do I reset my password?", "I forgot my login credentials"),
]

print("=== PART 2: Similarity Scores ===")

for s1, s2 in pairs:
    e1, e2 = model.encode(s1), model.encode(s2)
    score = cosine_similarity(e1, e2)
    print(f"{score:.3f} | '{s1}' vs '{s2}'")

print()

#Part 3
import chromadb
client = chromadb.Client()

collection = client.create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"},
)
documents = [
    "Python is a popular programming language known for its readable syntax.",
    "Machine learning models learn patterns from data to make predictions.",
    "The Eiffel Tower is a wrought-iron landmark in Paris, France.",
    "Photosynthesis is how plants convert sunlight into chemical energy.",
    "A healthy diet includes vegetables, fruits, whole grains, and lean protein.",
    "The stock market lets investors buy and sell shares of public companies.",
    "Neural networks are inspired by the structure of the human brain.",
    "Regular exercise improves cardiovascular health and mental wellbeing.",
    "Climate change is driven largely by greenhouse gas emissions.",
    "Vector databases store embeddings so you can search by meaning.",
]
collection.add(
    ids=[f"doc_{i}" for i in range(len(documents))],
    documents=documents,
    embeddings=model.encode(documents).tolist(),
)

print("=== PART 3: Knowledge Base ===")
print(f"Stored {collection.count()} documents in ChromaDB")
print()

#Part 4
def search(query, n_results=3):

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
    )

    print(f"Query: '{query}'")

    for doc, dist in zip(
        results["documents"][0],
        results["distances"][0]
    ):
        similarity = 1 - dist
        print(f"  {similarity:.3f}  {doc}")

    print()


print("=== PART 4: Semantic Search ===")

search("How do computers learn from examples?")
search("Tell me about a famous tourist attraction in Europe")
search("What should I eat to stay fit?")
search("How do plants make food?")
