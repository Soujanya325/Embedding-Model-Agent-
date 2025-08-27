# LLUMO AI Multi-Agent System

This project implements a multi-agent system that can process user queries by coordinating between different specialized tools and logging all operations.

## Features

- Query processing and planning
- Intelligent tool routing
- Safe arithmetic calculations
- String manipulation and extraction
- Knowledge base retrieval with semantic search
- Comprehensive logging system
- Retry mechanism with exponential backoff
- Result caching

## Components

1. **Knowledge Base Manager**
   - Uses SentenceTransformer for semantic embeddings
   - FAISS index for efficient similarity search
   - Supports document title and text extraction

2. **Agent Tools**
   - Retriever: Semantic search in knowledge base
   - Calculator: Safe arithmetic evaluation
   - PolicyLookup: Direct KB access for policy/FAQ
   - StringTools: Pattern extraction (numbers, percentages)

3. **Query Router**
   - Analyzes query intent
   - Determines appropriate tool selection
   - Supports multi-tool coordination

4. **Execution Engine**
   - Handles tool execution with timeouts
   - Implements retry logic
   - Maintains result cache

5. **Logging System**
   - Structured JSON logging
   - Captures all execution stages
   - Includes timestamps and execution details

## Requirements

```
sentence-transformers
faiss-cpu
numpy
```

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install sentence-transformers faiss-cpu numpy
   ```

## Usage

1. Ensure you have the knowledge base file (`knowledgeBase.txt`) in the project directory
2. Open the Jupyter notebook `agent.ipynb`
3. Run all cells to initialize the system
4. Use the agent to process queries:

```python
agent = Agent('knowledgeBase.txt')
answer = agent.process_query("What is LLUMO AI?")
print(answer)
```

## Design Choices

1. **Retriever Implementation**
   - Using SentenceTransformer for semantic search instead of traditional keyword matching
   - FAISS for efficient similarity search in high-dimensional space
   - Allows for more natural language understanding

2. **Tool Architecture**
   - Base Tool class with timeout support
   - Each tool implements error handling
   - Consistent interface across all tools

3. **Execution Strategy**
   - Step-by-step execution with logging
   - Caching to avoid redundant computations
   - Retry mechanism for resilience

## Assumptions

1. Knowledge base format follows the [DOC-X] pattern with Title and Text fields
2. Queries are in English
3. Mathematical expressions are well-formed
4. Each tool operation should complete within reasonable timeout
5. Cache invalidation is not required within a single session

## Test Queries

The system has been tested with various queries including:
1. General knowledge queries ("What is LLUMO AI?")
2. Policy lookups ("What are the working hours?")
3. Mathematical calculations ("125 * 6 - 50 = ?")
4. Pattern extraction ("Extract the percentage from: 15% of 640 = 96")
5. FAQ queries ("How long does reimbursement take?")
