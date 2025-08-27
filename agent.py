import json
import logging
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import re
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from datetime import datetime

class Tool:
    def __init__(self, name: str, timeout: float = 5.0):
        self.name = name
        self.timeout = timeout
        
    def execute(self, *args, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError

class Calculator(Tool):
    def __init__(self):
        super().__init__("Calculator", timeout=1.0)
    
    def execute(self, expression: str) -> Dict[str, Any]:
        try:
            # Check for average calculation
            avg_match = re.match(r'average\s*of\s*\[([\d\s,]+)\]', expression.lower())
            if avg_match:
                numbers = [float(n.strip()) for n in avg_match.group(1).split(',')]
                if not numbers:
                    return {"status": "error", "message": "No numbers provided for average"}
                result = sum(numbers) / len(numbers)
                return {"status": "success", "result": result}
            
            # Safely evaluate other mathematical expressions
            allowed_names = {"abs": abs, "float": float, "int": int}
            code = compile(expression, "<string>", "eval")
            for name in code.co_names:
                if name not in allowed_names:
                    raise NameError(f"Use of {name} not allowed")
            result = eval(code, {"__builtins__": {}}, allowed_names)
            return {"status": "success", "result": result}
        except Exception as e:
            return {"status": "error", "message": str(e)}

class StringTools(Tool):
    def __init__(self):
        super().__init__("StringTools", timeout=1.0)
    
    def execute(self, text: str, operation: str) -> Dict[str, Any]:
        try:
            if operation == "extract_numbers":
                numbers = re.findall(r'\d+(?:\.\d+)?', text)
                return {"status": "success", "result": [float(n) for n in numbers]}
            elif operation == "extract_percentages":
                percentages = re.findall(r'\d+(?:\.\d+)?%', text)
                return {"status": "success", "result": [p.rstrip('%') for p in percentages]}
            else:
                return {"status": "error", "message": f"Unknown operation: {operation}"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

class PolicyLookup(Tool):
    def __init__(self, kb_path: str):
        super().__init__("PolicyLookup", timeout=1.0)
        self.policy_index = {}
        self.load_policies(kb_path)
    
    def load_policies(self, kb_path: str):
        with open(kb_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Parse documents
        docs = re.findall(r'\[DOC-\d+\].*?(?=\[DOC-\d+\]|$)', content, re.DOTALL)
        for doc in docs:
            title_match = re.search(r'Title: (.+?)\nText: (.+)', doc)
            if title_match:
                title = title_match.group(1).strip().lower()
                text = title_match.group(2).strip()
                # Index by policy keywords
                keywords = ["policy", "rule", "guideline", "procedure", "faq", "working hours", "reimbursement"]
                if any(keyword in title.lower() for keyword in keywords):
                    self.policy_index[title] = text
    
    def execute(self, query: str) -> Dict[str, Any]:
        try:
            # Look for exact matches in policy titles
            query = query.lower()
            matches = []
            for title, text in self.policy_index.items():
                if any(word in title for word in query.split()):
                    matches.append({"title": title, "text": text})
            
            if matches:
                return {"status": "success", "result": matches}
            return {"status": "error", "message": "No matching policy found"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

class KnowledgeBase:
    def __init__(self, kb_path: str):
        self.kb_path = kb_path
        self.documents = []
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.load_kb()
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text by replacing special characters and standardizing quotes"""
        # Replace common special character sequences
        replacements = {
            'â€™': "'",  # Smart single quote
            'â€"': "-",  # En dash
            'â€"': "-",  # Em dash
            'â€œ': '"',  # Smart left double quote
            'â€': '"',   # Smart right double quote
            '…': '...',  # Ellipsis
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text
        
    def load_kb(self):
        with open(self.kb_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Parse documents and normalize text
        docs = re.findall(r'\[DOC-\d+\].*?(?=\[DOC-\d+\]|$)', content, re.DOTALL)
        for doc in docs:
            title_match = re.search(r'Title: (.+?)\nText: (.+)', doc)
            if title_match:
                # Normalize special characters
                title = self._normalize_text(title_match.group(1).strip())
                text = self._normalize_text(title_match.group(2).strip())
                self.documents.append({
                    'title': title,
                    'text': text
                })
        
        # Create FAISS index
        texts = [f"{doc['title']} {doc['text']}" for doc in self.documents]
        embeddings = self.model.encode(texts)
        dimension = embeddings.shape[1]
        
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
    
    def search(self, query: str, k: int = 1) -> List[Dict[str, str]]:
        query_vector = self.model.encode([query])
        D, I = self.index.search(query_vector.astype('float32'), k)
        
        results = []
        for idx, distance in zip(I[0], D[0]):
            if idx != -1 and distance < 2.0:  # Only include if similarity is good enough
                results.append(self.documents[idx])
        return results

class QueryRouter:
    def __init__(self, kb_path: str):
        self.tools = {
            'calculator': Calculator(),
            'string_tools': StringTools(),
            'policy_lookup': PolicyLookup(kb_path)
        }
    
    def analyze_query(self, query: str) -> List[Dict[str, Any]]:
        results = []
        
        # Check for policy-related queries first
        policy_keywords = ["policy", "rule", "guideline", "procedure", "faq", "working hours", "reimbursement"]
        if any(keyword in query.lower() for keyword in policy_keywords):
            results.append({
                'tool': 'policy_lookup',
                'reason': 'Policy or procedure query',
                'query': query
            })
            return results  # Return early since policy lookup is authoritative
        
        # Check for direct calculations and special calculations
        calc_patterns = [
            r'[\d\s\+\-\*\/\(\)]+\s*=\s*\?',  # Pattern with equals sign
            r'compute:?\s*([\d\s\+\-\*\/\(\)]+)(?:\s+and|\s*$)',  # Pattern with "compute" keyword
            r'compute:?\s*(average\s*of\s*\[\d+(?:\s*,\s*\d+)*\])'  # Pattern for average calculation
        ]
        
        for pattern in calc_patterns:
            calc_matches = re.finditer(pattern, query, re.IGNORECASE)
            for match in calc_matches:
                expr = match.group(1) if len(match.groups()) > 0 else match.group(0)
                # Clean up the expression
                expr = re.sub(r'=\s*\?', '', expr).strip()
                reason = 'Average calculation' if 'average' in expr.lower() else 'Direct calculation'
                results.append({
                    'tool': 'calculator',
                    'reason': reason,
                    'expression': expr
                })
        
        # Check for percentage calculations
        percent_matches = re.finditer(r'(\d+)%\s*of\s*(\d+)', query)
        for match in percent_matches:
            percent, number = match.groups()
            expression = f"({percent} * {number}) / 100"
            results.append({
                'tool': 'calculator',
                'reason': 'Percentage calculation',
                'expression': expression
            })
        
        # Only use string tools if explicitly requested
        if re.search(r'(extract|find|get).*(numbers?|percentages?|\d+%)', query, re.IGNORECASE):
            if not any(r['tool'] == 'calculator' for r in results):
                results.append({
                    'tool': 'string_tools',
                    'reason': 'Explicit number extraction request'
                })
        
        # If no specific tools identified, default to knowledge base lookup
        if not results:
            results.append({
                'tool': 'retriever',
                'reason': 'General knowledge query'
            })
        
        return results

@dataclass
class Step:
    tool: str
    params: Dict[str, Any]
    reason: str

class Planner:
    def __init__(self, router: QueryRouter):
        self.router = router
    
    def create_plan(self, query: str) -> List[Step]:
        tool_suggestions = self.router.analyze_query(query)
        steps = []
        
        for suggestion in tool_suggestions:
            if suggestion['tool'] == 'calculator':
                if 'expression' in suggestion:
                    # Handle pre-processed expression from router
                    expression = suggestion['expression']
                    if '=' in expression:
                        expression = expression.split('=')[0]
                    steps.append(Step(
                        tool='calculator',
                        params={'expression': expression.strip()},
                        reason=suggestion['reason']
                    ))
                else:
                    # Fallback to old behavior
                    expression = re.search(r'([\d\s\+\-\*\/\(\)]+)=', query).group(1)
                    steps.append(Step(
                        tool='calculator',
                        params={'expression': expression.strip()},
                        reason=suggestion['reason']
                    ))
            elif suggestion['tool'] == 'string_tools':
                operation = 'extract_numbers'
                if 'percentage' in query.lower():
                    operation = 'extract_percentages'
                steps.append(Step(
                    tool='string_tools',
                    params={'text': query, 'operation': operation},
                    reason=suggestion['reason']
                ))
            else:  # retriever
                steps.append(Step(
                    tool='retriever',
                    params={'query': query, 'k': 1},
                    reason=suggestion['reason']
                ))
        
        return steps

class ExecutionEngine:
    def __init__(self, kb: KnowledgeBase, tools: Dict[str, Tool], max_retries: int = 3):
        self.kb = kb
        self.tools = tools
        self.max_retries = max_retries
        self.cache = {}
    
    def _get_cache_key(self, tool: str, params: Dict[str, Any]) -> str:
        return f"{tool}:{json.dumps(params, sort_keys=True)}"
    
    def execute_step(self, step: Step) -> Dict[str, Any]:
        cache_key = self._get_cache_key(step.tool, step.params)
        
        # Check cache
        if cache_key in self.cache:
            return {
                'status': 'success',
                'result': self.cache[cache_key],
                'from_cache': True
            }
        
        retries = 0
        while retries < self.max_retries:
            try:
                if step.tool == 'retriever':
                    result = {
                        'status': 'success',
                        'result': self.kb.search(**step.params)
                    }
                else:
                    result = self.tools[step.tool].execute(**step.params)
                
                # Cache successful results
                if result.get('status') == 'success':
                    self.cache[cache_key] = result['result']
                    return result
                
            except Exception as e:
                if retries == self.max_retries - 1:
                    return {'status': 'error', 'message': str(e)}
            
            retries += 1
            time.sleep(0.5 * retries)  # Exponential backoff
        
        return {'status': 'error', 'message': 'Max retries exceeded'}

class Logger:
    def __init__(self, log_file: str = 'logs.json'):
        self.log_file = log_file
        self.current_log = None
        self.logs = []
    
    def start_query(self, query: str):
        self.current_log = {
            'query': query,
            'timestamp': datetime.now().isoformat(),
            'stages': []
        }
    
    def log_stage(self, stage: str, details: Dict[str, Any]):
        if self.current_log is None:
            raise ValueError("No active query log")
        
        self.current_log['stages'].append({
            'stage': stage,
            'timestamp': datetime.now().isoformat(),
            'details': details
        })
    
    def end_query(self, final_answer: str):
        if self.current_log is None:
            raise ValueError("No active query log")
        
        self.current_log['final_answer'] = final_answer
        self.logs.append(self.current_log)
        self.current_log = None
        
        # Write to file
        with open(self.log_file, 'w') as f:
            json.dump(self.logs, f, indent=2)

class Agent:
    def __init__(self, kb_path: str):
        self.kb = KnowledgeBase(kb_path)
        self.router = QueryRouter(kb_path)
        self.planner = Planner(self.router)
        self.executor = ExecutionEngine(
            kb=self.kb,
            tools=self.router.tools
        )
        self.logger = Logger()
    
    def process_query(self, query: str) -> str:
        # Normalize the query text
        query = self.kb._normalize_text(query)
        
        self.logger.start_query(query)
        
        # Create plan
        plan = self.planner.create_plan(query)
        self.logger.log_stage('planning', {
            'steps': [{'tool': step.tool, 'params': step.params, 'reason': step.reason} 
                     for step in plan]
        })
        
        # Execute all steps for calculations
        results = []
        for step in plan:
            result = self.executor.execute_step(step)
            self.logger.log_stage('execution', {
                'tool': step.tool,
                'result': result
            })
            results.append(result)
        
        # Generate answer
        final_answer = self._generate_compound_answer(results)
        self.logger.end_query(final_answer)
        return final_answer
        
        return "Sorry, I couldn't process your query."
    
    def _generate_compound_answer(self, results: List[Dict[str, Any]]) -> str:
        if not results:
            return "No results found."
        
        calculation_results = []
        kb_results = []
        extraction_results = []
        
        for result in results:
            if result.get('status') != 'success':
                continue
                
            if isinstance(result['result'], list):
                if all(isinstance(x, dict) for x in result['result']):
                    # Knowledge base results
                    if result['result']:
                        kb_results.append(result['result'][0]['text'])
                else:
                    # String tools results - only include if explicitly requested
                    if any(step['reason'] == 'Explicit number extraction request' for step in self.current_plan):
                        extraction_results.append(f"Found values: {', '.join(map(str, result['result']))}")
            else:
                # Calculator results
                calculation_results.append(result['result'])
        
        # Format the answer based on query type
        if calculation_results:
            if len(calculation_results) == 1:
                return f"Result: {calculation_results[0]}"
            elif len(calculation_results) == 2:
                return f"First calculation: {calculation_results[0]} | Second calculation: {calculation_results[1]}"
            else:
                return "Results: " + " | ".join(str(r) for r in calculation_results)
        
        if kb_results:
            return kb_results[0]
            
        if extraction_results:
            return extraction_results[0]
            
        return "No relevant results found."

def main():
    # Initialize agent
    agent = Agent('knowledgeBase.txt')
    
    print("\nLLUMO AI Assistant")
    print("=================")
    print("Type 'exit' or 'quit' to end the session")
    print("- Ask any question")
    
    while True:
        try:
            # Get user input
            query = input("\nEnter your query: ").strip()
            
            # Check for exit command
            if query.lower() in ['exit', 'quit']:
                print("\nThank you for using LLUMO AI Assistant. Goodbye!")
                break
            
            # Skip empty queries
            if not query:
                print("Please enter a query.")
                continue
            
            # Process the query
            print("\nProcessing your query...")
            answer = agent.process_query(query)
            print(f"Answer: {answer}")
            
        except KeyboardInterrupt:
            print("\n\nSession interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError processing query: {str(e)}")
            print("Please try again.")

if __name__ == "__main__":
    main()
