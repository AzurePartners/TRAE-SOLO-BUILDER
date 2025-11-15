# Technical Architecture: Embedded Tool Calling & RAG Implementation

## 1. System Architecture Overview

### 1.1 High-Level Architecture

```mermaid
graph TD
    A[Frontend Client] -->|HTTP Requests| B[Flask Backend Port 7000]
    B -->|Tool Calls| C[Booking API Port 5050]
    C -->|Google Sheets API| D[Google Sheets Database]
    B -->|RAG Queries| E[Chroma Vector Store]
    B -->|LLM Requests| F[Gemini API]
    
    subgraph "Frontend Layer"
        A
    end
    
    subgraph "Backend Services"
        B
        C
    end
    
    subgraph "Data Layer"
        D
        E
    end
    
    subgraph "External APIs"
        F
    end
```

### 1.2 Component Interaction Flow

```mermaid
sequenceDiagram
    participant User
    participant Frontend
    participant Backend
    participant Gemini
    participant BookingAPI
    participant GoogleSheets
    
    User->>Frontend: "Book appointment for tomorrow"
    Frontend->>Backend: POST /chat with message
    Backend->>Backend: Detect booking intent
    Backend->>Gemini: Generate with tools
    Gemini->>Backend: Function call: get_available_slots
    Backend->>BookingAPI: GET /api/appointments/slots?date=2025-11-12
    BookingAPI->>GoogleSheets: Query availability
    GoogleSheets-->>BookingAPI: Available slots
    BookingAPI-->>Backend: ["9:00 AM", "11:00 AM", "2:00 PM"]
    Backend->>Gemini: Function result
    Gemini->>Backend: Conversational response
    Backend-->>Frontend: "Available slots: 9:00 AM, 11:00 AM, 2:00 PM"
    Frontend-->>User: Display response
```

## 2. Core Components

### 2.1 Flask Backend Application (`app.py`)

**Primary Responsibilities:**
- Chat endpoint handling (`/chat`)
- Intent detection and routing
- CORS configuration
- Request preprocessing

**Key Features:**
- **Intent Detection Logic**: Multi-layered detection system
  ```python
  booking_keywords = ['book', 'appointment', 'schedule', 'available', 'slot']
  
  def contains_iso_date(text: str) -> bool:
      return bool(re.search(r"\b\d{4}-\d{2}-\d{2}\b", text))
  
  def has_booking_context(history: list) -> bool:
      # Check recent conversation for booking context
  ```

- **Date Normalization**: Converts natural language dates
  ```python
  def normalize_relative_dates(text: str) -> str:
      mapping = {
          r"\btoday\b": today.isoformat(),
          r"\btomorrow\b": (today + timedelta(days=1)).isoformat(),
          r"\bday\s+after\s+tomorrow\b": (today + timedelta(days=2)).isoformat(),
      }
  ```

### 2.2 RAG Core System (`rag_core.py`)

**RagBot Class Structure:**
```python
class RagBot:
    def __init__(self, api_key):
        self.client = Client(api_key=api_key)
        self.embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        self.vector_store = None
        self.booking_executor = BookingToolExecutor()
        self.tools = BOOKING_TOOLS
```

**Core Methods:**

1. **Document Storage (`store_documents`)**
   - Text splitting with chunk overlap
   - Metadata preservation
   - Vector embedding generation
   - ChromaDB storage

2. **Context Retrieval (`get_rag_context`)**
   - Semantic search with k=4 neighbors
   - Source attribution in responses
   - Fallback to original message if retrieval fails

3. **Response Generation (`generate_response`)**
   - History conversion to Gemini format
   - Tool configuration based on vector store availability
   - Safe text extraction with null handling

4. **Tool Calling (`generate_response_with_tools`)**
   - Function call detection and execution
   - Multi-turn conversation support
   - Error handling and fallbacks

### 2.3 Booking Tools System (`booking_tools.py`)

**Tool Definitions:**
```python
BOOKING_TOOLS = [
    {
        "function_declarations": [
            {
                "name": "get_available_slots",
                "description": "Get available appointment slots for a specific date",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": "string",
                            "description": "Date in YYYY-MM-DD format",
                            "pattern": "^\\d{4}-\\d{2}-\\d{2}$"
                        }
                    },
                    "required": ["date"]
                }
            },
            {
                "name": "book_appointment_slot",
                "description": "Book a specific appointment slot",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
                        "time": {"type": "string", "enum": ["9:00 AM", "10:00 AM", ...]},
                        "user_id": {"type": "string", "description": "Unique identifier for the user"}
                    },
                    "required": ["date", "time", "user_id"]
                }
            }
        ]
    }
]
```

**BookingToolExecutor Class:**
- **API Integration**: Connects to booking service on port 5050
- **Error Handling**: Network errors, validation errors, API errors
- **Response Formatting**: Consistent response structure
- **Validation**: Date format, time slot validation, user ID requirements

### 2.4 Ingestion System (`ingestion_routes.py`)

**Unified Ingestion Endpoint (`/ingest/all`):**
- **Multi-format Support**: Text entries, link entries, file uploads
- **Duplicate Detection**: Prevents duplicate names and values
- **File Processing**: PDF, DOCX, TXT, JSON, CSV, XLSX
- **Error Handling**: Graceful degradation for failed items
- **Metadata Preservation**: Source attribution and type tracking

**Supported File Types:**
- PDF documents (PyPDFLoader)
- Word documents (Docx2txtLoader)
- Plain text files
- JSON files
- CSV and Excel files (pandas processing)

### 2.5 Booking API Service (`api_endpoints/api.py`)

**Endpoints:**
- **GET `/api/appointments/slots?date=YYYY-MM-DD`**: Retrieve available slots
- **POST `/api/appointments/slots`**: Book an appointment slot

**Request/Response Formats:**
```json
// GET Response
[
  {"time": "9:00 AM", "status": "Available"},
  {"time": "10:00 AM", "status": "Booked"},
  {"time": "11:00 AM", "status": "Available"}
]

// POST Request
{
  "date": "2025-11-12",
  "time": "2:00 PM",
  "user_id": "user123"
}

// POST Response (Success)
{
  "status": "success",
  "message": "✅ Appointment confirmed for 2:00 PM on 2025-11-12"
}
```

## 3. Tool Calling Workflow

### 3.1 Intent Detection Process

```mermaid
flowchart TD
    A[User Message] --> B{Contains Booking Keywords?}
    B -->|Yes| C[Enable Tools]
    B -->|No| D{Contains ISO Date?}
    D -->|Yes| C
    D -->|No| E{Has Booking Context?}
    E -->|Yes| C
    E -->|No| F[Regular RAG Response]
    C --> G[Generate with Tools]
    G --> H[Function Call Detection]
    H --> I[Execute Function]
    I --> J[Return Result]
    J --> K[Generate Follow-up Response]
```

### 3.2 Function Execution Flow

```python
def generate_response_with_tools(self, user_message, system_prompt, chat_history, user_id):
    # 1. Prepare conversation history
    gemini_history = self.convert_history(chat_history)
    
    # 2. Add enhanced system prompt with user context
    enhanced_prompt = f"{system_prompt}\nCurrent user ID: {user_id}"
    
    # 3. Generate initial response with tools
    response = self.client.generate_content(
        contents=gemini_history,
        config=GenerateContentConfig(tools=self.tools)
    )
    
    # 4. Check for function calls
    if response.has_function_call():
        # 5. Execute function
        result = self.execute_tool_call(function_call)
        
        # 6. Add function call and result to history
        gemini_history.append_function_call(function_call)
        gemini_history.append_function_result(result)
        
        # 7. Generate follow-up response
        follow_up = self.client.generate_content(
            contents=gemini_history,
            config=GenerateContentConfig()
        )
        
        return {
            "response": follow_up.text,
            "tool_used": function_call.name,
            "tool_result": result,
            "mode": "tool_calling"
        }
```

### 3.3 Date Normalization Logic

```python
def normalize_date(value):
    """Convert natural language dates to ISO format"""
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "today":
            return datetime.now().date().strftime("%Y-%m-%d")
        if v == "tomorrow":
            return (datetime.now().date() + timedelta(days=1)).strftime("%Y-%m-%d")
    return value
```

## 4. RAG Implementation Details

### 4.1 Document Processing Pipeline

```mermaid
flowchart LR
    A[Raw Documents] --> B[Text Splitting]
    B --> C[Chunk Overlap]
    C --> D[Embedding Generation]
    D --> E[Vector Storage]
    E --> F[Semantic Search]
    F --> G[Context Retrieval]
```

**Text Splitting Configuration:**
- **Chunk Size**: 1000 characters
- **Chunk Overlap**: 200 characters
- **Separator Preservation**: Maintains document structure
- **Metadata Inheritance**: Preserves source information

### 4.2 Vector Store Operations

**Initialization:**
```python
self.vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=self.embeddings,
    collection_name=SESSION_ID
)
```

**Retrieval Process:**
```python
retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})
docs = retriever.invoke(user_message)
```

**Context Formatting:**
```python
context_parts = []
for i, doc in enumerate(docs):
    source_info = doc.metadata.get("url") or doc.metadata.get("name") or "Unknown Source"
    context_parts.append(f"--- Document Chunk {i+1} (Source: {source_info}) ---\n{doc.page_content}")

context = "\n\n".join(context_parts)
```

### 4.3 RAG Prompt Template

```python
RAG_PROMPT_TEMPLATE = """
You are a helpful and concise assistant. Use the following CONTEXT to answer the user's question.
If the CONTEXT does not contain the answer, say you cannot answer based on the provided documents.

CONTEXT:
{context}

USER QUESTION: {user_message}
"""
```

## 5. Error Handling Strategies

### 5.1 API Error Handling

**Gemini API Errors:**
```python
try:
    response = self.client.generate_content(...)
    model_text = getattr(response, "text", None)
    if not model_text:
        # Fallback extraction from candidates
        model_text = self.extract_text_from_candidates(response)
    if not model_text:
        model_text = "I'm sorry, I couldn't generate a response."
except Exception as e:
    print(f"Gemini API Error: {e}")
    return jsonify({"error": f"LLM Generation failed: {str(e)}"}), 500
```

**Booking API Errors:**
```python
try:
    response = requests.get(f"{self.api_base_url}/api/appointments/slots", params={"date": date})
    if response.status_code == 200:
        return process_success_response(response)
    else:
        error_data = response.json() if response.text else {}
        return {
            "status": "error",
            "message": f"Failed to get slots: {error_data.get('error', 'Unknown error')}"
        }
except requests.exceptions.RequestException as e:
    return {
        "status": "error",
        "message": f"Network error: {str(e)}"
    }
```

### 5.2 Validation Errors

**Date Validation:**
```python
def validate_booking_params(date: str, time: str = None) -> Dict[str, Any]:
    errors = []
    
    # Validate date format
    date_pattern = r'^\d{4}-\d{2}-\d{2}$'
    if not re.match(date_pattern, date):
        errors.append("Date must be in YYYY-MM-DD format")
    else:
        try:
            booking_date = datetime.strptime(date, '%Y-%m-%d').date()
            if booking_date < datetime.now().date():
                errors.append("Date cannot be in the past")
        except ValueError:
            errors.append("Invalid date format")
    
    return {"valid": len(errors) == 0, "errors": errors}
```

### 5.3 Fallback Strategies

**Tool Calling Fallbacks:**
1. **Function Execution Failure**: Return error message to user
2. **API Unavailable**: Inform user about temporary unavailability
3. **Invalid Parameters**: Request clarification from user
4. **Network Issues**: Retry with exponential backoff

**RAG Fallbacks:**
1. **No Vector Store**: Use base LLM without context
2. **Empty Retrieval**: Inform user about limited knowledge
3. **Embedding Failures**: Use keyword-based search as fallback

## 6. Configuration and Environment

### 6.1 Port Configuration

**Service Ports:**
- **Backend Flask App**: Port 7000 (configurable via PORT env var)
- **Booking API Service**: Port 5050
- **Frontend Development**: Port 8000

### 6.2 Environment Variables

```bash
# Required
GOOGLE_API_KEY=your_gemini_api_key_here

# Optional
PORT=7000  # Backend port (default: 5000)
```

### 6.3 CORS Configuration

**Allowed Origins:**
```python
DEV_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000", 
    "http://[::]:8000",
]
```

**Headers:**
- `Access-Control-Allow-Origin`: Dynamic based on request origin
- `Access-Control-Allow-Methods`: GET, POST, OPTIONS, PUT, DELETE
- `Access-Control-Allow-Headers`: Content-Type, Authorization, X-Requested-With
- `Access-Control-Max-Age`: 3600

## 7. Testing Scenarios

### 7.1 Tool Calling Test Cases

**Scenario 1: Simple Booking Request**
```bash
curl -X POST http://localhost:7000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "userMessage": "What slots are available tomorrow?",
    "systemPrompt": "You are a helpful assistant."
  }'
```

**Expected Response:**
```json
{
  "response": "Available slots on 2025-11-12: 9:00 AM, 11:00 AM, 2:00 PM, 3:00 PM",
  "tool_used": "get_available_slots",
  "tool_result": {
    "status": "success",
    "available_slots": ["9:00 AM", "11:00 AM", "2:00 PM", "3:00 PM"]
  },
  "mode": "tool_calling"
}
```

**Scenario 2: Follow-up Booking**
```bash
curl -X POST http://localhost:7000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "userMessage": "Yes 2025-11-12",
    "history": [
      {"role": "user", "text": "What slots are available tomorrow?"},
      {"role": "model", "text": "Available slots on 2025-11-12: 9:00 AM, 11:00 AM, 2:00 PM, 3:00 PM"}
    ]
  }'
```

### 7.2 RAG Test Cases

**Scenario 1: Document Ingestion**
```bash
curl -X POST http://localhost:7000/ingest/all \
  -H "Content-Type: application/json" \
  -d '{
    "textEntries": [
      {"name": "FAQ", "value": "Our business hours are 9 AM to 5 PM."}
    ]
  }'
```

**Scenario 2: RAG Query**
```bash
curl -X POST http://localhost:7000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "userMessage": "What are your business hours?",
    "systemPrompt": "You are a helpful assistant."
  }'
```

### 7.3 Error Handling Test Cases

**Scenario 1: Invalid Date Format**
```bash
curl -X POST http://localhost:7000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "userMessage": "Book appointment for 2025/11/12"
  }'
```

**Expected Response:** Error message about invalid date format

**Scenario 2: API Service Down**
- Stop booking API service
- Make booking request
- Expected: Graceful error message about service unavailability

## 8. Code Structure and Module Dependencies

### 8.1 Module Hierarchy

```
backend/
├── app.py                    # Main Flask application
├── rag_core.py              # RAG and tool calling core logic
├── booking_tools.py         # Booking function definitions and executor
├── ingestion_routes.py      # Document ingestion endpoints
├── utils.py                 # Utility functions and CORS setup
└── __pycache__/            # Compiled Python files

api_endpoints/
├── api.py                   # Booking API service
├── apifunctions.py        # Google Sheets integration functions
└── fastapi-post-endpoint-476005-87cb23b03583.json  # Service account credentials

frontend/
├── frontend-V1.2.html      # Main frontend interface
└── script.js               # Client-side JavaScript
```

### 8.2 Dependency Graph

```mermaid
graph TD
    A[app.py] --> B[rag_core.py]
    A --> C[utils.py]
    A --> D[ingestion_routes.py]
    
    B --> E[booking_tools.py]
    B --> F[GoogleGenerativeAIEmbeddings]
    B --> G[Chroma]
    
    D --> B
    D --> C
    
    H[api_endpoints/api.py] --> I[apifunctions.py]
    I --> J[Google Sheets API]
```

### 8.3 External Dependencies

**Python Packages:**
```
flask>=2.3.0
flask-cors>=4.0.0
google-generativeai>=0.3.0
langchain>=0.1.0
langchain-community>=0.0.10
langchain-google-genai>=0.0.5
chromadb>=0.4.0
requests>=2.31.0
python-dotenv>=1.0.0
pandas>=2.0.0
PyPDF2>=3.0.0
docx2txt>=0.8
beautifulsoup4>=4.12.0
```

## 9. Performance Considerations

### 9.1 Caching Strategies

**Vector Store Caching:**
- ChromaDB maintains in-memory cache
- Collection-based organization for efficient retrieval
- No explicit cache invalidation needed (real-time data)

**API Response Caching:**
- Booking availability changes frequently → No caching
- RAG context depends on ingested data → Cache at ingestion level

### 9.2 Optimization Techniques

**Text Processing:**
- Chunk size optimization (1000 chars) for balance between context and precision
- Overlap configuration (200 chars) to maintain semantic continuity
- Metadata preservation for source attribution

**Search Optimization:**
- k=4 neighbors for small knowledge bases
- Semantic search with embedding similarity
- Fallback to keyword search if needed

### 9.3 Scalability Considerations

**Horizontal Scaling:**
- Stateless Flask application → Easy containerization
- External vector database → ChromaDB can be deployed separately
- Microservices architecture → Independent scaling of components

**Load Balancing:**
- Multiple backend instances behind load balancer
- Session affinity not required (stateless design)
- Database connection pooling for efficiency

## 10. Security Considerations

### 10.1 API Security

**Authentication:**
- Currently no authentication (development environment)
- Production should implement API keys or OAuth
- User identification via user_id parameter

**Input Validation:**
- Date format validation with regex patterns
- SQL injection prevention (using parameterized queries)
- XSS prevention (proper HTML escaping)

**Rate Limiting:**
- Implement rate limiting for API endpoints
- Prevent abuse of booking system
- Monitor for suspicious patterns

### 10.2 Data Protection

**Sensitive Data:**
- No personal information stored in system
- User IDs are external references only
- Booking data stored in Google Sheets (external)

**Communication Security:**
- Use HTTPS in production
- API key protection in environment variables
- Secure credential storage

## 11. Deployment and Operations

### 11.1 Development Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set environment variables
export GOOGLE_API_KEY="your_gemini_api_key"
export PORT=7000

# 3. Start booking API service
cd api_endpoints && python api.py

# 4. Start backend service
cd backend && python app.py

# 5. Start frontend (optional)
cd frontend && python -m http.server 8000
```

### 11.2 Production Deployment

**Containerization:**
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "backend/app.py"]
```

**Environment Configuration:**
- Use environment variables for all configuration
- Implement health check endpoints
- Set up monitoring and logging
- Configure auto-scaling policies

### 11.3 Monitoring and Logging

**Key Metrics:**
- API response times
- Error rates by endpoint
- Booking success rates
- RAG retrieval accuracy

**Logging Strategy:**
- Structured logging with correlation IDs
- Log levels: ERROR, WARNING, INFO, DEBUG
- Centralized log aggregation
- Real-time alerting for critical errors

This comprehensive technical document provides a complete understanding of the embedded tool calling and RAG implementation, enabling effective maintenance, troubleshooting, and future
